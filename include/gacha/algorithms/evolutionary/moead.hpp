#pragma once

#include "../../core/bounds.hpp"
#include "../../core/concepts.hpp"
#include "../../core/constraints.hpp"
#include "../../core/observer.hpp"
#include "../../core/pareto.hpp"
#include "../../core/result.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/continuous.hpp"
#include "../../encoding/discrete.hpp"
#include "../../encoding/mixed.hpp"
#include "../../encoding/permutation.hpp"
#include "mo_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace gacha {

enum class DecompositionMethod {
    Tchebycheff,
    WeightedSum,
    PBI,
};

struct MOEADConfig : RunOptions {
    int population_size = 100;
    int neighbor_size = 20;
    double neighbor_mating_prob = 0.9;
    int max_replacements = 2;
    double pbi_theta = 5.0;
    DecompositionMethod method = DecompositionMethod::Tchebycheff;
    double crossover_rate = 0.9;
    double mutation_rate = 0.0; // <= 0 defaults to 0.2 (discrete/perm) or 1/dim (continuous)
    double eta_c = 20.0;
    double eta_m = 20.0;
    ContinuousBounds bounds{};

    MOEADConfig() noexcept {
        max_epochs = 250;
        patience = 0;
    }
};

namespace detail::moead {

[[nodiscard]] inline double scalarize(const pareto::CostVector &f,
                                      const pareto::CostVector &w,
                                      const pareto::CostVector &ideal,
                                      DecompositionMethod method,
                                      double pbi_theta) {
    const std::size_t m = f.size();
    if (method == DecompositionMethod::WeightedSum) {
        double sum = 0.0;
        for (std::size_t j = 0; j < m; ++j) {
            sum += w[j] * (f[j] - ideal[j]);
        }
        return sum;
    }
    if (method == DecompositionMethod::Tchebycheff) {
        double max_val = 0.0;
        for (std::size_t j = 0; j < m; ++j) {
            const double wj = std::max(1e-6, w[j]);
            max_val = std::max(max_val, wj * std::abs(f[j] - ideal[j]));
        }
        return max_val;
    }

    double w_norm = 0.0;
    double dot = 0.0;
    for (std::size_t j = 0; j < m; ++j) {
        w_norm += w[j] * w[j];
        dot += (f[j] - ideal[j]) * w[j];
    }
    w_norm = std::sqrt(std::max(1e-24, w_norm));
    const double d1 = std::abs(dot) / w_norm;
    double d2_sq = 0.0;
    for (std::size_t j = 0; j < m; ++j) {
        const double diff = (f[j] - ideal[j]) - d1 * (w[j] / w_norm);
        d2_sq += diff * diff;
    }
    return d1 + pbi_theta * std::sqrt(std::max(0.0, d2_sq));
}

} // namespace detail::moead

/**
 * @brief Multi-Objective Evolutionary Algorithm based on Decomposition (MOEA/D)
 *        supporting unconstrained and Deb-constrained evaluation.
 */
class MOEAD {
  public:
    template <typename Genome,
              typename InitFn,
              typename EvalFn,
              typename CrossoverFn,
              typename MutateFn,
              typename ObserverFn = NoopObserver>
        requires concepts::RngInitializer<InitFn, Genome> &&
                 concepts::AnyMultiObjectiveEvaluator<EvalFn, Genome> &&
                 concepts::CrossoverOperator<CrossoverFn, Genome> &&
                 concepts::MutationOperator<MutateFn, Genome> &&
                 concepts::EpochObserver<ObserverFn, MOEpochSnapshot>
    static MultiObjectiveResult<Genome> solve(InitFn &&init_genome,
                                              EvalFn &&evaluate_objectives,
                                              CrossoverFn &&crossover,
                                              MutateFn &&mutate,
                                              const MOEADConfig &config = {},
                                              bool continuous_per_var_mutation = false,
                                              ObserverFn &&observer = {}) {
        detail::require(config.population_size >= 4,
                        "MOEAD::solve: population_size must be >= 4");
        detail::require(config.neighbor_size >= 2 && config.max_replacements >= 1,
                        "MOEAD::solve: neighbor_size >= 2 and max_replacements >= 1 required");
        detail::require(config.crossover_rate >= 0.0 && config.crossover_rate <= 1.0,
                        "MOEAD::solve: crossover_rate must be in [0, 1]");
        detail::require(config.mutation_rate >= 0.0 && config.mutation_rate <= 1.0,
                        "MOEAD::solve: mutation_rate must be in [0, 1]");
        detail::require(config.neighbor_mating_prob >= 0.0 && config.neighbor_mating_prob <= 1.0,
                        "MOEAD::solve: neighbor_mating_prob must be in [0, 1]");
        detail::require(config.eta_c >= 0.0 && config.eta_m >= 0.0 && config.pbi_theta >= 0.0,
                        "MOEAD::solve: eta_c, eta_m, and pbi_theta must be >= 0");

        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        Genome first_g = init_genome(rng);
        ConstrainedObjectives first_eval =
            detail::eval_mo_unified(evaluate_objectives, first_g, tracker);
        const int num_obj = static_cast<int>(first_eval.objectives.size());
        detail::require(num_obj >= 2, "MOEAD::solve: objective dimension must be >= 2");

        const auto weights = detail::mo::generate_simplex_weights(num_obj, config.population_size);
        const int pop_n = static_cast<int>(weights.size());
        const int T = std::min(config.neighbor_size, pop_n);

        std::vector<std::vector<int>> neighbors(static_cast<std::size_t>(pop_n));
        for (int i = 0; i < pop_n; ++i) {
            std::vector<std::pair<double, int>> dists;
            dists.reserve(static_cast<std::size_t>(pop_n));
            for (int j = 0; j < pop_n; ++j) {
                double d2 = 0.0;
                for (int m = 0; m < num_obj; ++m) {
                    const double diff =
                        weights[static_cast<std::size_t>(i)][static_cast<std::size_t>(m)] -
                        weights[static_cast<std::size_t>(j)][static_cast<std::size_t>(m)];
                    d2 += diff * diff;
                }
                dists.emplace_back(d2, j);
            }
            std::partial_sort(dists.begin(), dists.begin() + T, dists.end());
            neighbors[static_cast<std::size_t>(i)].reserve(static_cast<std::size_t>(T));
            for (int k = 0; k < T; ++k) {
                neighbors[static_cast<std::size_t>(i)].push_back(
                    dists[static_cast<std::size_t>(k)].second);
            }
        }

        std::vector<Genome> pop;
        std::vector<pareto::CostVector> objs;
        std::vector<double> viols;
        pop.reserve(static_cast<std::size_t>(pop_n));
        objs.reserve(static_cast<std::size_t>(pop_n));
        viols.reserve(static_cast<std::size_t>(pop_n));
        pop.push_back(std::move(first_g));
        objs.push_back(std::move(first_eval.objectives));
        viols.push_back(first_eval.violation);

        pareto::CostVector ideal = objs.front();
        for (int i = 1; i < pop_n; ++i) {
            if (tracker.budget_exhausted()) {
                break;
            }
            Genome g = init_genome(rng);
            ConstrainedObjectives res = detail::eval_mo_unified(evaluate_objectives, g, tracker);
            detail::require(static_cast<int>(res.objectives.size()) == num_obj,
                            "MOEAD::solve: inconsistent objective vector size");
            for (int m = 0; m < num_obj; ++m) {
                ideal[static_cast<std::size_t>(m)] = std::min(
                    ideal[static_cast<std::size_t>(m)], res.objectives[static_cast<std::size_t>(m)]);
            }
            pop.push_back(std::move(g));
            objs.push_back(std::move(res.objectives));
            viols.push_back(res.violation);
        }

        const int active_n = static_cast<int>(pop.size());
        const double mut_trigger = continuous_per_var_mutation
                                       ? 1.0
                                       : (config.mutation_rate > 0.0 ? config.mutation_rate : 0.2);

        std::vector<int> perm(static_cast<std::size_t>(active_n));
        std::iota(perm.begin(), perm.end(), 0);
        std::vector<int> update_pool;
        update_pool.reserve(static_cast<std::size_t>(active_n));
        std::uniform_int_distribution<int> global_dist(0, active_n - 1);

        std::vector<std::vector<pareto::CostVector>> history;
        std::vector<std::size_t> history_evals;
        if (config.record_history && config.max_epochs > 0) {
            history.reserve(static_cast<std::size_t>(config.max_epochs));
            history_evals.reserve(static_cast<std::size_t>(config.max_epochs));
        }

        int total_epochs = 0;
        for (int epoch = 1; !tracker.epoch_limit_reached(epoch - 1); ++epoch) {
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            total_epochs = epoch;
            std::ranges::shuffle(perm, rng);

            for (int idx_pos = 0; idx_pos < active_n; ++idx_pos) {
                if (tracker.budget_exhausted()) {
                    break;
                }
                const int i = perm[static_cast<std::size_t>(idx_pos)];
                const bool use_neighborhood =
                    (unit_dist(rng) < config.neighbor_mating_prob) &&
                    static_cast<int>(neighbors[static_cast<std::size_t>(i)].size()) >= 2;

                int p1 = i;
                int p2 = i;
                if (use_neighborhood) {
                    const auto &nb = neighbors[static_cast<std::size_t>(i)];
                    std::uniform_int_distribution<std::size_t> nb_dist(0, nb.size() - 1);
                    p1 = nb[nb_dist(rng)];
                    p2 = nb[nb_dist(rng)];
                    if (p1 == p2 && nb.size() > 1) {
                        p2 = nb[(nb_dist(rng) + 1) % nb.size()];
                    }
                } else {
                    p1 = global_dist(rng);
                    p2 = global_dist(rng);
                }

                Genome child = (unit_dist(rng) < config.crossover_rate)
                                   ? crossover(pop[static_cast<std::size_t>(p1)],
                                               pop[static_cast<std::size_t>(p2)],
                                               rng)
                                   : pop[static_cast<std::size_t>(p1)];
                if (unit_dist(rng) < mut_trigger) {
                    child = mutate(child, rng);
                }

                ConstrainedObjectives child_res =
                    detail::eval_mo_unified(evaluate_objectives, child, tracker);
                detail::require(static_cast<int>(child_res.objectives.size()) == num_obj,
                                "MOEAD::solve: inconsistent objective vector size");
                for (int m = 0; m < num_obj; ++m) {
                    ideal[static_cast<std::size_t>(m)] =
                        std::min(ideal[static_cast<std::size_t>(m)],
                                 child_res.objectives[static_cast<std::size_t>(m)]);
                }

                if (use_neighborhood) {
                    const auto &nb = neighbors[static_cast<std::size_t>(i)];
                    update_pool.assign(nb.begin(), nb.end());
                } else {
                    update_pool.resize(static_cast<std::size_t>(active_n));
                    std::iota(update_pool.begin(), update_pool.end(), 0);
                }
                std::ranges::shuffle(update_pool, rng);

                int replaced = 0;
                for (int j : update_pool) {
                    if (j >= active_n) {
                        continue;
                    }
                    const std::size_t sj = static_cast<std::size_t>(j);
                    const bool c_feas = child_res.is_feasible();
                    const bool j_feas = viols[sj] <= 0.0;

                    bool should_replace = false;
                    if (c_feas && !j_feas) {
                        should_replace = true;
                    } else if (!c_feas && !j_feas) {
                        should_replace = (child_res.violation < viols[sj]);
                    } else if (c_feas && j_feas) {
                        const double f_child = detail::moead::scalarize(
                            child_res.objectives, weights[sj], ideal, config.method, config.pbi_theta);
                        const double f_cur = detail::moead::scalarize(
                            objs[sj], weights[sj], ideal, config.method, config.pbi_theta);
                        should_replace = (f_child <= f_cur);
                    }

                    if (should_replace) {
                        pop[sj] = child;
                        objs[sj] = child_res.objectives;
                        viols[sj] = child_res.violation;
                        ++replaced;
                        if (replaced >= config.max_replacements) {
                            break;
                        }
                    }
                }
            }

            if (config.record_history || !is_noop_observer_v<ObserverFn>) {
                std::vector<detail::mo::MOIndividual<Genome>> tmp_pop;
                tmp_pop.reserve(static_cast<std::size_t>(active_n));
                for (int i = 0; i < active_n; ++i) {
                    const std::size_t si = static_cast<std::size_t>(i);
                    tmp_pop.push_back(
                        detail::mo::MOIndividual<Genome>{pop[si], objs[si], viols[si], 0, 0.0});
                }
                auto fronts = detail::mo::fast_nondominated_sort(tmp_pop);
                std::vector<pareto::CostVector> nd;
                if (!fronts.empty()) {
                    for (int idx : fronts.front()) {
                        nd.push_back(tmp_pop[static_cast<std::size_t>(idx)].objectives);
                    }
                    std::sort(nd.begin(), nd.end(), pareto::LexCostLess{});
                }
                if constexpr (!is_noop_observer_v<ObserverFn>) {
                    observer(MOEpochSnapshot{epoch, tracker.eval_count(), nd});
                }
                if (config.record_history) {
                    history.push_back(std::move(nd));
                    history_evals.push_back(tracker.eval_count());
                }
            }

            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            if (tracker.epoch_limit_reached(epoch)) {
                tracker.set_stop_reason(StopReason::MaxEpochs);
                break;
            }
        }

        std::vector<detail::mo::MOIndividual<Genome>> final_pop;
        final_pop.reserve(static_cast<std::size_t>(active_n));
        for (int i = 0; i < active_n; ++i) {
            const std::size_t si = static_cast<std::size_t>(i);
            final_pop.push_back(
                detail::mo::MOIndividual<Genome>{pop[si], objs[si], viols[si], 0, 0.0});
        }
        detail::mo::fast_nondominated_sort(final_pop);
        auto front = detail::mo::extract_rank0_front(final_pop);

        return MultiObjectiveResult<Genome>{std::move(front),
                                            total_epochs,
                                            tracker.eval_count(),
                                            tracker.elapsed_ms(),
                                            tracker.stop_reason(),
                                            std::move(history),
                                            std::move(history_evals)};
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::AnyMultiObjectiveEvaluator<EvalFn, std::vector<double>> &&
                 concepts::EpochObserver<ObserverFn, MOEpochSnapshot>
    static MultiObjectiveResult<std::vector<double>> solve_continuous(
        int dimension,
        double init_low,
        double init_high,
        EvalFn &&evaluate_objectives,
        const MOEADConfig &config = {},
        ObserverFn &&observer = {}) {
        const ContinuousBounds eff_bounds =
            (config.bounds.mode == BoundaryMode::Unconstrained && !config.bounds.is_per_dimension())
                ? ContinuousBounds::clamp(init_low, init_high)
                : config.bounds;
        const encoding::ContinuousSpace space{dimension, init_low, init_high, eff_bounds};
        space.validate();

        const double mut_prob = (config.mutation_rate > 0.0)
                                    ? config.mutation_rate
                                    : 1.0 / static_cast<double>(dimension);

        auto init_fn = [&space](std::mt19937 &rng) {
            return encoding::random_continuous(space, rng);
        };
        auto crossover_fn = [&space, eta_c = config.eta_c](const std::vector<double> &a,
                                                           const std::vector<double> &b,
                                                           std::mt19937 &rng) {
            return encoding::sbx_crossover(a, b, space, eta_c, rng);
        };
        auto mutate_fn = [&space, mut_prob, eta_m = config.eta_m](
                             const std::vector<double> &x, std::mt19937 &rng) {
            return encoding::polynomial_mutation(x, space, mut_prob, eta_m, rng);
        };

        return solve<std::vector<double>>(init_fn,
                                          std::forward<EvalFn>(evaluate_objectives),
                                          crossover_fn,
                                          mutate_fn,
                                          config,
                                          true,
                                          std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::AnyMultiObjectiveEvaluator<EvalFn, std::vector<double>> &&
                 concepts::EpochObserver<ObserverFn, MOEpochSnapshot>
    static MultiObjectiveResult<std::vector<double>> solve_continuous(
        int dimension,
        const ContinuousBounds &bounds,
        EvalFn &&evaluate_objectives,
        const MOEADConfig &config = {},
        ObserverFn &&observer = {}) {
        MOEADConfig eff = config;
        eff.bounds = bounds;
        return solve_continuous(dimension,
                                bounds.low,
                                bounds.high,
                                std::forward<EvalFn>(evaluate_objectives),
                                eff,
                                std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::AnyMultiObjectiveEvaluator<EvalFn, std::vector<int>> &&
                 concepts::EpochObserver<ObserverFn, MOEpochSnapshot>
    static MultiObjectiveResult<std::vector<int>> solve_permutation(
        int n,
        EvalFn &&evaluate_objectives,
        const MOEADConfig &config = {},
        ObserverFn &&observer = {}) {
        const encoding::PermutationSpace space{n};
        space.validate();

        auto init_fn = [n](std::mt19937 &rng) { return encoding::random_permutation(n, rng); };
        auto crossover_fn = [](const std::vector<int> &a,
                               const std::vector<int> &b,
                               std::mt19937 &rng) {
            return encoding::order_crossover(a, b, rng);
        };
        auto mutate_fn = [](const std::vector<int> &perm, std::mt19937 &rng) {
            return encoding::mutate_permutation(perm, rng);
        };

        return solve<std::vector<int>>(init_fn,
                                       std::forward<EvalFn>(evaluate_objectives),
                                       crossover_fn,
                                       mutate_fn,
                                       config,
                                       false,
                                       std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::AnyMultiObjectiveEvaluator<EvalFn, std::vector<int>> &&
                 concepts::EpochObserver<ObserverFn, MOEpochSnapshot>
    static MultiObjectiveResult<std::vector<int>> solve_discrete(
        int dimension,
        int min_val,
        int max_val,
        EvalFn &&evaluate_objectives,
        const MOEADConfig &config = {},
        ObserverFn &&observer = {}) {
        const encoding::DiscreteSpace space{dimension, min_val, max_val};
        space.validate();

        auto init_fn = [dimension, min_val, max_val](std::mt19937 &rng) {
            return encoding::random_discrete(dimension, min_val, max_val, rng);
        };
        auto crossover_fn = [](const std::vector<int> &a,
                               const std::vector<int> &b,
                               std::mt19937 &rng) {
            return encoding::discrete_single_point_crossover(a, b, rng);
        };
        auto mutate_fn = [min_val, max_val](const std::vector<int> &g, std::mt19937 &rng) {
            return encoding::mutate_discrete(g, min_val, max_val, rng);
        };

        return solve<std::vector<int>>(init_fn,
                                       std::forward<EvalFn>(evaluate_objectives),
                                       crossover_fn,
                                       mutate_fn,
                                       config,
                                       false,
                                       std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Mixed-integer multi-objective MOEA/D over a heterogeneous @p MixedSpace.
     */
    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::AnyMultiObjectiveEvaluator<EvalFn, encoding::MixedGenome> &&
                 concepts::EpochObserver<ObserverFn, MOEpochSnapshot>
    static MultiObjectiveResult<encoding::MixedGenome> solve_mixed(
        const encoding::MixedSpace &space,
        EvalFn &&evaluate_objectives,
        const MOEADConfig &config = {},
        ObserverFn &&observer = {}) {
        space.validate();
        const double cont_prob =
            (space.continuous_dim() > 0)
                ? ((config.mutation_rate > 0.0)
                       ? config.mutation_rate
                       : 1.0 / static_cast<double>(space.continuous_dim()))
                : 0.0;
        const double disc_prob =
            (space.discrete_dim() > 0)
                ? ((config.mutation_rate > 0.0)
                       ? config.mutation_rate
                       : 1.0 / static_cast<double>(space.discrete_dim()))
                : 0.0;

        auto init_fn = [&space](std::mt19937 &rng) { return encoding::random_mixed(space, rng); };
        auto crossover_fn = [&space, eta_c = config.eta_c](const encoding::MixedGenome &a,
                                                           const encoding::MixedGenome &b,
                                                           std::mt19937 &rng) {
            return encoding::mixed_crossover(a, b, space, eta_c, rng);
        };
        auto mutate_fn = [&space, cont_prob, disc_prob, eta_m = config.eta_m](
                             const encoding::MixedGenome &g, std::mt19937 &rng) {
            return encoding::mixed_mutate(g, space, cont_prob, disc_prob, eta_m, rng);
        };

        return solve<encoding::MixedGenome>(init_fn,
                                            std::forward<EvalFn>(evaluate_objectives),
                                            crossover_fn,
                                            mutate_fn,
                                            config,
                                            true,
                                            std::forward<ObserverFn>(observer));
    }
};

} // namespace gacha
