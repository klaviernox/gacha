#pragma once

#include "../../core/bounds.hpp"
#include "../../core/concepts.hpp"
#include "../../core/observer.hpp"
#include "../../core/pareto.hpp"
#include "../../core/result.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/continuous.hpp"
#include "../../encoding/discrete.hpp"
#include "../../encoding/permutation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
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
    int population_size = 100;       // Exact subproblem count for 2D; guides simplex divisions for >=3D
    int neighbor_size = 20;          // Neighborhood size T
    double neighbor_mating_prob = 0.9; // Probability delta of mating inside B(i)
    int max_replacements = 2;        // Max neighbor replacements n_r per offspring
    double pbi_theta = 5.0;          // Penalty factor theta for PBI decomposition
    DecompositionMethod method = DecompositionMethod::Tchebycheff;
    double crossover_rate = 0.9;
    double mutation_rate = 0.0;      // <= 0 defaults to 0.2 (discrete/perm) or 1/dim (continuous)
    double eta_c = 20.0;
    double eta_m = 20.0;
    ContinuousBounds bounds{};

    MOEADConfig() noexcept {
        max_epochs = 250;
        patience = 0;
    }
};

namespace detail::moead {

inline void simplex_rec(int m,
                        int divisions,
                        int remaining,
                        int idx,
                        std::vector<double> &cur,
                        std::vector<pareto::CostVector> &out) {
    if (idx == m - 1) {
        cur[static_cast<std::size_t>(idx)] =
            static_cast<double>(remaining) / static_cast<double>(divisions);
        out.push_back(cur);
        return;
    }
    for (int v = 0; v <= remaining; ++v) {
        cur[static_cast<std::size_t>(idx)] =
            static_cast<double>(v) / static_cast<double>(divisions);
        simplex_rec(m, divisions, remaining - v, idx + 1, cur, out);
    }
}

[[nodiscard]] inline std::vector<pareto::CostVector> generate_weights(int num_obj,
                                                                      int target_pop) {
    if (num_obj == 2) {
        const int n = std::max(4, target_pop);
        std::vector<pareto::CostVector> w(static_cast<std::size_t>(n), pareto::CostVector(2));
        for (int i = 0; i < n; ++i) {
            const double alpha = static_cast<double>(i) / static_cast<double>(n - 1);
            w[static_cast<std::size_t>(i)][0] = alpha;
            w[static_cast<std::size_t>(i)][1] = 1.0 - alpha;
        }
        return w;
    }

    // Choose integer simplex divisions H so C(H + M - 1, M - 1) is closest to target_pop.
    auto binom = [](int n, int k) -> long long {
        long long res = 1;
        for (int i = 1; i <= k; ++i) {
            res = res * (n - k + i) / i;
        }
        return res;
    };
    int best_h = 1;
    long long best_diff = std::numeric_limits<long long>::max();
    for (int h = 1; h <= 40; ++h) {
        const long long cnt = binom(h + num_obj - 1, num_obj - 1);
        const long long diff = std::abs(cnt - static_cast<long long>(target_pop));
        if (diff < best_diff) {
            best_diff = diff;
            best_h = h;
        }
        if (cnt >= target_pop && diff > best_diff) {
            break;
        }
    }

    std::vector<pareto::CostVector> weights;
    std::vector<double> cur(static_cast<std::size_t>(num_obj), 0.0);
    simplex_rec(num_obj, best_h, best_h, 0, cur, weights);
    return weights;
}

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

    // Penalty-based Boundary Intersection (PBI)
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
 * @brief Multi-Objective Evolutionary Algorithm based on Decomposition (MOEA/D).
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
                 concepts::MultiObjectiveEvaluator<EvalFn, Genome> &&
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

        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        // Probe first individual to determine objective dimension M
        Genome first_g = init_genome(rng);
        pareto::CostVector first_obj = tracker.evaluate(evaluate_objectives, first_g);
        const int num_obj = static_cast<int>(first_obj.size());
        detail::require(num_obj >= 2, "MOEAD::solve: objective dimension must be >= 2");

        const auto weights = detail::moead::generate_weights(num_obj, config.population_size);
        const int pop_n = static_cast<int>(weights.size());
        const int T = std::min(config.neighbor_size, pop_n);

        // Build T-nearest neighborhood B(i) for each weight vector
        std::vector<std::vector<int>> neighbors(static_cast<std::size_t>(pop_n));
        for (int i = 0; i < pop_n; ++i) {
            std::vector<std::pair<double, int>> dists;
            dists.reserve(static_cast<std::size_t>(pop_n));
            for (int j = 0; j < pop_n; ++j) {
                double d2 = 0.0;
                for (int m = 0; m < num_obj; ++m) {
                    const double diff = weights[static_cast<std::size_t>(i)][static_cast<std::size_t>(m)] -
                                        weights[static_cast<std::size_t>(j)][static_cast<std::size_t>(m)];
                    d2 += diff * diff;
                }
                dists.emplace_back(d2, j);
            }
            std::partial_sort(dists.begin(), dists.begin() + T, dists.end());
            neighbors[static_cast<std::size_t>(i)].reserve(static_cast<std::size_t>(T));
            for (int k = 0; k < T; ++k) {
                neighbors[static_cast<std::size_t>(i)].push_back(dists[static_cast<std::size_t>(k)].second);
            }
        }

        std::vector<Genome> pop;
        std::vector<pareto::CostVector> objs;
        pop.reserve(static_cast<std::size_t>(pop_n));
        objs.reserve(static_cast<std::size_t>(pop_n));
        pop.push_back(std::move(first_g));
        objs.push_back(std::move(first_obj));

        pareto::CostVector ideal = objs.front();
        for (int i = 1; i < pop_n; ++i) {
            if (tracker.budget_exhausted()) {
                break;
            }
            Genome g = init_genome(rng);
            pareto::CostVector o = tracker.evaluate(evaluate_objectives, g);
            detail::require(static_cast<int>(o.size()) == num_obj,
                            "MOEAD::solve: inconsistent objective vector size");
            for (int m = 0; m < num_obj; ++m) {
                ideal[static_cast<std::size_t>(m)] =
                    std::min(ideal[static_cast<std::size_t>(m)], o[static_cast<std::size_t>(m)]);
            }
            pop.push_back(std::move(g));
            objs.push_back(std::move(o));
        }

        const int active_n = static_cast<int>(pop.size());
        const double mut_trigger = continuous_per_var_mutation
                                       ? 1.0
                                       : (config.mutation_rate > 0.0 ? config.mutation_rate : 0.2);

        std::vector<int> perm(static_cast<std::size_t>(active_n));
        std::iota(perm.begin(), perm.end(), 0);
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

                pareto::CostVector child_obj = tracker.evaluate(evaluate_objectives, child);
                for (int m = 0; m < num_obj; ++m) {
                    ideal[static_cast<std::size_t>(m)] =
                        std::min(ideal[static_cast<std::size_t>(m)],
                                 child_obj[static_cast<std::size_t>(m)]);
                }

                std::vector<int> update_pool;
                if (use_neighborhood) {
                    update_pool = neighbors[static_cast<std::size_t>(i)];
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
                    const double f_child = detail::moead::scalarize(
                        child_obj, weights[sj], ideal, config.method, config.pbi_theta);
                    const double f_cur = detail::moead::scalarize(
                        objs[sj], weights[sj], ideal, config.method, config.pbi_theta);
                    if (f_child <= f_cur) {
                        pop[sj] = child;
                        objs[sj] = child_obj;
                        ++replaced;
                        if (replaced >= config.max_replacements) {
                            break;
                        }
                    }
                }
            }

            if (config.record_history || !is_noop_observer_v<ObserverFn>) {
                auto nd = pareto::filter_nondominated(objs);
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

        // Extract unique non-dominated solutions from final subproblem population
        std::vector<ParetoSolution<Genome>> front;
        for (int i = 0; i < active_n; ++i) {
            const std::size_t si = static_cast<std::size_t>(i);
            bool dominated = false;
            bool duplicate = false;
            for (const auto &existing : front) {
                if (existing.objectives == objs[si]) {
                    duplicate = true;
                    break;
                }
                if (pareto::strictly_dominates(existing.objectives, objs[si])) {
                    dominated = true;
                    break;
                }
            }
            if (dominated || duplicate) {
                continue;
            }
            std::erase_if(front, [&](const ParetoSolution<Genome> &e) {
                return pareto::strictly_dominates(objs[si], e.objectives);
            });
            front.push_back(ParetoSolution<Genome>{pop[si], objs[si], 0.0});
        }
        std::sort(front.begin(), front.end(),
                  [](const ParetoSolution<Genome> &a, const ParetoSolution<Genome> &b) {
                      return pareto::LexCostLess{}(a.objectives, b.objectives);
                  });

        return MultiObjectiveResult<Genome>{std::move(front),
                                            total_epochs,
                                            tracker.eval_count(),
                                            tracker.elapsed_ms(),
                                            tracker.stop_reason(),
                                            std::move(history),
                                            std::move(history_evals)};
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::MultiObjectiveObjective<EvalFn> &&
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
        requires concepts::MultiObjectiveObjective<EvalFn> &&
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
        requires concepts::MultiObjectiveEvaluator<EvalFn, std::vector<int>> &&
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
        requires concepts::MultiObjectiveEvaluator<EvalFn, std::vector<int>> &&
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
};

} // namespace gacha
