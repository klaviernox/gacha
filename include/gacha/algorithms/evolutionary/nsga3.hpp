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
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace gacha {

struct NSGA3Config : RunOptions {
    int population_size = 92; // Guides Das-Dennis reference direction count (e.g., 91 for 3D H=12)
    double crossover_rate = 0.9;
    double mutation_rate = 0.0; // <= 0 defaults to 0.2 (discrete/perm) or 1/dim (continuous/mixed)
    double eta_c = 30.0;
    double eta_m = 20.0;
    ContinuousBounds bounds{};

    NSGA3Config() noexcept {
        max_epochs = 250;
        patience = 0;
    }
};

namespace detail::nsga3 {

[[nodiscard]] inline bool solve_linear_system(int m,
                                              std::vector<double> mat,
                                              std::vector<double> rhs,
                                              std::vector<double> &sol) {
    const std::size_t sm = static_cast<std::size_t>(m);
    for (int col = 0; col < m; ++col) {
        int pivot = col;
        double max_abs = std::abs(mat[static_cast<std::size_t>(col) * sm + static_cast<std::size_t>(col)]);
        for (int row = col + 1; row < m; ++row) {
            const double v = std::abs(mat[static_cast<std::size_t>(row) * sm + static_cast<std::size_t>(col)]);
            if (v > max_abs) {
                max_abs = v;
                pivot = row;
            }
        }
        if (max_abs <= 1e-12) {
            return false;
        }
        if (pivot != col) {
            for (int k = col; k < m; ++k) {
                std::swap(mat[static_cast<std::size_t>(col) * sm + static_cast<std::size_t>(k)],
                          mat[static_cast<std::size_t>(pivot) * sm + static_cast<std::size_t>(k)]);
            }
            std::swap(rhs[static_cast<std::size_t>(col)], rhs[static_cast<std::size_t>(pivot)]);
        }

        const double diag = mat[static_cast<std::size_t>(col) * sm + static_cast<std::size_t>(col)];
        for (int row = col + 1; row < m; ++row) {
            const double factor =
                mat[static_cast<std::size_t>(row) * sm + static_cast<std::size_t>(col)] / diag;
            for (int k = col; k < m; ++k) {
                mat[static_cast<std::size_t>(row) * sm + static_cast<std::size_t>(k)] -=
                    factor * mat[static_cast<std::size_t>(col) * sm + static_cast<std::size_t>(k)];
            }
            rhs[static_cast<std::size_t>(row)] -= factor * rhs[static_cast<std::size_t>(col)];
        }
    }

    sol.assign(sm, 0.0);
    for (int row = m - 1; row >= 0; --row) {
        double sum = rhs[static_cast<std::size_t>(row)];
        for (int k = row + 1; k < m; ++k) {
            sum -= mat[static_cast<std::size_t>(row) * sm + static_cast<std::size_t>(k)] *
                   sol[static_cast<std::size_t>(k)];
        }
        sol[static_cast<std::size_t>(row)] =
            sum / mat[static_cast<std::size_t>(row) * sm + static_cast<std::size_t>(row)];
    }
    return true;
}

template <typename Genome>
void niching_select(std::vector<mo::MOIndividual<Genome>> &combined,
                    const std::vector<std::vector<int>> &fronts,
                    const std::vector<pareto::CostVector> &ref_dirs,
                    int target_pop,
                    std::vector<mo::MOIndividual<Genome>> &next_pop,
                    std::mt19937 &rng) {
    next_pop.clear();
    next_pop.reserve(static_cast<std::size_t>(target_pop));

    std::vector<int> st_indices;
    int split_front_idx = -1;
    for (int f = 0; f < static_cast<int>(fronts.size()); ++f) {
        const auto &front = fronts[static_cast<std::size_t>(f)];
        if (static_cast<int>(st_indices.size() + front.size()) <= target_pop) {
            for (int idx : front) {
                st_indices.push_back(idx);
                next_pop.push_back(combined[static_cast<std::size_t>(idx)]);
            }
            if (static_cast<int>(next_pop.size()) == target_pop) {
                return;
            }
        } else {
            split_front_idx = f;
            for (int idx : front) {
                st_indices.push_back(idx);
            }
            break;
        }
    }

    if (split_front_idx == -1) {
        return;
    }

    const int num_accepted = static_cast<int>(next_pop.size());
    const int need = target_pop - num_accepted;
    const std::size_t m = ref_dirs.front().size();

    // 1. Ideal point z_min over S_t
    std::vector<double> ideal(m, std::numeric_limits<double>::infinity());
    for (int idx : st_indices) {
        const auto &obj = combined[static_cast<std::size_t>(idx)].objectives;
        for (std::size_t j = 0; j < m; ++j) {
            ideal[j] = std::min(ideal[j], obj[j]);
        }
    }

    // 2. Translate objectives f'(s) = f(s) - z_min
    std::vector<pareto::CostVector> translated(st_indices.size(), pareto::CostVector(m));
    std::vector<double> max_per_obj(m, 0.0);
    for (std::size_t i = 0; i < st_indices.size(); ++i) {
        const auto &obj = combined[static_cast<std::size_t>(st_indices[i])].objectives;
        for (std::size_t j = 0; j < m; ++j) {
            translated[i][j] = obj[j] - ideal[j];
            max_per_obj[j] = std::max(max_per_obj[j], translated[i][j]);
        }
    }

    // 3. Extreme points via ASF -> intercepts a_j
    std::vector<double> intercepts(m, 1.0);
    std::vector<double> extreme_mat(m * m, 0.0);
    for (std::size_t axis = 0; axis < m; ++axis) {
        double best_asf = std::numeric_limits<double>::infinity();
        std::size_t best_i = 0;
        for (std::size_t i = 0; i < translated.size(); ++i) {
            double asf = 0.0;
            for (std::size_t j = 0; j < m; ++j) {
                const double w = (j == axis) ? 1.0 : 1e-6;
                asf = std::max(asf, translated[i][j] / w);
            }
            if (asf < best_asf) {
                best_asf = asf;
                best_i = i;
            }
        }
        for (std::size_t j = 0; j < m; ++j) {
            extreme_mat[axis * m + j] = translated[best_i][j];
        }
    }

    std::vector<double> ones(m, 1.0);
    std::vector<double> coef;
    bool valid_intercepts = solve_linear_system(static_cast<int>(m), extreme_mat, ones, coef);
    if (valid_intercepts) {
        for (std::size_t j = 0; j < m; ++j) {
            if (coef[j] <= 1e-10 || !std::isfinite(coef[j])) {
                valid_intercepts = false;
                break;
            }
            intercepts[j] = 1.0 / coef[j];
        }
    }
    if (!valid_intercepts) {
        for (std::size_t j = 0; j < m; ++j) {
            intercepts[j] = std::max(1e-12, max_per_obj[j]);
        }
    }

    // 4. Normalize objectives & associate every member in S_t to nearest reference direction
    const std::size_t num_refs = ref_dirs.size();
    std::vector<double> ref_norm2(num_refs, 0.0);
    for (std::size_t r = 0; r < num_refs; ++r) {
        for (std::size_t j = 0; j < m; ++j) {
            ref_norm2[r] += ref_dirs[r][j] * ref_dirs[r][j];
        }
        ref_norm2[r] = std::max(1e-24, ref_norm2[r]);
    }

    std::vector<int> niche_count(num_refs, 0);
    struct FrontCandidate {
        int combined_idx;
        std::size_t ref_id;
        double dist;
        bool chosen = false;
    };
    std::vector<std::vector<std::size_t>> ref_to_fl(num_refs);
    std::vector<FrontCandidate> fl_candidates;
    fl_candidates.reserve(st_indices.size() - static_cast<std::size_t>(num_accepted));

    pareto::CostVector norm_f(m);
    for (std::size_t i = 0; i < st_indices.size(); ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            norm_f[j] = translated[i][j] / std::max(1e-12, intercepts[j]);
        }

        std::size_t best_ref = 0;
        double best_dist2 = std::numeric_limits<double>::infinity();
        double f_norm2 = 0.0;
        for (std::size_t j = 0; j < m; ++j) {
            f_norm2 += norm_f[j] * norm_f[j];
        }

        for (std::size_t r = 0; r < num_refs; ++r) {
            double dot = 0.0;
            for (std::size_t j = 0; j < m; ++j) {
                dot += norm_f[j] * ref_dirs[r][j];
            }
            const double proj2 = (dot * dot) / ref_norm2[r];
            const double perp_dist2 = std::max(0.0, f_norm2 - proj2);
            if (perp_dist2 < best_dist2) {
                best_dist2 = perp_dist2;
                best_ref = r;
            }
        }

        if (static_cast<int>(i) < num_accepted) {
            ++niche_count[best_ref];
        } else {
            const std::size_t cand_id = fl_candidates.size();
            fl_candidates.push_back({st_indices[i], best_ref, std::sqrt(best_dist2), false});
            ref_to_fl[best_ref].push_back(cand_id);
        }
    }

    // 5. Niching selection from F_l
    std::vector<bool> active_ref(num_refs, false);
    for (std::size_t r = 0; r < num_refs; ++r) {
        active_ref[r] = !ref_to_fl[r].empty();
    }

    std::vector<std::size_t> min_refs;
    for (int picked = 0; picked < need; ++picked) {
        int min_rho = std::numeric_limits<int>::max();
        min_refs.clear();
        for (std::size_t r = 0; r < num_refs; ++r) {
            if (!active_ref[r]) {
                continue;
            }
            if (niche_count[r] < min_rho) {
                min_rho = niche_count[r];
                min_refs.clear();
                min_refs.push_back(r);
            } else if (niche_count[r] == min_rho) {
                min_refs.push_back(r);
            }
        }

        if (min_refs.empty()) {
            break;
        }

        std::uniform_int_distribution<std::size_t> ref_dist(0, min_refs.size() - 1);
        const std::size_t chosen_ref = min_refs[ref_dist(rng)];

        auto &cands = ref_to_fl[chosen_ref];
        std::size_t chosen_cand_pos = 0;
        if (min_rho == 0) {
            double best_d = std::numeric_limits<double>::infinity();
            for (std::size_t pos = 0; pos < cands.size(); ++pos) {
                const auto &c = fl_candidates[cands[pos]];
                if (c.dist < best_d) {
                    best_d = c.dist;
                    chosen_cand_pos = pos;
                }
            }
        } else {
            std::uniform_int_distribution<std::size_t> cand_dist(0, cands.size() - 1);
            chosen_cand_pos = cand_dist(rng);
        }

        const std::size_t cand_id = cands[chosen_cand_pos];
        next_pop.push_back(std::move(combined[static_cast<std::size_t>(fl_candidates[cand_id].combined_idx)]));
        ++niche_count[chosen_ref];

        cands[chosen_cand_pos] = cands.back();
        cands.pop_back();
        if (cands.empty()) {
            active_ref[chosen_ref] = false;
        }
    }
}

} // namespace detail::nsga3

/**
 * @brief Reference-Point-Based Many-Objective Evolutionary Algorithm (NSGA-III)
 *        for unconstrained and Deb-constrained multi-/many-objective optimization.
 */
class NSGA3 {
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
                                              const NSGA3Config &config = {},
                                              bool continuous_per_var_mutation = false,
                                              ObserverFn &&observer = {}) {
        detail::require(config.population_size >= 4,
                        "NSGA3::solve: population_size must be >= 4");
        detail::require(config.crossover_rate >= 0.0 && config.crossover_rate <= 1.0,
                        "NSGA3::solve: crossover_rate must be in [0, 1]");
        detail::require(config.mutation_rate >= 0.0 && config.mutation_rate <= 1.0,
                        "NSGA3::solve: mutation_rate must be in [0, 1]");
        detail::require(config.eta_c >= 0.0 && config.eta_m >= 0.0,
                        "NSGA3::solve: eta_c and eta_m must be >= 0");

        using Individual = detail::mo::MOIndividual<Genome>;
        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        std::vector<Individual> population;
        population.reserve(static_cast<std::size_t>(config.population_size));
        int num_obj = 0;

        for (int i = 0; i < config.population_size; ++i) {
            if (i > 0 && tracker.budget_exhausted()) {
                break;
            }
            Genome g = init_genome(rng);
            ConstrainedObjectives res = detail::eval_mo_unified(evaluate_objectives, g, tracker);
            if (i == 0) {
                num_obj = static_cast<int>(res.objectives.size());
                detail::require(num_obj >= 2, "NSGA3::solve: objective dimension must be >= 2");
            } else {
                detail::require(static_cast<int>(res.objectives.size()) == num_obj,
                                "NSGA3::solve: inconsistent objective vector size");
            }
            population.push_back(
                Individual{std::move(g), std::move(res.objectives), res.violation, 0, 0.0});
        }

        const auto ref_dirs =
            detail::mo::generate_simplex_weights(num_obj, config.population_size);
        detail::mo::fast_nondominated_sort(population);

        const double mut_trigger = continuous_per_var_mutation
                                       ? 1.0
                                       : (config.mutation_rate > 0.0 ? config.mutation_rate : 0.2);

        std::vector<std::vector<pareto::CostVector>> history;
        std::vector<std::size_t> history_evals;
        if (config.record_history && config.max_epochs > 0) {
            history.reserve(static_cast<std::size_t>(config.max_epochs));
            history_evals.reserve(static_cast<std::size_t>(config.max_epochs));
        }

        std::vector<pareto::CostVector> snapshot;
        int total_epochs = 0;

        for (int epoch = 1; !tracker.epoch_limit_reached(epoch - 1); ++epoch) {
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            total_epochs = epoch;

            std::vector<Individual> combined;
            combined.reserve(population.size() * 2);
            for (const auto &ind : population) {
                combined.push_back(ind);
            }

            const int cur_pop = static_cast<int>(population.size());
            std::uniform_int_distribution<int> pop_dist(0, cur_pop - 1);
            for (int i = 0; i < config.population_size; ++i) {
                if (tracker.budget_exhausted()) {
                    break;
                }
                const int p1 = pop_dist(rng);
                const int p2 = pop_dist(rng);

                Genome child = (unit_dist(rng) < config.crossover_rate)
                                   ? crossover(population[static_cast<std::size_t>(p1)].genome,
                                               population[static_cast<std::size_t>(p2)].genome,
                                               rng)
                                   : population[static_cast<std::size_t>(p1)].genome;
                if (unit_dist(rng) < mut_trigger) {
                    child = mutate(child, rng);
                }
                ConstrainedObjectives res =
                    detail::eval_mo_unified(evaluate_objectives, child, tracker);
                detail::require(static_cast<int>(res.objectives.size()) == num_obj,
                                "NSGA3::solve: inconsistent objective vector size");
                combined.push_back(Individual{
                    std::move(child), std::move(res.objectives), res.violation, 0, 0.0});
            }

            auto fronts = detail::mo::fast_nondominated_sort(combined);
            std::vector<Individual> next_pop;
            detail::nsga3::niching_select(
                combined, fronts, ref_dirs, config.population_size, next_pop, rng);
            population = std::move(next_pop);

            if (config.record_history || !is_noop_observer_v<ObserverFn>) {
                snapshot.clear();
                for (const auto &ind : population) {
                    if (ind.rank == 0) {
                        snapshot.push_back(ind.objectives);
                    }
                }
                std::sort(snapshot.begin(), snapshot.end(), pareto::LexCostLess{});
                if constexpr (!is_noop_observer_v<ObserverFn>) {
                    observer(MOEpochSnapshot{epoch, tracker.eval_count(), snapshot});
                }
                if (config.record_history) {
                    history.push_back(snapshot);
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

        auto front = detail::mo::extract_rank0_front(population);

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
        const NSGA3Config &config = {},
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
        const NSGA3Config &config = {},
        ObserverFn &&observer = {}) {
        NSGA3Config eff = config;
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
        const NSGA3Config &config = {},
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
        const NSGA3Config &config = {},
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

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::AnyMultiObjectiveEvaluator<EvalFn, encoding::MixedGenome> &&
                 concepts::EpochObserver<ObserverFn, MOEpochSnapshot>
    static MultiObjectiveResult<encoding::MixedGenome> solve_mixed(
        const encoding::MixedSpace &space,
        EvalFn &&evaluate_objectives,
        const NSGA3Config &config = {},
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
