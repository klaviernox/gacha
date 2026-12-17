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
#include <random>
#include <utility>
#include <vector>

namespace gacha {

struct NSGA2Config : RunOptions {
    int population_size = 100;
    double crossover_rate = 0.9;
    /// Per-genome mutation trigger rate (generic/discrete/permutation) or per-variable
    /// probability when > 0 in continuous mode (<= 0 defaults to 0.2 or 1/dim respectively).
    double mutation_rate = 0.0;
    double eta_c = 20.0; // SBX distribution index (continuous/mixed)
    double eta_m = 20.0; // Polynomial mutation index (continuous/mixed)
    ContinuousBounds bounds{};

    NSGA2Config() noexcept {
        max_epochs = 250;
        patience = 0;
    }
};

namespace detail {

template <typename Genome>
void assign_crowding_distance(std::vector<mo::MOIndividual<Genome>> &pop,
                              const std::vector<int> &front) {
    const int l = static_cast<int>(front.size());
    if (l == 0) {
        return;
    }
    for (int idx : front) {
        pop[static_cast<std::size_t>(idx)].crowding = 0.0;
    }
    if (l <= 2) {
        for (int idx : front) {
            pop[static_cast<std::size_t>(idx)].crowding = std::numeric_limits<double>::infinity();
        }
        return;
    }

    const std::size_t num_obj = pop[static_cast<std::size_t>(front.front())].objectives.size();
    std::vector<int> sorted = front;

    for (std::size_t m = 0; m < num_obj; ++m) {
        std::sort(sorted.begin(), sorted.end(), [&](int a, int b) {
            const double va = pop[static_cast<std::size_t>(a)].objectives[m];
            const double vb = pop[static_cast<std::size_t>(b)].objectives[m];
            if (std::isnan(va)) {
                return false;
            }
            if (std::isnan(vb)) {
                return true;
            }
            return va < vb;
        });

        pop[static_cast<std::size_t>(sorted.front())].crowding =
            std::numeric_limits<double>::infinity();
        pop[static_cast<std::size_t>(sorted.back())].crowding =
            std::numeric_limits<double>::infinity();

        const double obj_min = pop[static_cast<std::size_t>(sorted.front())].objectives[m];
        const double obj_max = pop[static_cast<std::size_t>(sorted.back())].objectives[m];
        const double span = obj_max - obj_min;
        if (!std::isfinite(span) || span <= 1e-12) {
            continue;
        }

        for (int k = 1; k < l - 1; ++k) {
            auto &cur = pop[static_cast<std::size_t>(sorted[static_cast<std::size_t>(k)])];
            if (std::isfinite(cur.crowding)) {
                const double delta =
                    pop[static_cast<std::size_t>(sorted[static_cast<std::size_t>(k + 1)])].objectives[m] -
                    pop[static_cast<std::size_t>(sorted[static_cast<std::size_t>(k - 1)])].objectives[m];
                if (std::isfinite(delta)) {
                    cur.crowding += delta / span;
                }
            }
        }
    }
}

template <typename Genome>
bool crowded_less(const mo::MOIndividual<Genome> &a,
                  const mo::MOIndividual<Genome> &b) noexcept {
    return (a.rank < b.rank) || (a.rank == b.rank && a.crowding > b.crowding);
}

} // namespace detail

/**
 * @brief Non-dominated Sorting Genetic Algorithm II (NSGA-II) for unconstrained and
 *        constrained multi-objective minimization.
 */
class NSGA2 {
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
                                              const NSGA2Config &config = {},
                                              bool continuous_per_var_mutation = false,
                                              ObserverFn &&observer = {}) {
        detail::require(config.population_size >= 4,
                        "NSGA2::solve: population_size must be >= 4");
        detail::require(config.crossover_rate >= 0.0 && config.crossover_rate <= 1.0,
                        "NSGA2::solve: crossover_rate must be in [0, 1]");
        detail::require(config.mutation_rate >= 0.0 && config.mutation_rate <= 1.0,
                        "NSGA2::solve: mutation_rate must be in [0, 1]");
        detail::require(config.eta_c >= 0.0 && config.eta_m >= 0.0,
                        "NSGA2::solve: eta_c and eta_m must be >= 0");

        using Individual = detail::mo::MOIndividual<Genome>;
        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        std::vector<Individual> population;
        population.reserve(static_cast<std::size_t>(config.population_size));
        std::size_t num_obj = 0;
        for (int i = 0; i < config.population_size; ++i) {
            if (i > 0 && tracker.budget_exhausted()) {
                break;
            }
            Genome g = init_genome(rng);
            ConstrainedObjectives res = detail::eval_mo_unified(evaluate_objectives, g, tracker);
            if (i == 0) {
                num_obj = res.objectives.size();
                detail::require(num_obj > 0,
                                "NSGA2::solve: objective vector must not be empty");
            } else {
                detail::require(res.objectives.size() == num_obj,
                                "NSGA2::solve: inconsistent objective vector size");
            }
            population.push_back(
                Individual{std::move(g), std::move(res.objectives), res.violation, 0, 0.0});
        }

        auto assign_ranks_and_crowding = [&](std::vector<Individual> &pop) {
            auto fronts = detail::mo::fast_nondominated_sort(pop);
            for (const auto &front : fronts) {
                detail::assign_crowding_distance(pop, front);
            }
            return fronts;
        };
        assign_ranks_and_crowding(population);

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
                const int a1 = pop_dist(rng);
                const int b1 = pop_dist(rng);
                const int p1 = detail::crowded_less(population[static_cast<std::size_t>(a1)],
                                                    population[static_cast<std::size_t>(b1)])
                                   ? a1
                                   : b1;

                const int a2 = pop_dist(rng);
                const int b2 = pop_dist(rng);
                const int p2 = detail::crowded_less(population[static_cast<std::size_t>(a2)],
                                                    population[static_cast<std::size_t>(b2)])
                                   ? a2
                                   : b2;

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
                detail::require(res.objectives.size() == num_obj,
                                "NSGA2::solve: inconsistent objective vector size");
                combined.push_back(Individual{
                    std::move(child), std::move(res.objectives), res.violation, 0, 0.0});
            }

            auto fronts = detail::mo::fast_nondominated_sort(combined);
            std::vector<Individual> next_pop;
            next_pop.reserve(static_cast<std::size_t>(config.population_size));

            for (auto &front : fronts) {
                detail::assign_crowding_distance(combined, front);
                if (static_cast<int>(next_pop.size() + front.size()) <= config.population_size) {
                    for (int idx : front) {
                        next_pop.push_back(std::move(combined[static_cast<std::size_t>(idx)]));
                    }
                } else {
                    std::sort(front.begin(), front.end(), [&](int lhs, int rhs) {
                        return combined[static_cast<std::size_t>(lhs)].crowding >
                               combined[static_cast<std::size_t>(rhs)].crowding;
                    });
                    const int need = config.population_size - static_cast<int>(next_pop.size());
                    for (int k = 0; k < need; ++k) {
                        next_pop.push_back(std::move(
                            combined[static_cast<std::size_t>(front[static_cast<std::size_t>(k)])]));
                    }
                    break;
                }
            }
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

        assign_ranks_and_crowding(population);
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
        const NSGA2Config &config = {},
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
        const NSGA2Config &config = {},
        ObserverFn &&observer = {}) {
        NSGA2Config eff = config;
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
        const NSGA2Config &config = {},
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
        const NSGA2Config &config = {},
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
     * @brief Mixed-integer multi-objective NSGA-II over a heterogeneous @p MixedSpace.
     */
    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::AnyMultiObjectiveEvaluator<EvalFn, encoding::MixedGenome> &&
                 concepts::EpochObserver<ObserverFn, MOEpochSnapshot>
    static MultiObjectiveResult<encoding::MixedGenome> solve_mixed(
        const encoding::MixedSpace &space,
        EvalFn &&evaluate_objectives,
        const NSGA2Config &config = {},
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
