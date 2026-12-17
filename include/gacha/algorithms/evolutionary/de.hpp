#pragma once

#include "../../core/batch_eval.hpp"
#include "../../core/bounds.hpp"
#include "../../core/concepts.hpp"
#include "../../core/observer.hpp"
#include "../../core/result.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/continuous.hpp"

#include <cstddef>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace gacha {

enum class DEStrategy {
    Rand1Bin,          // DE/rand/1/bin (robust multimodal exploration)
    Best1Bin,          // DE/best/1/bin (faster local/unimodal convergence)
    CurrentToBest1Bin, // DE/current-to-best/1/bin (balanced exploration + exploitation)
};

struct DEConfig : RunOptions {
    int population_size = 50;
    double mutation_factor = 0.7; // Differential weight F > 0
    double crossover_rate = 0.9;  // Binomial crossover probability CR in [0, 1]
    DEStrategy strategy = DEStrategy::Rand1Bin;
    ContinuousBounds bounds{};

    DEConfig() noexcept {
        max_epochs = 400;
        patience = 40;
    }
};

/**
 * @brief Differential Evolution (DE) solver for continuous minimization.
 */
class DifferentialEvolution {
  public:
    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires (concepts::ContinuousObjective<EvalFn> ||
                  concepts::BatchEvaluator<EvalFn, std::vector<double>>) &&
                 concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<double>, double>>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        double init_low,
        double init_high,
        EvalFn &&fitness,
        const DEConfig &config = {},
        ObserverFn &&observer = {}) {
        const encoding::ContinuousSpace space{dimension, init_low, init_high, config.bounds};
        space.validate();
        detail::require(config.population_size >= 4,
                        "DifferentialEvolution: population_size must be >= 4");
        detail::require(config.mutation_factor > 0.0 && config.crossover_rate >= 0.0 &&
                            config.crossover_rate <= 1.0,
                        "DifferentialEvolution: invalid mutation_factor or crossover_rate");

        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
        std::uniform_int_distribution<int> pop_dist(0, config.population_size - 1);
        std::uniform_int_distribution<int> dim_dist(0, dimension - 1);

        std::vector<std::vector<double>> pop(static_cast<std::size_t>(config.population_size),
                                             std::vector<double>(static_cast<std::size_t>(dimension)));
        std::vector<double> scores(static_cast<std::size_t>(config.population_size),
                                   std::numeric_limits<double>::max());

        double best_value = std::numeric_limits<double>::infinity();
        std::vector<double> best_pos(static_cast<std::size_t>(dimension), 0.0);

        for (int i = 0; i < config.population_size; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            encoding::sample_continuous(pop[idx], space, rng);
        }
        {
            const std::size_t budget_cap =
                (config.max_evals > 0 && config.max_evals < static_cast<std::size_t>(config.population_size))
                    ? config.max_evals
                    : static_cast<std::size_t>(config.population_size);
            std::vector<double> init_scores;
            evaluate_batch(fitness,
                           std::span<const std::vector<double>>(pop.data(), budget_cap),
                           init_scores,
                           tracker);
            for (std::size_t idx = 0; idx < budget_cap; ++idx) {
                scores[idx] = init_scores[idx];
                if (idx == 0 || scores[idx] < best_value) {
                    best_value = scores[idx];
                    best_pos = pop[idx];
                }
            }
        }

        auto pick_distinct = [&](int exclude1, int exclude2, int exclude3) {
            int idx = pop_dist(rng);
            while (idx == exclude1 || idx == exclude2 || idx == exclude3) {
                idx = pop_dist(rng);
            }
            return idx;
        };

        std::vector<std::vector<double>> trials(
            static_cast<std::size_t>(config.population_size),
            std::vector<double>(static_cast<std::size_t>(dimension)));
        std::vector<double> trial_scores;
        int total_epochs = 0;
        std::vector<double> history;
        std::vector<std::size_t> history_evals;
        if (config.record_history && config.max_epochs > 0) {
            history.reserve(static_cast<std::size_t>(config.max_epochs));
            history_evals.reserve(static_cast<std::size_t>(config.max_epochs));
        }

        for (int epoch = 1; !tracker.epoch_limit_reached(epoch - 1); ++epoch) {
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            total_epochs = epoch;
            const double prev_best = best_value;

            const std::size_t max_batch =
                (config.max_evals > 0)
                    ? std::min<std::size_t>(static_cast<std::size_t>(config.population_size),
                                            config.max_evals - tracker.eval_count())
                    : static_cast<std::size_t>(config.population_size);

            for (std::size_t si = 0; si < max_batch; ++si) {
                const int i = static_cast<int>(si);
                const int r1 = pick_distinct(i, -1, -1);
                const int r2 = pick_distinct(i, r1, -1);
                const int r3 = (config.strategy == DEStrategy::Rand1Bin)
                                   ? pick_distinct(i, r1, r2)
                                   : -1;

                const int j_rand = dim_dist(rng);
                for (int d = 0; d < dimension; ++d) {
                    const std::size_t sd = static_cast<std::size_t>(d);
                    if (d == j_rand || unit_dist(rng) < config.crossover_rate) {
                        if (config.strategy == DEStrategy::Rand1Bin) {
                            trials[si][sd] = pop[r1][sd] +
                                             config.mutation_factor * (pop[r2][sd] - pop[r3][sd]);
                        } else if (config.strategy == DEStrategy::Best1Bin) {
                            trials[si][sd] = best_pos[sd] +
                                             config.mutation_factor * (pop[r1][sd] - pop[r2][sd]);
                        } else {
                            trials[si][sd] = pop[si][sd] +
                                             config.mutation_factor * (best_pos[sd] - pop[si][sd]) +
                                             config.mutation_factor * (pop[r1][sd] - pop[r2][sd]);
                        }
                    } else {
                        trials[si][sd] = pop[si][sd];
                    }
                }
                detail::apply_bounds_unchecked(trials[si], space.bounds);
            }

            evaluate_batch(fitness,
                           std::span<const std::vector<double>>(trials.data(), max_batch),
                           trial_scores, tracker);

            for (std::size_t si = 0; si < max_batch; ++si) {
                if (trial_scores[si] <= scores[si]) {
                    std::swap(pop[si], trials[si]);
                    scores[si] = trial_scores[si];
                    if (trial_scores[si] < best_value) {
                        best_value = trial_scores[si];
                        best_pos = pop[si];
                    }
                }
            }

            if (config.record_history) {
                history.push_back(best_value);
                history_evals.push_back(tracker.eval_count());
            }
            if constexpr (!is_noop_observer_v<ObserverFn>) {
                observer(EpochSnapshot<std::vector<double>, double>{
                    epoch, tracker.eval_count(), best_value, best_pos, pop});
            }

            if (tracker.update_epoch(epoch, best_value, prev_best, concepts::LessComparator{})) {
                break;
            }
        }

        return OptimizationResult<std::vector<double>, double>{best_value,
                                                             std::move(best_pos),
                                                             tracker.converged_step(),
                                                             total_epochs,
                                                             tracker.eval_count(),
                                                             tracker.elapsed_ms(),
                                                             tracker.stop_reason(),
                                                             std::move(history),
                                                             std::move(history_evals)};
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires (concepts::ContinuousObjective<EvalFn> ||
                  concepts::BatchEvaluator<EvalFn, std::vector<double>>) &&
                 concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<double>, double>>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        const ContinuousBounds &bounds,
        EvalFn &&fitness,
        const DEConfig &config = {},
        ObserverFn &&observer = {}) {
        DEConfig eff = config;
        eff.bounds = bounds;
        return solve_continuous(dimension,
                                bounds.low,
                                bounds.high,
                                std::forward<EvalFn>(fitness),
                                eff,
                                std::forward<ObserverFn>(observer));
    }
};

} // namespace gacha
