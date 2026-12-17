#pragma once

#include "../../core/batch_eval.hpp"
#include "../../core/bounds.hpp"
#include "../../core/concepts.hpp"
#include "../../core/observer.hpp"
#include "../../core/result.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/continuous.hpp"
#include "../../encoding/discrete.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

namespace gacha {

struct WOAConfig : RunOptions {
    int population_size = 40;
    double spiral_b = 1.0;
    ContinuousBounds bounds{};

    WOAConfig() noexcept {
        max_epochs = 300;
        patience = 30;
    }
};

namespace detail {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

template <typename Coord, typename Score>
struct WhaleAgent {
    std::vector<Coord> pos;
    Score score{};
};

template <typename Coord,
          typename Score,
          typename RepairFn,
          typename EvalFn,
          typename BetterFn>
bool step_woa_swarm(std::vector<WhaleAgent<Coord, Score>> &whales,
                    WhaleAgent<Coord, Score> &best,
                    int epoch,
                    int max_epochs,
                    double spiral_b,
                    RepairFn &&repair,
                    EvalFn &&evaluate,
                    BetterFn &&is_better,
                    StopTracker &tracker,
                    std::mt19937 &rng) {
    const int pop_size = static_cast<int>(whales.size());
    const int dimension = static_cast<int>(best.pos.size());
    const double denom = static_cast<double>(std::max(1, max_epochs));
    const double a = std::max(0.0, 2.0 - 2.0 * static_cast<double>(epoch) / denom);

    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
    std::uniform_real_distribution<double> spiral_dist(-1.0, 1.0);
    std::uniform_int_distribution<int> pop_dist(0, pop_size - 1);

    bool improved = false;
    const std::size_t max_batch = tracker.remaining_budget(whales.size());
    if (max_batch == 0) {
        return false;
    }

    std::vector<std::vector<Coord>> batch_pos;
    if constexpr (concepts::BatchEvaluator<EvalFn, std::vector<Coord>>) {
        batch_pos.resize(max_batch);
    }
    for (std::size_t si = 0; si < max_batch; ++si) {
        const int i = static_cast<int>(si);
        auto &w = whales[si];
        const double r1 = unit_dist(rng);
        const double r2 = unit_dist(rng);
        const double A = 2.0 * a * r1 - a;
        const double C = 2.0 * r2;
        const double prob = unit_dist(rng);

        auto assign_coord = [](std::size_t idx, double raw, std::vector<Coord> &out) {
            if constexpr (std::is_integral_v<Coord>) {
                const double clamped = std::clamp(
                    raw,
                    static_cast<double>(std::numeric_limits<Coord>::lowest()),
                    static_cast<double>(std::numeric_limits<Coord>::max()));
                out[idx] = static_cast<Coord>(std::llround(clamped));
            } else {
                out[idx] = raw;
            }
        };

        if (prob < 0.5) {
            if (std::fabs(A) < 1.0) {
                for (int d = 0; d < dimension; ++d) {
                    const std::size_t idx = static_cast<std::size_t>(d);
                    const double b_val = static_cast<double>(best.pos[idx]);
                    const double dist = std::fabs(C * b_val - static_cast<double>(w.pos[idx]));
                    assign_coord(idx, b_val - A * dist, w.pos);
                }
            } else {
                int rand_idx = pop_dist(rng);
                if (rand_idx == i) {
                    rand_idx = (i + 1) % pop_size;
                }
                const auto &rand_w = whales[static_cast<std::size_t>(rand_idx)].pos;
                for (int d = 0; d < dimension; ++d) {
                    const std::size_t idx = static_cast<std::size_t>(d);
                    const double r_val = static_cast<double>(rand_w[idx]);
                    const double dist = std::fabs(C * r_val - static_cast<double>(w.pos[idx]));
                    assign_coord(idx, r_val - A * dist, w.pos);
                }
            }
        } else {
            const double l = spiral_dist(rng);
            const double factor = std::exp(spiral_b * l) * std::cos(kTwoPi * l);
            for (int d = 0; d < dimension; ++d) {
                const std::size_t idx = static_cast<std::size_t>(d);
                const double b_val = static_cast<double>(best.pos[idx]);
                const double dist = std::fabs(b_val - static_cast<double>(w.pos[idx]));
                assign_coord(idx, dist * factor + b_val, w.pos);
            }
        }

        repair(w.pos);
        if constexpr (concepts::BatchEvaluator<EvalFn, std::vector<Coord>>) {
            batch_pos[si] = w.pos;
        } else {
            w.score = tracker.evaluate(evaluate, w.pos);
        }
    }

    if constexpr (concepts::BatchEvaluator<EvalFn, std::vector<Coord>>) {
        std::vector<Score> batch_scores;
        evaluate_batch(evaluate, std::span<const std::vector<Coord>>(batch_pos), batch_scores, tracker);
        for (std::size_t si = 0; si < max_batch; ++si) {
            whales[si].score = batch_scores[si];
        }
    }
    for (std::size_t si = 0; si < max_batch; ++si) {
        if (is_better(whales[si].score, best.score)) {
            best = whales[si];
            improved = true;
        }
    }

    return improved;
}

template <typename Coord,
          typename Score,
          typename InitFn,
          typename RepairFn,
          typename EvalFn,
          typename BetterFn,
          typename ObserverFn>
OptimizationResult<std::vector<Coord>, Score> run_woa_core(InitFn &&init_pos,
                                                           RepairFn &&repair,
                                                           EvalFn &&evaluate,
                                                           BetterFn &&is_better,
                                                           const WOAConfig &config,
                                                           ObserverFn &&observer) {
    detail::require(config.population_size > 1,
                    "WhaleOptimization: population_size must be > 1");
    StopTracker tracker(config);
    std::mt19937 rng(config.seed);

    std::vector<WhaleAgent<Coord, Score>> whales(
        static_cast<std::size_t>(config.population_size));
    WhaleAgent<Coord, Score> best{};
    bool has_best = false;

    std::vector<std::vector<Coord>> init_pos_batch;
    init_pos_batch.reserve(whales.size());
    for (auto &w : whales) {
        w.pos = init_pos(rng);
        repair(w.pos);
        init_pos_batch.push_back(w.pos);
    }
    const std::size_t init_cap = tracker.remaining_budget(init_pos_batch.size());
    std::vector<Score> init_scores;
    evaluate_batch(evaluate,
                   std::span<const std::vector<Coord>>(init_pos_batch.data(), init_cap),
                   init_scores,
                   tracker);
    for (std::size_t i = 0; i < init_cap; ++i) {
        whales[i].score = init_scores[i];
        if (!has_best || is_better(whales[i].score, best.score)) {
            has_best = true;
            best = whales[i];
        }
    }

    std::vector<std::vector<Coord>> observer_agents;
    if constexpr (!is_noop_observer_v<ObserverFn>) {
        observer_agents.resize(whales.size());
    }

    const int epoch_scale = (config.max_epochs > 0)
                                ? config.max_epochs
                                : std::max(1, static_cast<int>(config.max_evals /
                                                               static_cast<std::size_t>(config.population_size)));
    int total_epochs = 0;
    std::vector<Score> history;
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
        const Score prev_best = best.score;

        step_woa_swarm(whales,
                       best,
                       epoch,
                       epoch_scale,
                       config.spiral_b,
                       repair,
                       evaluate,
                       is_better,
                       tracker,
                       rng);

        if (config.record_history) {
            history.push_back(best.score);
            history_evals.push_back(tracker.eval_count());
        }
        if constexpr (!is_noop_observer_v<ObserverFn>) {
            for (std::size_t i = 0; i < whales.size(); ++i) {
                observer_agents[i] = whales[i].pos;
            }
            observer(EpochSnapshot<std::vector<Coord>, Score>{
                epoch, tracker.eval_count(), best.score, best.pos, observer_agents});
        }

        if (tracker.update_epoch(epoch, best.score, prev_best, is_better)) {
            break;
        }
    }

    return OptimizationResult<std::vector<Coord>, Score>{best.score,
                                                         std::move(best.pos),
                                                         tracker.converged_step(),
                                                         total_epochs,
                                                         tracker.eval_count(),
                                                         tracker.elapsed_ms(),
                                                         tracker.stop_reason(),
                                                         std::move(history),
                                                         std::move(history_evals)};
}

} // namespace detail

/**
 * @brief Unified Whale Optimization Algorithm (WOA) for continuous and discrete problems.
 */
class WhaleOptimization {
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
        const WOAConfig &config = {},
        ObserverFn &&observer = {}) {
        const encoding::ContinuousSpace space{dimension, init_low, init_high, config.bounds};
        space.validate();

        auto init_fn = [&space](std::mt19937 &rng) {
            return encoding::random_continuous(space, rng);
        };
        auto repair_fn = [&bounds = space.bounds](std::vector<double> &pos) {
            apply_bounds(pos, bounds);
        };

        return detail::run_woa_core<double, double>(init_fn,
                                                    repair_fn,
                                                    std::forward<EvalFn>(fitness),
                                                    concepts::LessComparator{},
                                                    config,
                                                    std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires (concepts::ContinuousObjective<EvalFn> ||
                  concepts::BatchEvaluator<EvalFn, std::vector<double>>) &&
                 concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<double>, double>>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        const ContinuousBounds &bounds,
        EvalFn &&fitness,
        const WOAConfig &config = {},
        ObserverFn &&observer = {}) {
        WOAConfig eff = config;
        eff.bounds = bounds;
        return solve_continuous(dimension,
                                bounds.low,
                                bounds.high,
                                std::forward<EvalFn>(fitness),
                                eff,
                                std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn,
              typename BetterFn = concepts::LessComparator,
              typename ObserverFn = NoopObserver>
        requires concepts::ScoreComparator<BetterFn, EvalFn, std::vector<int>> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_discrete(int dimension,
                               int min_val,
                               int max_val,
                               EvalFn &&evaluate,
                               BetterFn &&is_better,
                               const WOAConfig &config = {},
                               ObserverFn &&observer = {}) {
        const encoding::DiscreteSpace space{dimension, min_val, max_val};
        space.validate();

        using Score = concepts::EvaluatedScore<EvalFn, std::vector<int>>;

        auto init_fn = [dimension, min_val, max_val](std::mt19937 &rng) {
            return encoding::random_discrete(dimension, min_val, max_val, rng);
        };
        auto repair_fn = [min_val, max_val](std::vector<int> &pos) {
            for (int &x : pos) {
                x = std::clamp(x, min_val, max_val);
            }
        };

        return detail::run_woa_core<int, Score>(init_fn,
                                                repair_fn,
                                                std::forward<EvalFn>(evaluate),
                                                std::forward<BetterFn>(is_better),
                                                config,
                                                std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::Evaluator<EvalFn, std::vector<int>> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_discrete(int dimension,
                               int min_val,
                               int max_val,
                               EvalFn &&evaluate,
                               const WOAConfig &config = {},
                               ObserverFn &&observer = {}) {
        return solve_discrete(dimension,
                              min_val,
                              max_val,
                              std::forward<EvalFn>(evaluate),
                              concepts::LessComparator{},
                              config,
                              std::forward<ObserverFn>(observer));
    }
};

} // namespace gacha
