#pragma once

#include "../../core/concepts.hpp"
#include "../../core/observer.hpp"
#include "../../core/result.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/discrete.hpp"
#include "../../encoding/permutation.hpp"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace gacha {

struct LNSConfig : RunOptions {
    double destroy_fraction = 0.25;

    LNSConfig() noexcept {
        max_epochs = 500;
        patience = 50;
    }
};

/**
 * @brief Generic Large Neighborhood Search (Destroy-and-Repair) solver with built-in discrete
 *        and permutation conveniences.
 */
class LargeNeighborhoodSearch {
  public:
    template <typename State,
              typename EvalFn,
              typename BetterFn = concepts::LessComparator,
              typename DestroyRepairFn,
              typename ObserverFn = NoopObserver>
        requires concepts::ScoreComparator<BetterFn, EvalFn, State> &&
                 std::invocable<DestroyRepairFn &, const State &, int, std::mt19937 &> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<State, concepts::EvaluatedScore<EvalFn, State>>>
    static auto solve(const State &initial_state,
                      EvalFn &&evaluate,
                      BetterFn &&is_better,
                      DestroyRepairFn &&destroy_and_repair,
                      const LNSConfig &config = {},
                      ObserverFn &&observer = {}) {
        using Score = concepts::EvaluatedScore<EvalFn, State>;
        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);

        State current = initial_state;
        Score current_score = tracker.evaluate(evaluate, current);
        State best = current;
        Score best_score = current_score;

        int total_iters = 0;
        std::vector<Score> history;
        std::vector<std::size_t> history_evals;
        if (config.record_history && config.max_epochs > 0) {
            history.reserve(static_cast<std::size_t>(config.max_epochs));
            history_evals.reserve(static_cast<std::size_t>(config.max_epochs));
        }

        for (int iter = 1; !tracker.epoch_limit_reached(iter - 1); ++iter) {
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            total_iters = iter;
            const Score prev_best = best_score;

            State candidate = destroy_and_repair(current, iter, rng);
            Score candidate_score = tracker.evaluate(evaluate, candidate);

            if (is_better(candidate_score, current_score)) {
                current = std::move(candidate);
                current_score = candidate_score;
                if (is_better(current_score, best_score)) {
                    best = current;
                    best_score = current_score;
                }
            }

            if (config.record_history) {
                history.push_back(best_score);
                history_evals.push_back(tracker.eval_count());
            }
            if constexpr (!is_noop_observer_v<ObserverFn>) {
                std::span<const State> cur_view(&current, 1);
                observer(EpochSnapshot<State, Score>{
                    iter, tracker.eval_count(), best_score, best, cur_view});
            }

            if (tracker.update_epoch(iter, best_score, prev_best, is_better)) {
                break;
            }
        }

        return OptimizationResult<State, Score>{best_score,
                                                std::move(best),
                                                tracker.converged_step(),
                                                total_iters,
                                                tracker.eval_count(),
                                                tracker.elapsed_ms(),
                                                tracker.stop_reason(),
                                                std::move(history),
                                                std::move(history_evals)};
    }

    template <typename State,
              typename EvalFn,
              typename DestroyRepairFn,
              typename ObserverFn = NoopObserver>
        requires concepts::Evaluator<EvalFn, State> &&
                 std::invocable<DestroyRepairFn &, const State &, int, std::mt19937 &> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<State, concepts::EvaluatedScore<EvalFn, State>>>
    static auto solve(const State &initial_state,
                      EvalFn &&evaluate,
                      DestroyRepairFn &&destroy_and_repair,
                      const LNSConfig &config = {},
                      ObserverFn &&observer = {}) {
        return solve(initial_state,
                     std::forward<EvalFn>(evaluate),
                     concepts::LessComparator{},
                     std::forward<DestroyRepairFn>(destroy_and_repair),
                     config,
                     std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Out-of-the-box discrete LNS destroying and resampling a random subset of coordinates.
     */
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
                               const LNSConfig &config = {},
                               ObserverFn &&observer = {}) {
        const encoding::DiscreteSpace space{dimension, min_val, max_val};
        space.validate();

        std::mt19937 init_rng(config.seed ^ 0x517cc1b7U);
        const std::vector<int> initial_state =
            encoding::random_discrete(dimension, min_val, max_val, init_rng);

        const int destroy_k = std::clamp(
            static_cast<int>(std::round(config.destroy_fraction * static_cast<double>(dimension))),
            1, dimension);

        auto op = [dimension, min_val, max_val, destroy_k](
                      const std::vector<int> &cur, int, std::mt19937 &rng) {
            std::vector<int> next = cur;
            if (min_val == max_val) {
                return next;
            }
            std::uniform_int_distribution<int> dim_dist(0, dimension - 1);
            std::uniform_int_distribution<int> val_dist(min_val, max_val);
            for (int t = 0; t < destroy_k; ++t) {
                const int idx = dim_dist(rng);
                if (max_val - min_val == 1) {
                    next[idx] = (next[idx] == min_val) ? max_val : min_val;
                } else {
                    next[idx] = val_dist(rng);
                }
            }
            return next;
        };

        return solve(initial_state,
                     std::forward<EvalFn>(evaluate),
                     std::forward<BetterFn>(is_better),
                     op,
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
                               const LNSConfig &config = {},
                               ObserverFn &&observer = {}) {
        return solve_discrete(dimension,
                              min_val,
                              max_val,
                              std::forward<EvalFn>(evaluate),
                              concepts::LessComparator{},
                              config,
                              std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Out-of-the-box permutation LNS removing and re-shuffling/re-inserting a random subsegment.
     */
    template <typename EvalFn,
              typename BetterFn = concepts::LessComparator,
              typename ObserverFn = NoopObserver>
        requires concepts::ScoreComparator<BetterFn, EvalFn, std::vector<int>> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  BetterFn &&is_better,
                                  const LNSConfig &config = {},
                                  ObserverFn &&observer = {}) {
        const encoding::PermutationSpace space{n};
        space.validate();

        std::mt19937 init_rng(config.seed ^ 0x3b8f91a5U);
        const std::vector<int> initial_state = encoding::random_permutation(n, init_rng);

        const int destroy_k = std::clamp(
            static_cast<int>(std::round(config.destroy_fraction * static_cast<double>(n))),
            2, std::max(2, n - 1));

        auto op = [n, destroy_k](const std::vector<int> &cur, int iter, std::mt19937 &rng) {
            // Alternate between random ruin-and-reinsert and 2-opt subsegment reversal
            if (iter % 2 == 0) {
                std::uniform_int_distribution<int> pos_dist(0, n - 1);
                int i = pos_dist(rng);
                int j = pos_dist(rng);
                if (i == j) {
                    j = (i + 1) % n;
                }
                return encoding::apply_2opt(cur, i, j);
            }
            std::vector<int> indices(static_cast<std::size_t>(n));
            std::iota(indices.begin(), indices.end(), 0);
            std::ranges::shuffle(indices, rng);

            std::vector<bool> removed_mask(static_cast<std::size_t>(n), false);
            std::vector<int> removed;
            removed.reserve(static_cast<std::size_t>(destroy_k));
            for (int k = 0; k < destroy_k; ++k) {
                const int pos = indices[static_cast<std::size_t>(k)];
                removed_mask[static_cast<std::size_t>(pos)] = true;
                removed.push_back(cur[static_cast<std::size_t>(pos)]);
            }

            std::vector<int> next;
            next.reserve(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                if (!removed_mask[static_cast<std::size_t>(i)]) {
                    next.push_back(cur[static_cast<std::size_t>(i)]);
                }
            }
            std::ranges::shuffle(removed, rng);
            for (int node : removed) {
                std::uniform_int_distribution<std::size_t> ins_dist(0, next.size());
                next.insert(next.begin() + static_cast<std::ptrdiff_t>(ins_dist(rng)), node);
            }
            return next;
        };

        return solve(initial_state,
                     std::forward<EvalFn>(evaluate),
                     std::forward<BetterFn>(is_better),
                     op,
                     config,
                     std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::Evaluator<EvalFn, std::vector<int>> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  const LNSConfig &config = {},
                                  ObserverFn &&observer = {}) {
        return solve_permutation(n,
                                 std::forward<EvalFn>(evaluate),
                                 concepts::LessComparator{},
                                 config,
                                 std::forward<ObserverFn>(observer));
    }
};

} // namespace gacha
