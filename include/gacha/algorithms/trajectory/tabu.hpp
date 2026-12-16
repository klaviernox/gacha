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
#include <cstdint>
#include <deque>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gacha {

template <typename State, typename MoveKey = std::uint64_t>
struct TabuNeighbor {
    State state;
    MoveKey move{};
};

struct TabuConfig : RunOptions {
    int tabu_tenure = 15;
    /// Maximum sampled neighbors per step (0 = full enumeration for small problems:
    /// <= 24 permutation items or <= 256 discrete neighbors; auto-caps larger dimensions).
    int neighbor_sample_size = 0;

    TabuConfig() noexcept {
        max_epochs = 500;
        patience = 80;
    }
};

/**
 * @brief Generic Tabu Search solver with discrete and permutation neighborhood helpers.
 */
class TabuSearch {
  public:
    template <typename State,
              typename EvalFn,
              typename BetterFn = concepts::LessComparator,
              typename NeighborsFn,
              typename ObserverFn = NoopObserver>
        requires concepts::ScoreComparator<BetterFn, EvalFn, State> &&
                 std::invocable<NeighborsFn &, const State &, int, std::mt19937 &> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<State, concepts::EvaluatedScore<EvalFn, State>>>
    static auto solve(const State &initial_state,
                      EvalFn &&evaluate,
                      BetterFn &&is_better,
                      NeighborsFn &&generate_neighbors,
                      const TabuConfig &config = {},
                      ObserverFn &&observer = {}) {
        detail::require(config.tabu_tenure >= 0, "TabuSearch::solve: tabu_tenure must be >= 0");

        using Score = concepts::EvaluatedScore<EvalFn, State>;
        using NeighborVec = std::decay_t<decltype(generate_neighbors(
            initial_state, 1, std::declval<std::mt19937 &>()))>;
        using MoveKey =
            std::decay_t<decltype(std::declval<const typename NeighborVec::value_type &>().move)>;

        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);

        State current = initial_state;
        Score current_score = tracker.evaluate(evaluate, current);
        State best = current;
        Score best_score = current_score;

        std::unordered_map<MoveKey, int> tabu_until;
        std::deque<std::pair<int, MoveKey>> expiry_queue;
        int total_iters = 0;
        std::vector<Score> history;
        std::vector<std::size_t> history_evals;
        if (config.record_history && config.max_epochs > 0) {
            history.reserve(static_cast<std::size_t>(config.max_epochs));
            history_evals.reserve(static_cast<std::size_t>(config.max_epochs));
        }

        for (int iter = 1; !tracker.epoch_limit_reached(iter - 1); ++iter) {
            while (!expiry_queue.empty() && expiry_queue.front().first <= iter) {
                const auto [exp_iter, exp_key] = expiry_queue.front();
                expiry_queue.pop_front();
                if (const auto it = tabu_until.find(exp_key);
                    it != tabu_until.end() && it->second <= iter) {
                    tabu_until.erase(it);
                }
            }
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            auto neighbors = generate_neighbors(current, iter, rng);
            if (neighbors.empty()) {
                tracker.set_stop_reason(StopReason::ConditionMet);
                break;
            }
            total_iters = iter;
            const Score prev_best = best_score;

            int best_admissible_idx = -1;
            Score best_admissible_score{};
            int best_fallback_idx = -1;
            Score best_fallback_score{};

            for (int i = 0; i < static_cast<int>(neighbors.size()); ++i) {
                if (i > 0 && tracker.budget_exhausted()) {
                    break;
                }
                const Score s = tracker.evaluate(evaluate, neighbors[i].state);
                if (best_fallback_idx == -1 || is_better(s, best_fallback_score)) {
                    best_fallback_idx = i;
                    best_fallback_score = s;
                }

                const auto it = tabu_until.find(neighbors[i].move);
                const bool is_tabu = (it != tabu_until.end() && it->second > iter);
                const bool aspiration = is_better(s, best_score);
                if (!is_tabu || aspiration) {
                    if (best_admissible_idx == -1 || is_better(s, best_admissible_score)) {
                        best_admissible_idx = i;
                        best_admissible_score = s;
                    }
                }
            }

            if (best_fallback_idx == -1) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }

            const int chosen_idx =
                (best_admissible_idx != -1) ? best_admissible_idx : best_fallback_idx;
            const Score chosen_score =
                (best_admissible_idx != -1) ? best_admissible_score : best_fallback_score;

            if (config.tabu_tenure > 0) {
                const int expire_at = iter + config.tabu_tenure;
                tabu_until[neighbors[chosen_idx].move] = expire_at;
                expiry_queue.emplace_back(expire_at, neighbors[chosen_idx].move);
            }
            current = std::move(neighbors[chosen_idx].state);
            current_score = chosen_score;

            if (is_better(current_score, best_score)) {
                best = current;
                best_score = current_score;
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
              typename NeighborsFn,
              typename ObserverFn = NoopObserver>
        requires concepts::Evaluator<EvalFn, State> &&
                 std::invocable<NeighborsFn &, const State &, int, std::mt19937 &> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<State, concepts::EvaluatedScore<EvalFn, State>>>
    static auto solve(const State &initial_state,
                      EvalFn &&evaluate,
                      NeighborsFn &&generate_neighbors,
                      const TabuConfig &config = {},
                      ObserverFn &&observer = {}) {
        return solve(initial_state,
                     std::forward<EvalFn>(evaluate),
                     concepts::LessComparator{},
                     std::forward<NeighborsFn>(generate_neighbors),
                     config,
                     std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Discrete integer-vector Tabu Search over `[min_val, max_val]^dimension`.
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
                               const TabuConfig &config = {},
                               ObserverFn &&observer = {}) {
        const encoding::DiscreteSpace space{dimension, min_val, max_val};
        space.validate();

        std::mt19937 init_rng(config.seed ^ 0x9e3779b9U);
        const std::vector<int> initial_state =
            encoding::random_discrete(dimension, min_val, max_val, init_rng);

        const bool is_binary =
            (static_cast<long long>(max_val) - static_cast<long long>(min_val) == 1);
        const int max_neighbors = is_binary ? dimension : dimension * 2;
        const int sample_limit = config.neighbor_sample_size > 0
                                     ? std::min(config.neighbor_sample_size, max_neighbors)
                                     : (max_neighbors <= 256 ? max_neighbors : 256);

        auto neighbors_fn = [dimension, min_val, max_val, is_binary, max_neighbors, sample_limit](
                                const std::vector<int> &cur, int, std::mt19937 &rng) {
            std::vector<TabuNeighbor<std::vector<int>, std::uint64_t>> neighbors;
            if (min_val == max_val) {
                return neighbors;
            }

            auto append_dim = [&](int u) {
                if (is_binary) {
                    auto cand = cur;
                    cand[u] = (cand[u] == min_val) ? max_val : min_val;
                    neighbors.push_back({std::move(cand), static_cast<std::uint64_t>(u)});
                } else {
                    if (cur[u] > min_val) {
                        auto cand = cur;
                        cand[u] -= 1;
                        const auto key = (static_cast<std::uint64_t>(u) << 32) |
                                         static_cast<std::uint32_t>(cand[u]);
                        neighbors.push_back({std::move(cand), key});
                    }
                    if (cur[u] < max_val) {
                        auto cand = cur;
                        cand[u] += 1;
                        const auto key = (static_cast<std::uint64_t>(u) << 32) |
                                         static_cast<std::uint32_t>(cur[u]);
                        neighbors.push_back({std::move(cand), key});
                    }
                }
            };

            neighbors.reserve(static_cast<std::size_t>(sample_limit));
            if (sample_limit >= max_neighbors) {
                for (int u = 0; u < dimension; ++u) {
                    append_dim(u);
                }
            } else {
                std::uniform_int_distribution<int> dim_dist(0, dimension - 1);
                std::unordered_set<int> seen_dims;
                seen_dims.reserve(static_cast<std::size_t>(sample_limit) * 2);
                while (static_cast<int>(neighbors.size()) < sample_limit &&
                       static_cast<int>(seen_dims.size()) < dimension) {
                    const int u = dim_dist(rng);
                    if (seen_dims.insert(u).second) {
                        append_dim(u);
                    }
                }
                if (static_cast<int>(neighbors.size()) > sample_limit) {
                    neighbors.resize(static_cast<std::size_t>(sample_limit));
                }
            }
            return neighbors;
        };

        return solve(initial_state,
                     std::forward<EvalFn>(evaluate),
                     std::forward<BetterFn>(is_better),
                     neighbors_fn,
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
                               const TabuConfig &config = {},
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
     * @brief Permutation Tabu Search over `{0, ..., n - 1}` using 2-opt moves.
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
                                  const TabuConfig &config = {},
                                  ObserverFn &&observer = {}) {
        const encoding::PermutationSpace space{n};
        space.validate();

        std::mt19937 init_rng(config.seed ^ 0xc2b2ae35U);
        const std::vector<int> initial_state = encoding::random_permutation(n, init_rng);

        const int total_pairs = n * (n - 1) / 2;
        const int sample_limit = config.neighbor_sample_size > 0
                                     ? std::min(config.neighbor_sample_size, total_pairs)
                                     : (n <= 24 ? total_pairs : std::min(128, total_pairs));

        auto neighbors_fn = [n, total_pairs, sample_limit](
                                const std::vector<int> &cur, int, std::mt19937 &rng) {
            std::vector<TabuNeighbor<std::vector<int>, std::uint64_t>> neighbors;
            neighbors.reserve(static_cast<std::size_t>(sample_limit));

            if (sample_limit >= total_pairs) {
                for (int i = 0; i < n; ++i) {
                    for (int j = i + 1; j < n; ++j) {
                        const auto key =
                            (static_cast<std::uint64_t>(i) << 32) | static_cast<std::uint32_t>(j);
                        neighbors.push_back({encoding::apply_2opt(cur, i, j), key});
                    }
                }
            } else {
                std::uniform_int_distribution<int> pos_dist(0, n - 1);
                std::unordered_set<std::uint64_t> seen;
                seen.reserve(static_cast<std::size_t>(sample_limit) * 2);
                while (static_cast<int>(neighbors.size()) < sample_limit) {
                    int i = pos_dist(rng);
                    int j = pos_dist(rng);
                    if (i == j) {
                        continue;
                    }
                    if (i > j) {
                        std::swap(i, j);
                    }
                    const auto key =
                        (static_cast<std::uint64_t>(i) << 32) | static_cast<std::uint32_t>(j);
                    if (seen.insert(key).second) {
                        neighbors.push_back({encoding::apply_2opt(cur, i, j), key});
                    }
                }
            }
            return neighbors;
        };

        return solve(initial_state,
                     std::forward<EvalFn>(evaluate),
                     std::forward<BetterFn>(is_better),
                     neighbors_fn,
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
                                  const TabuConfig &config = {},
                                  ObserverFn &&observer = {}) {
        return solve_permutation(n,
                                 std::forward<EvalFn>(evaluate),
                                 concepts::LessComparator{},
                                 config,
                                 std::forward<ObserverFn>(observer));
    }
};

} // namespace gacha
