#pragma once

#include "../utilities/concepts.hpp"
#include "../utilities/operators.hpp"
#include "../utilities/result.hpp"
#include "../utilities/validation.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gene_gym {

template <typename State, typename MoveKey = std::uint64_t>
struct TabuNeighbor {
    State state;
    MoveKey move{};
};

struct TabuConfig {
    int max_iterations = 500;
    int patience = 80;
    int tabu_tenure = 15;
    /// Maximum sampled neighbors per step (0 = full enumeration for small problems:
    /// <= 24 permutation cities or <= 256 discrete neighbors; auto-caps larger dimensions).
    int neighbor_sample_size = 0;
    bool record_history = false;
    std::uint32_t seed = 42;
};

/**
 * @brief Generic Tabu Search solver with built-in discrete and permutation neighborhood helpers.
 */
class TabuSearch {
  public:
    template <typename State, typename EvalFn, typename BetterFn, typename NeighborsFn>
        requires concepts::ScoreComparator<BetterFn, EvalFn, State> &&
                 std::invocable<NeighborsFn &, const State &, int, std::mt19937 &>
    static auto solve(const State &initial_state,
                      EvalFn &&evaluate,
                      BetterFn &&is_better,
                      NeighborsFn &&generate_neighbors,
                      const TabuConfig &config = {}) {
        detail::require(config.max_iterations > 0, "TabuSearch::solve: max_iterations must be > 0");
        detail::require(config.tabu_tenure >= 0, "TabuSearch::solve: tabu_tenure must be >= 0");

        using Score = std::decay_t<decltype(evaluate(initial_state))>;
        using NeighborVec =
            std::decay_t<decltype(generate_neighbors(initial_state, 1, std::declval<std::mt19937 &>()))>;
        using MoveKey =
            std::decay_t<decltype(std::declval<const typename NeighborVec::value_type &>().move)>;

        std::mt19937 rng(config.seed);
        State current = initial_state;
        Score current_score = evaluate(current);
        State best = current;
        Score best_score = current_score;

        std::unordered_map<MoveKey, int> tabu_until;
        int converged_iter = 0;
        int total_iters = 0;
        std::vector<Score> history;
        if (config.record_history) {
            history.reserve(config.max_iterations);
        }

        for (int iter = 1; iter <= config.max_iterations; ++iter) {
            auto neighbors = generate_neighbors(current, iter, rng);
            if (neighbors.empty()) {
                break;
            }
            total_iters = iter;

            int best_admissible_idx = -1;
            Score best_admissible_score{};
            int best_fallback_idx = 0;
            Score best_fallback_score{};

            for (int i = 0; i < static_cast<int>(neighbors.size()); ++i) {
                const Score s = evaluate(neighbors[i].state);
                if (i == 0 || is_better(s, best_fallback_score)) {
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

            const int chosen_idx =
                (best_admissible_idx != -1) ? best_admissible_idx : best_fallback_idx;
            const Score chosen_score =
                (best_admissible_idx != -1) ? best_admissible_score : best_fallback_score;

            tabu_until[neighbors[chosen_idx].move] = iter + config.tabu_tenure;
            current = std::move(neighbors[chosen_idx].state);
            current_score = chosen_score;

            if (is_better(current_score, best_score)) {
                best = current;
                best_score = current_score;
                converged_iter = iter;
            }

            if (config.record_history) {
                history.push_back(best_score);
            }

            if (config.patience > 0 && (iter - converged_iter) >= config.patience) {
                break;
            }
        }

        return OptimizationResult<State, Score>{
            best_score, std::move(best), converged_iter, total_iters, std::move(history)};
    }

    /**
     * @brief Convenience wrapper for integer-vector optimization in [min_val, max_val].
     */
    template <typename EvalFn,
              typename BetterFn>
        requires concepts::ScoreComparator<BetterFn, EvalFn, std::vector<int>>
    static auto solve_discrete(int dimension,
                               int min_val,
                               int max_val,
                               EvalFn &&evaluate,
                               BetterFn &&is_better,
                               const TabuConfig &config = {}) {
        detail::require(dimension > 0, "TabuSearch::solve_discrete: dimension must be > 0");
        detail::require(min_val <= max_val, "TabuSearch::solve_discrete: min_val must be <= max_val");

        std::mt19937 init_rng(config.seed ^ 0x9e3779b9U);
        const std::vector<int> initial_state =
            detail::random_discrete(dimension, min_val, max_val, init_rng);

        const int max_neighbors =
            (max_val - min_val == 1) ? dimension : dimension * 2;
        const int sample_limit = config.neighbor_sample_size > 0
                                     ? std::min(config.neighbor_sample_size, max_neighbors)
                                     : (max_neighbors <= 256 ? max_neighbors : 256);

        auto neighbors_fn = [dimension, min_val, max_val, max_neighbors, sample_limit](
                                const std::vector<int> &cur, int, std::mt19937 &rng) {
            std::vector<TabuNeighbor<std::vector<int>, std::uint64_t>> neighbors;
            if (min_val == max_val) {
                return neighbors;
            }

            auto append_dim = [&](int u) {
                if (max_val - min_val == 1) {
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
                                         static_cast<std::uint32_t>(cand[u]);
                        neighbors.push_back({std::move(cand), key});
                    }
                }
            };

            neighbors.reserve(sample_limit);
            if (sample_limit >= max_neighbors) {
                for (int u = 0; u < dimension; ++u) {
                    append_dim(u);
                }
            } else {
                std::uniform_int_distribution<int> dim_dist(0, dimension - 1);
                std::unordered_set<int> seen_dims;
                seen_dims.reserve(sample_limit * 2);
                while (static_cast<int>(neighbors.size()) < sample_limit &&
                       static_cast<int>(seen_dims.size()) < dimension) {
                    const int u = dim_dist(rng);
                    if (seen_dims.insert(u).second) {
                        append_dim(u);
                    }
                }
                if (static_cast<int>(neighbors.size()) > sample_limit) {
                    neighbors.resize(sample_limit);
                }
            }
            return neighbors;
        };

        return solve(initial_state,
                     std::forward<EvalFn>(evaluate),
                     std::forward<BetterFn>(is_better),
                     neighbors_fn,
                     config);
    }

    /**
     * @brief Minimization shorthand for solve_discrete (defaults to std::less<>).
     */
    template <typename EvalFn>
        requires concepts::Evaluator<EvalFn, std::vector<int>>
    static auto solve_discrete(int dimension,
                               int min_val,
                               int max_val,
                               EvalFn &&evaluate,
                               const TabuConfig &config = {}) {
        return solve_discrete(
            dimension, min_val, max_val, std::forward<EvalFn>(evaluate), std::less<>{}, config);
    }

    /**
     * @brief Convenience wrapper for permutation optimization over {0, ..., n - 1} using 2-opt moves.
     */
    template <typename EvalFn,
              typename BetterFn>
        requires concepts::ScoreComparator<BetterFn, EvalFn, std::vector<int>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  BetterFn &&is_better,
                                  const TabuConfig &config = {}) {
        detail::require(n > 1, "TabuSearch::solve_permutation: n must be > 1");

        std::mt19937 init_rng(config.seed ^ 0xc2b2ae35U);
        const std::vector<int> initial_state = detail::random_permutation(n, init_rng);

        const int total_pairs = n * (n - 1) / 2;
        const int sample_limit = config.neighbor_sample_size > 0
                                     ? std::min(config.neighbor_sample_size, total_pairs)
                                     : (n <= 24 ? total_pairs : std::min(128, total_pairs));

        auto neighbors_fn = [n, total_pairs, sample_limit](
                                const std::vector<int> &cur, int, std::mt19937 &rng) {
            std::vector<TabuNeighbor<std::vector<int>, std::uint64_t>> neighbors;
            neighbors.reserve(sample_limit);

            if (sample_limit >= total_pairs) {
                for (int i = 0; i < n; ++i) {
                    for (int j = i + 1; j < n; ++j) {
                        const auto key =
                            (static_cast<std::uint64_t>(i) << 32) | static_cast<std::uint32_t>(j);
                        neighbors.push_back({detail::apply_2opt(cur, i, j), key});
                    }
                }
            } else {
                std::uniform_int_distribution<int> pos_dist(0, n - 1);
                std::unordered_set<std::uint64_t> seen;
                seen.reserve(sample_limit * 2);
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
                        neighbors.push_back({detail::apply_2opt(cur, i, j), key});
                    }
                }
            }
            return neighbors;
        };

        return solve(initial_state,
                     std::forward<EvalFn>(evaluate),
                     std::forward<BetterFn>(is_better),
                     neighbors_fn,
                     config);
    }

    /**
     * @brief Minimization shorthand for solve_permutation (defaults to std::less<>).
     */
    template <typename EvalFn>
        requires concepts::Evaluator<EvalFn, std::vector<int>>
    static auto solve_permutation(int n, EvalFn &&evaluate, const TabuConfig &config = {}) {
        return solve_permutation(n, std::forward<EvalFn>(evaluate), std::less<>{}, config);
    }
};

} // namespace gene_gym
