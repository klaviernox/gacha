#pragma once

#include <cassert>
#include <cstdint>
#include <random>
#include <type_traits>
#include <unordered_map>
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
    bool record_history = false;
    std::uint32_t seed = std::random_device{}();
};

template <typename State, typename Score>
struct TabuResult {
    Score best_score;
    State best_state;
    int converged_iteration = 0;
    int total_iterations = 0;
    std::vector<Score> history{};
};

/**
 * @brief Generic Tabu Search solver for combinatorial optimization.
 *
 * Uses short-term recency tabu memory keyed by @p MoveKey with standard aspiration
 * (a tabu move is always accepted if it improves the global best score).
 */
class TabuSearch {
  public:
    template <typename State, typename EvalFn, typename BetterFn, typename NeighborsFn>
    static auto solve(const State &initial_state,
                      EvalFn &&evaluate,
                      BetterFn &&is_better,
                      NeighborsFn &&generate_neighbors,
                      const TabuConfig &config = {}) {
        assert(config.max_iterations > 0);
        assert(config.tabu_tenure >= 0);

        using Score = std::decay_t<decltype(evaluate(initial_state))>;
        using NeighborVec =
            std::decay_t<decltype(generate_neighbors(initial_state, 1, std::declval<std::mt19937 &>()))>;
        using MoveKey = std::decay_t<decltype(std::declval<const typename NeighborVec::value_type &>().move)>;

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

        return TabuResult<State, Score>{
            best_score, std::move(best), converged_iter, total_iters, std::move(history)};
    }
};

} // namespace gene_gym
