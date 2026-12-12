#pragma once

#include "../utilities/concepts.hpp"
#include "../utilities/result.hpp"
#include "../utilities/validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <numeric>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

namespace gene_gym {

struct ACOConfig {
    int ant_count = 40;
    int max_epochs = 60;
    double alpha = 1.0;       // Pheromone exponent
    double beta = 3.0;        // Heuristic desirability exponent
    double persistence = 0.9; // Pheromone retention factor per epoch (1 - evaporation)
    double q = 1.0;           // Base pheromone deposit factor
    int patience = 0;         // Early stop after `patience` epochs without improvement (<= 0 disables)
    bool record_history = false;
    std::uint32_t seed = 42;
};

/**
 * @brief Domain-agnostic Rank-Based Ant Colony Optimization (ACO) for permutation problems.
 *
 * Constructs permutations over {0, ..., n - 1} guided by learned edge pheromone trails and
 * an optional pairwise heuristic desirability matrix (defaults to uniform 1.0 if omitted).
 */
class AntColony {
  public:
    /**
     * @brief Builds an inverse-cost desirability matrix from any pairwise edge-cost matrix.
     */
    template <typename T>
    static std::vector<std::vector<double>> heuristic_from_costs(
        const std::vector<std::vector<T>> &cost_matrix) {
        const int n = static_cast<int>(cost_matrix.size());
        detail::require(n > 1, "AntColony::heuristic_from_costs: matrix size must be > 1");
        std::vector<std::vector<double>> eta(n, std::vector<double>(n, 0.0));
        for (int i = 0; i < n; ++i) {
            detail::require(static_cast<int>(cost_matrix[i].size()) == n,
                            "AntColony::heuristic_from_costs: cost matrix must be square");
            for (int j = 0; j < n; ++j) {
                if (i == j || cost_matrix[i][j] < 0) {
                    eta[i][j] = 0.0;
                } else if (cost_matrix[i][j] == 0) {
                    eta[i][j] = 1.0;
                } else {
                    eta[i][j] = 1.0 / static_cast<double>(cost_matrix[i][j]);
                }
            }
        }
        return eta;
    }

    template <typename Score = void,
              typename EvalFn,
              typename BetterFn>
        requires concepts::ScoreComparator<BetterFn, EvalFn, std::vector<int>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  BetterFn &&is_better,
                                  const ACOConfig &config = {},
                                  const std::vector<std::vector<double>> &heuristic = {}) {
        detail::require(n > 1, "AntColony::solve_permutation: n must be > 1");
        detail::require(config.ant_count > 0, "AntColony: ant_count must be > 0");
        detail::require(config.max_epochs > 0, "AntColony: max_epochs must be > 0");
        detail::require(config.persistence > 0.0 && config.persistence <= 1.0,
                        "AntColony: persistence must be in (0, 1]");

        if (!heuristic.empty()) {
            detail::require(static_cast<int>(heuristic.size()) == n,
                            "AntColony: heuristic matrix row count must equal n");
            for (int i = 0; i < n; ++i) {
                detail::require(static_cast<int>(heuristic[i].size()) == n,
                                "AntColony: heuristic matrix must be square (n x n)");
            }
        }

        using ActualScore = std::conditional_t<
            std::is_void_v<Score>,
            std::decay_t<decltype(evaluate(std::declval<const std::vector<int> &>()))>,
            Score>;

        struct AntSolution {
            std::vector<int> perm;
            ActualScore score{};
        };

        std::vector<std::vector<double>> eta(n, std::vector<double>(n, 1.0));
        if (!heuristic.empty()) {
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    if (i == j || heuristic[i][j] <= 0.0) {
                        eta[i][j] = 0.0;
                    } else {
                        eta[i][j] = std::pow(heuristic[i][j], config.beta);
                    }
                }
            }
        } else {
            for (int i = 0; i < n; ++i) {
                eta[i][i] = 0.0;
            }
        }

        std::vector<std::vector<double>> tau(n, std::vector<double>(n, 1.0));
        std::mt19937 rng(config.seed);
        std::uniform_int_distribution<int> node_dist(0, n - 1);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        OptimizationResult<std::vector<int>, ActualScore> result;
        if (config.record_history) {
            result.history.reserve(config.max_epochs);
        }

        bool has_best = false;
        std::vector<AntSolution> ants(config.ant_count);
        std::vector<double> weights(n, 0.0);
        const int elite_ranks = std::max(1, config.ant_count / 4);

        for (int epoch = 1; epoch <= config.max_epochs; ++epoch) {
            result.total_steps = epoch;

            for (int k = 0; k < config.ant_count; ++k) {
                auto &perm = ants[k].perm;
                perm.clear();
                perm.reserve(n);

                std::vector<bool> visited(n, false);
                int cur = node_dist(rng);
                visited[cur] = true;
                perm.push_back(cur);

                for (int step = 1; step < n; ++step) {
                    double weight_sum = 0.0;
                    for (int j = 0; j < n; ++j) {
                        if (visited[j]) {
                            weights[j] = 0.0;
                        } else {
                            weights[j] = std::pow(tau[cur][j], config.alpha) * eta[cur][j];
                            weight_sum += weights[j];
                        }
                    }

                    int next_node = -1;
                    if (weight_sum <= 0.0) {
                        for (int j = 0; j < n; ++j) {
                            if (!visited[j]) {
                                next_node = j;
                                break;
                            }
                        }
                    } else {
                        const double r = unit_dist(rng) * weight_sum;
                        double acc = 0.0;
                        for (int j = 0; j < n; ++j) {
                            if (weights[j] <= 0.0) {
                                continue;
                            }
                            acc += weights[j];
                            if (acc >= r) {
                                next_node = j;
                                break;
                            }
                        }
                        if (next_node == -1) {
                            for (int j = n - 1; j >= 0; --j) {
                                if (!visited[j]) {
                                    next_node = j;
                                    break;
                                }
                            }
                        }
                    }

                    cur = next_node;
                    visited[cur] = true;
                    perm.push_back(cur);
                }

                ants[k].score = evaluate(perm);
            }

            std::sort(ants.begin(), ants.end(), [&](const AntSolution &a, const AntSolution &b) {
                return is_better(a.score, b.score);
            });

            if (!has_best || is_better(ants.front().score, result.best_score)) {
                has_best = true;
                result.best_score = ants.front().score;
                result.best_solution = ants.front().perm;
                result.converged_step = epoch;
            }

            // Evaporate pheromone trails
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    tau[i][j] = std::max(1e-6, tau[i][j] * config.persistence);
                }
            }

            auto deposit_perm = [&](const std::vector<int> &perm, double amount) {
                for (int i = 0; i < n; ++i) {
                    const int u = perm[i];
                    const int v = perm[(i + 1) % n];
                    tau[u][v] += amount;
                }
            };

            // Rank-based + elitist global-best pheromone reinforcement
            for (int r = 0; r < elite_ranks; ++r) {
                const double w = config.q * static_cast<double>(elite_ranks - r) /
                                 static_cast<double>(elite_ranks);
                deposit_perm(ants[r].perm, w);
            }
            deposit_perm(result.best_solution, config.q);

            if (config.record_history) {
                result.history.push_back(result.best_score);
            }

            if (config.patience > 0 && (epoch - result.converged_step) >= config.patience) {
                break;
            }
        }

        return result;
    }

    /**
     * @brief Minimization shorthand for solve_permutation (defaults to std::less<>).
     */
    template <typename EvalFn>
        requires concepts::Evaluator<EvalFn, std::vector<int>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  const ACOConfig &config = {},
                                  const std::vector<std::vector<double>> &heuristic = {}) {
        return solve_permutation<void>(
            n, std::forward<EvalFn>(evaluate), std::less<>{}, config, heuristic);
    }
};

} // namespace gene_gym
