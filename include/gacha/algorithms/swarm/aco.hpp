#pragma once

#include "../../core/concepts.hpp"
#include "../../core/observer.hpp"
#include "../../core/result.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/permutation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <utility>
#include <vector>

namespace gacha {

struct ACOConfig : RunOptions {
    int population_size = 40; // Number of ants per epoch
    double alpha = 1.0;       // Pheromone exponent
    double beta = 3.0;        // Heuristic desirability exponent
    double persistence = 0.9; // Pheromone retention factor per epoch (1 - evaporation)
    double q = 1.0;           // Base pheromone deposit factor

    ACOConfig() noexcept {
        max_epochs = 60;
        patience = 0;
    }
};

/**
 * @brief Rank-Based Ant Colony Optimization (ACO) for permutation optimization.
 */
class AntColony {
  public:
    template <typename T>
    static std::vector<std::vector<double>> heuristic_from_costs(
        const std::vector<std::vector<T>> &cost_matrix) {
        const int n = static_cast<int>(cost_matrix.size());
        detail::require(n > 1, "AntColony::heuristic_from_costs: matrix size must be > 1");
        std::vector<std::vector<double>> eta(static_cast<std::size_t>(n),
                                             std::vector<double>(static_cast<std::size_t>(n), 0.0));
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
                                  const ACOConfig &config = {},
                                  const std::vector<std::vector<double>> &heuristic = {},
                                  ObserverFn &&observer = {}) {
        const encoding::PermutationSpace space{n};
        space.validate();
        detail::require(config.population_size > 0, "AntColony: population_size must be > 0");
        detail::require(config.persistence > 0.0 && config.persistence <= 1.0,
                        "AntColony: persistence must be in (0, 1]");
        detail::require(config.q > 0.0, "AntColony: q must be > 0");

        if (!heuristic.empty()) {
            detail::require(static_cast<int>(heuristic.size()) == n,
                            "AntColony: heuristic matrix row count must equal n");
            for (int i = 0; i < n; ++i) {
                detail::require(static_cast<int>(heuristic[i].size()) == n,
                                "AntColony: heuristic matrix must be square (n x n)");
            }
        }

        using Score = concepts::EvaluatedScore<EvalFn, std::vector<int>>;
        struct AntSolution {
            std::vector<int> perm;
            Score score{};
        };

        std::vector<std::vector<double>> eta(static_cast<std::size_t>(n),
                                             std::vector<double>(static_cast<std::size_t>(n), 1.0));
        if (!heuristic.empty()) {
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    eta[i][j] = (i == j || heuristic[i][j] <= 0.0)
                                    ? 0.0
                                    : std::pow(heuristic[i][j], config.beta);
                }
            }
        } else {
            for (int i = 0; i < n; ++i) {
                eta[i][i] = 0.0;
            }
        }

        std::vector<std::vector<double>> tau(static_cast<std::size_t>(n),
                                             std::vector<double>(static_cast<std::size_t>(n), 1.0));
        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);
        std::uniform_int_distribution<int> node_dist(0, n - 1);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        Score best_score{};
        std::vector<int> best_perm;
        bool has_best = false;

        std::vector<AntSolution> ants(static_cast<std::size_t>(config.population_size));
        std::vector<double> weights(static_cast<std::size_t>(n), 0.0);
        std::vector<double> trans_w(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), 0.0);
        std::vector<bool> visited(static_cast<std::size_t>(n), false);
        const int elite_ranks = std::max(1, config.population_size / 4);

        std::vector<std::vector<int>> observer_agents;
        if constexpr (!is_noop_observer_v<ObserverFn>) {
            observer_agents.resize(ants.size());
        }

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
            const Score prev_best = best_score;
            int evaluated_ants = 0;

            for (int i = 0; i < n; ++i) {
                const std::size_t row = static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
                for (int j = 0; j < n; ++j) {
                    trans_w[row + static_cast<std::size_t>(j)] =
                        std::pow(tau[i][j], config.alpha) * eta[i][j];
                }
            }

            for (int k = 0; k < config.population_size; ++k) {
                if (tracker.budget_exhausted()) {
                    break;
                }
                auto &perm = ants[static_cast<std::size_t>(k)].perm;
                perm.clear();
                perm.reserve(static_cast<std::size_t>(n));
                std::ranges::fill(visited, false);

                int cur = node_dist(rng);
                visited[static_cast<std::size_t>(cur)] = true;
                perm.push_back(cur);

                for (int step = 1; step < n; ++step) {
                    double weight_sum = 0.0;
                    const std::size_t cur_row =
                        static_cast<std::size_t>(cur) * static_cast<std::size_t>(n);
                    for (int j = 0; j < n; ++j) {
                        const std::size_t sj = static_cast<std::size_t>(j);
                        if (visited[sj]) {
                            weights[sj] = 0.0;
                        } else {
                            const double w = trans_w[cur_row + sj];
                            weights[sj] = w;
                            weight_sum += w;
                        }
                    }

                    int next_node = -1;
                    if (weight_sum <= 0.0) {
                        for (int j = 0; j < n; ++j) {
                            if (!visited[static_cast<std::size_t>(j)]) {
                                next_node = j;
                                break;
                            }
                        }
                    } else {
                        const double r = unit_dist(rng) * weight_sum;
                        double acc = 0.0;
                        for (int j = 0; j < n; ++j) {
                            const double w = weights[static_cast<std::size_t>(j)];
                            if (w <= 0.0) {
                                continue;
                            }
                            acc += w;
                            if (acc >= r) {
                                next_node = j;
                                break;
                            }
                        }
                        if (next_node == -1) {
                            for (int j = n - 1; j >= 0; --j) {
                                if (!visited[static_cast<std::size_t>(j)]) {
                                    next_node = j;
                                    break;
                                }
                            }
                        }
                    }

                    cur = next_node;
                    visited[static_cast<std::size_t>(cur)] = true;
                    perm.push_back(cur);
                }

                ants[static_cast<std::size_t>(k)].score = tracker.evaluate(evaluate, perm);
                ++evaluated_ants;
            }

            if (evaluated_ants == 0) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }

            std::sort(ants.begin(), ants.begin() + evaluated_ants,
                      [&](const AntSolution &a, const AntSolution &b) {
                          return is_better(a.score, b.score);
                      });

            const bool first_epoch = !has_best;
            if (!has_best || is_better(ants.front().score, best_score)) {
                has_best = true;
                best_score = ants.front().score;
                best_perm = ants.front().perm;
            }

            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    tau[i][j] = std::max(1e-6, tau[i][j] * config.persistence);
                }
            }

            auto deposit_perm = [&](const std::vector<int> &perm, double amount) {
                for (int i = 0; i < n; ++i) {
                    const int u = perm[static_cast<std::size_t>(i)];
                    const int v = perm[static_cast<std::size_t>((i + 1) % n)];
                    tau[u][v] += amount;
                }
            };

            const int ranks = std::min(elite_ranks, evaluated_ants);
            for (int r = 0; r < ranks; ++r) {
                const double w =
                    config.q * static_cast<double>(ranks - r) / static_cast<double>(ranks);
                deposit_perm(ants[static_cast<std::size_t>(r)].perm, w);
            }
            deposit_perm(best_perm, config.q);

            if (config.record_history) {
                history.push_back(best_score);
                history_evals.push_back(tracker.eval_count());
            }
            if constexpr (!is_noop_observer_v<ObserverFn>) {
                observer_agents.resize(static_cast<std::size_t>(evaluated_ants));
                for (int i = 0; i < evaluated_ants; ++i) {
                    observer_agents[static_cast<std::size_t>(i)] =
                        ants[static_cast<std::size_t>(i)].perm;
                }
                observer(EpochSnapshot<std::vector<int>, Score>{
                    epoch, tracker.eval_count(), best_score, best_perm, observer_agents});
            }

            if (first_epoch) {
                tracker.mark_improved(epoch);
                if (detail::is_target_reached(best_score, config.target_score, is_better)) {
                    tracker.set_stop_reason(StopReason::TargetReached);
                    break;
                }
                if (tracker.budget_exhausted()) {
                    tracker.set_stop_reason(StopReason::MaxEvals);
                    break;
                }
                if (tracker.epoch_limit_reached(epoch)) {
                    tracker.set_stop_reason(StopReason::MaxEpochs);
                    break;
                }
            } else if (tracker.update_epoch(epoch, best_score, prev_best, is_better)) {
                break;
            }
        }

        return OptimizationResult<std::vector<int>, Score>{best_score,
                                                             std::move(best_perm),
                                                             tracker.converged_step(),
                                                             total_epochs,
                                                             tracker.eval_count(),
                                                             tracker.elapsed_ms(),
                                                             tracker.stop_reason(),
                                                             std::move(history),
                                                             std::move(history_evals)};
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::Evaluator<EvalFn, std::vector<int>> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  const ACOConfig &config = {},
                                  const std::vector<std::vector<double>> &heuristic = {},
                                  ObserverFn &&observer = {}) {
        return solve_permutation(n,
                                 std::forward<EvalFn>(evaluate),
                                 concepts::LessComparator{},
                                 config,
                                 heuristic,
                                 std::forward<ObserverFn>(observer));
    }
};

} // namespace gacha
