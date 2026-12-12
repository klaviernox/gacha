#pragma once

#include "../utilities/result.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace gene_gym {

struct ACOConfig {
    int ant_count = 40;
    int epochs = 50;
    double alpha = 1.0;
    double beta = 3.0;
    double persistence = 0.9; // Pheromone retention factor per epoch (1 - evaporation)
    double q = 1.0;           // Pheromone deposit constant
    int patience = 0;         // Early stop after `patience` epochs without improvement (<= 0 disables)
    bool record_history = false;
    std::uint32_t seed = std::random_device{}();
};

/**
 * @brief Nearest-neighbor greedy heuristic for symmetric/asymmetric TSP.
 */
inline std::pair<int, std::vector<int>> nearest_neighbor_tsp(const std::vector<std::vector<int>> &dist,
                                                             int start = 0) {
    const int n = static_cast<int>(dist.size());
    assert(n > 1);
    assert(0 <= start && start < n);

    std::vector<bool> visited(n, false);
    std::vector<int> path;
    path.reserve(n);

    int cur = start;
    visited[cur] = true;
    path.push_back(cur);
    int total_len = 0;

    for (int step = 1; step < n; ++step) {
        int next_city = -1;
        int min_d = std::numeric_limits<int>::max();
        for (int j = 0; j < n; ++j) {
            if (!visited[j] && dist[cur][j] < min_d) {
                min_d = dist[cur][j];
                next_city = j;
            }
        }
        assert(next_city != -1);
        total_len += min_d;
        cur = next_city;
        visited[cur] = true;
        path.push_back(cur);
    }

    total_len += dist[cur][start];
    return {total_len, std::move(path)};
}

/**
 * @brief Ant Colony Optimization (Ant System) solver for TSP.
 */
class AntColonyTSP {
  public:
    static OptimizationResult<std::vector<int>, int> solve(
        const std::vector<std::vector<int>> &dist,
        const ACOConfig &config = {},
        double initial_pheromone = -1.0) {
        const int n = static_cast<int>(dist.size());
        assert(n > 1);
        assert(config.ant_count > 0 && config.epochs > 0);

        if (initial_pheromone <= 0.0) {
            const int greedy_len = std::max(1, nearest_neighbor_tsp(dist, 0).first);
            initial_pheromone = static_cast<double>(config.ant_count) / static_cast<double>(greedy_len);
        }

        std::vector<std::vector<double>> tau(n, std::vector<double>(n, initial_pheromone));
        std::vector<std::vector<double>> eta(n, std::vector<double>(n, 0.0));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (i != j && dist[i][j] > 0) {
                    eta[i][j] = std::pow(1.0 / static_cast<double>(dist[i][j]), config.beta);
                } else if (i != j && dist[i][j] == 0) {
                    eta[i][j] = 1.0;
                }
            }
        }

        std::mt19937 rng(config.seed);
        std::uniform_int_distribution<int> city_dist(0, n - 1);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        OptimizationResult<std::vector<int>, int> result;
        result.best_score = std::numeric_limits<int>::max();
        if (config.record_history) {
            result.history.reserve(config.epochs);
        }

        std::vector<std::vector<int>> ant_paths(config.ant_count);
        std::vector<int> ant_lengths(config.ant_count, 0);
        std::vector<double> weights(n, 0.0);

        for (int epoch = 1; epoch <= config.epochs; ++epoch) {
            result.total_steps = epoch;
            for (int k = 0; k < config.ant_count; ++k) {
                auto &path = ant_paths[k];
                path.clear();
                path.reserve(n);

                std::vector<bool> visited(n, false);
                int cur = city_dist(rng);
                visited[cur] = true;
                path.push_back(cur);
                int tour_len = 0;

                for (int step = 1; step < n; ++step) {
                    double weight_sum = 0.0;
                    for (int j = 0; j < n; ++j) {
                        if (visited[j] || dist[cur][j] < 0) {
                            weights[j] = 0.0;
                            continue;
                        }
                        weights[j] = std::pow(tau[cur][j], config.alpha) * eta[cur][j];
                        weight_sum += weights[j];
                    }

                    int next_city = -1;
                    if (weight_sum <= 0.0) {
                        for (int j = 0; j < n; ++j) {
                            if (!visited[j]) {
                                next_city = j;
                                break;
                            }
                        }
                    } else {
                        double r = unit_dist(rng) * weight_sum;
                        double acc = 0.0;
                        for (int j = 0; j < n; ++j) {
                            if (weights[j] <= 0.0) {
                                continue;
                            }
                            acc += weights[j];
                            if (acc >= r) {
                                next_city = j;
                                break;
                            }
                        }
                        if (next_city == -1) {
                            for (int j = n - 1; j >= 0; --j) {
                                if (!visited[j]) {
                                    next_city = j;
                                    break;
                                }
                            }
                        }
                    }

                    assert(next_city != -1);
                    tour_len += dist[cur][next_city];
                    cur = next_city;
                    visited[cur] = true;
                    path.push_back(cur);
                }

                tour_len += dist[path.back()][path.front()];
                ant_lengths[k] = tour_len;

                if (tour_len < result.best_score) {
                    result.best_score = tour_len;
                    result.best_solution = path;
                    result.converged_step = epoch;
                }
            }

            // Global pheromone evaporation and deposition
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    tau[i][j] *= config.persistence;
                }
            }

            for (int k = 0; k < config.ant_count; ++k) {
                const double deposit = config.q / static_cast<double>(std::max(1, ant_lengths[k]));
                const auto &path = ant_paths[k];
                for (int i = 0; i < n; ++i) {
                    const int u = path[i];
                    const int v = path[(i + 1) % n];
                    tau[u][v] += deposit;
                    tau[v][u] += deposit;
                }
            }

            if (config.record_history) {
                result.history.push_back(result.best_score);
            }

            if (config.patience > 0 && (epoch - result.converged_step) >= config.patience) {
                break;
            }
        }

        return result;
    }
};

} // namespace gene_gym
