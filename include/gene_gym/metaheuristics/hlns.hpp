#pragma once

#include "../utilities/concepts.hpp"
#include "../utilities/operators.hpp"
#include "../utilities/result.hpp"
#include "../utilities/validation.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

namespace gene_gym {

struct LNSConfig {
    int max_iterations = 500;
    int patience = 50;
    bool record_history = false;
    std::uint32_t seed = 42;
};

/**
 * @brief Generic Large Neighborhood Search (Destroy-and-Repair) solver.
 */
class LargeNeighborhoodSearch {
  public:
    template <typename State, typename Score, typename EvalFn, typename BetterFn, typename DestroyRepairFn>
        requires concepts::ScoreComparator<BetterFn, EvalFn, State> &&
                 std::invocable<DestroyRepairFn &, const State &, int, std::mt19937 &>
    static OptimizationResult<State, Score> solve(const State &initial_state,
                                         EvalFn &&evaluate,
                                         BetterFn &&is_better,
                                         DestroyRepairFn &&destroy_and_repair,
                                         const LNSConfig &config = {}) {
        detail::require(config.max_iterations > 0,
                        "LargeNeighborhoodSearch::solve: max_iterations must be > 0");
        std::mt19937 rng(config.seed);

        State current = initial_state;
        Score current_score = evaluate(current);
        State best = current;
        Score best_score = current_score;

        int converged_iter = 0;
        int total_iters = 0;
        std::vector<Score> history;
        if (config.record_history) {
            history.reserve(config.max_iterations);
        }

        for (int iter = 1; iter <= config.max_iterations; ++iter) {
            total_iters = iter;
            State candidate = destroy_and_repair(current, iter, rng);
            Score candidate_score = evaluate(candidate);

            if (is_better(candidate_score, current_score)) {
                current = std::move(candidate);
                current_score = candidate_score;
                if (is_better(current_score, best_score)) {
                    best = current;
                    best_score = current_score;
                    converged_iter = iter;
                }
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
};

struct HLNSConfig {
    int population_size = 50;
    int elite_size = 5;
    int max_epochs = 200;
    int patience = 20;
    double crossover_rate = 0.75;
    double mutation_rate = 0.15;
    double trace_decay = 0.5;
    bool record_history = false;
    std::uint32_t seed = 42;
};

/**
 * @brief Trace-Guided Permutation GA + Heuristic Large Neighborhood Search (HLNS).
 *
 * Combines permutation GA (Order Crossover + 2-opt/swap mutation) with an
 * elite edge-transition trace matrix and Destroy-and-Repair local search.
 */
class TraceGuidedHLNS {
  public:
    template <typename Score = void,
              typename EvalFn,
              typename BetterFn>
        requires concepts::ScoreComparator<BetterFn, EvalFn, std::vector<int>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  BetterFn &&is_better,
                                  const HLNSConfig &config = {}) {
        detail::require(n > 1, "TraceGuidedHLNS::solve_permutation: n must be > 1");
        detail::require(config.population_size > 1 && config.elite_size >= 1 &&
                            config.max_epochs > 0,
                        "TraceGuidedHLNS: invalid population_size, elite_size, or max_epochs");

        using ActualScore = std::conditional_t<
            std::is_void_v<Score>,
            std::decay_t<decltype(evaluate(std::declval<const std::vector<int> &>()))>,
            Score>;

        struct Individual {
            std::vector<int> perm;
            ActualScore score;
        };

        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
        std::uniform_int_distribution<int> pop_dist(0, config.population_size - 1);

        std::vector<Individual> population;
        population.reserve(config.population_size);
        for (int i = 0; i < config.population_size; ++i) {
            std::vector<int> perm(n);
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), rng);
            ActualScore s = evaluate(perm);
            population.push_back(Individual{std::move(perm), s});
        }

        auto cmp = [&](const Individual &a, const Individual &b) {
            return is_better(a.score, b.score);
        };
        std::sort(population.begin(), population.end(), cmp);

        const int elite_cap = std::min(config.elite_size, config.population_size);
        std::vector<Individual> elites(population.begin(), population.begin() + elite_cap);
        Individual best = elites.front();

        // Edge-transition trace matrix reinforced by elite solutions
        std::vector<std::vector<double>> trace(n, std::vector<double>(n, 1.0));
        auto update_trace = [&]() {
            for (auto &row : trace) {
                for (double &val : row) {
                    val *= config.trace_decay;
                }
            }
            for (const auto &elite : elites) {
                for (int i = 0; i < n; ++i) {
                    const int u = elite.perm[i];
                    const int v = elite.perm[(i + 1) % n];
                    trace[u][v] += 1.0;
                }
            }
        };
        update_trace();

        auto hlns_destroy_repair = [&](Individual &ind) {
            if (n <= 3) {
                return;
            }
            std::uniform_int_distribution<int> pos_dist(0, n - 2);
            int pos1 = pos_dist(rng);
            int pos2 = pos_dist(rng);
            if (pos1 > pos2) {
                std::swap(pos1, pos2);
            }
            // Destroy interval (pos1, pos2], keeping perm[pos1] as anchor
            if (pos2 - pos1 <= 1) {
                return;
            }

            std::vector<int> candidate = ind.perm;
            std::vector<int> pool(candidate.begin() + pos1 + 1, candidate.begin() + pos2 + 1);
            int prev = candidate[pos1];

            for (int write_idx = pos1 + 1; write_idx <= pos2; ++write_idx) {
                if (pool.size() == 1) {
                    candidate[write_idx] = pool.front();
                    break;
                }

                double weight_sum = 0.0;
                for (int v : pool) {
                    weight_sum += trace[prev][v];
                }

                std::size_t chosen_idx = pool.size() - 1;
                if (weight_sum <= 1e-12) {
                    std::uniform_int_distribution<std::size_t> uni(0, pool.size() - 1);
                    chosen_idx = uni(rng);
                } else {
                    const double r = unit_dist(rng) * weight_sum;
                    double acc = 0.0;
                    for (std::size_t k = 0; k < pool.size(); ++k) {
                        acc += trace[prev][pool[k]];
                        if (acc >= r) {
                            chosen_idx = k;
                            break;
                        }
                    }
                }

                const int chosen_node = pool[chosen_idx];
                candidate[write_idx] = chosen_node;
                prev = chosen_node;
                pool[chosen_idx] = pool.back();
                pool.pop_back();
            }

            const ActualScore cand_score = evaluate(candidate);
            if (is_better(cand_score, ind.score)) {
                ind.perm = std::move(candidate);
                ind.score = cand_score;
            }
        };

        int converged_epoch = 0;
        int total_epochs = 0;
        std::vector<ActualScore> history;
        if (config.record_history) {
            history.reserve(config.max_epochs);
        }
        std::vector<Individual> offspring;
        offspring.reserve(config.population_size * 2);

        for (int epoch = 1; epoch <= config.max_epochs; ++epoch) {
            total_epochs = epoch;
            offspring.clear();

            // 1. Crossover + mutation
            for (int i = 0; i < config.population_size; ++i) {
                std::vector<int> child = population[i].perm;
                if (unit_dist(rng) < config.crossover_rate) {
                    int mate = pop_dist(rng);
                    if (mate == i) {
                        mate = (i + 1) % config.population_size;
                    }
                    child = detail::order_crossover(child, population[mate].perm, rng);
                }
                if (unit_dist(rng) < config.mutation_rate) {
                    child = detail::mutate_permutation(child, rng);
                }
                ActualScore s = evaluate(child);
                offspring.push_back(Individual{std::move(child), s});
            }

            // 2. HLNS trace-guided destroy & repair on offspring
            for (auto &ind : offspring) {
                hlns_destroy_repair(ind);
            }

            // 3. Elitist + 3-tournament selection
            for (const auto &parent : population) {
                offspring.push_back(parent);
            }
            std::sort(offspring.begin(), offspring.end(), cmp);

            population.clear();
            population.push_back(offspring.front());
            std::uniform_int_distribution<int> tour_dist(
                0, static_cast<int>(offspring.size()) - 1);
            while (static_cast<int>(population.size()) < config.population_size) {
                const int a = tour_dist(rng);
                const int b = tour_dist(rng);
                const int c = tour_dist(rng);
                population.push_back(offspring[std::min({a, b, c})]);
            }

            // 4. Update elite archive & edge trace matrix
            elites.assign(offspring.begin(), offspring.begin() + elite_cap);
            update_trace();

            const bool improved = is_better(elites.front().score, best.score);
            if (improved) {
                best = elites.front();
                converged_epoch = epoch;
            }
            if (config.record_history) {
                history.push_back(best.score);
            }
            if (!improved && config.patience > 0 && (epoch - converged_epoch) >= config.patience) {
                break;
            }
        }

        return OptimizationResult<std::vector<int>, ActualScore>{
            best.score, std::move(best.perm), converged_epoch, total_epochs, std::move(history)};
    }

    /**
     * @brief Minimization shorthand for solve_permutation (defaults to std::less<>).
     */
    template <typename EvalFn>
        requires concepts::Evaluator<EvalFn, std::vector<int>>
    static auto solve_permutation(int n, EvalFn &&evaluate, const HLNSConfig &config = {}) {
        return solve_permutation<void>(n, std::forward<EvalFn>(evaluate), std::less<>{}, config);
    }
};

} // namespace gene_gym
