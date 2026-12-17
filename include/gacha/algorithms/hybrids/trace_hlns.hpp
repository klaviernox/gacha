#pragma once

#include "../../core/concepts.hpp"
#include "../../core/observer.hpp"
#include "../../core/result.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/permutation.hpp"

#include <algorithm>
#include <cstddef>
#include <random>
#include <utility>
#include <vector>

namespace gacha {

struct HLNSConfig : RunOptions {
    int population_size = 50;
    int elite_size = 5;
    double crossover_rate = 0.75;
    double mutation_rate = 0.15;
    double trace_decay = 0.5;

    HLNSConfig() noexcept {
        max_epochs = 200;
        patience = 20;
    }
};

/**
 * @brief Trace-Guided Permutation GA + Heuristic Large Neighborhood Search (HLNS).
 *
 * Combines permutation GA (Order Crossover + 2-opt/swap mutation) with an
 * elite edge-transition trace matrix and Destroy-and-Repair local search.
 */
class TraceGuidedHLNS {
  public:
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
                                  const HLNSConfig &config = {},
                                  ObserverFn &&observer = {}) {
        const encoding::PermutationSpace space{n};
        space.validate();
        detail::require(config.population_size > 1 && config.elite_size >= 1,
                        "TraceGuidedHLNS: population_size must be > 1 and elite_size >= 1");
        detail::require(config.trace_decay >= 0.0 && config.trace_decay <= 1.0,
                        "TraceGuidedHLNS: trace_decay must be in [0, 1]");

        using Score = concepts::EvaluatedScore<EvalFn, std::vector<int>>;
        struct Individual {
            std::vector<int> perm;
            Score score;
        };

        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        std::vector<Individual> population;
        population.reserve(static_cast<std::size_t>(config.population_size));
        for (int i = 0; i < config.population_size; ++i) {
            if (i > 0 && tracker.budget_exhausted()) {
                break;
            }
            auto perm = encoding::random_permutation(n, rng);
            const Score s = tracker.evaluate(evaluate, perm);
            population.push_back(Individual{std::move(perm), s});
        }

        auto cmp = [&](const Individual &a, const Individual &b) {
            return is_better(a.score, b.score);
        };
        std::sort(population.begin(), population.end(), cmp);

        const int elite_cap = std::min(config.elite_size, static_cast<int>(population.size()));
        std::vector<Individual> elites(population.begin(), population.begin() + elite_cap);
        Individual best = elites.front();

        std::vector<std::vector<double>> trace(static_cast<std::size_t>(n),
                                               std::vector<double>(static_cast<std::size_t>(n), 1.0));
        auto update_trace = [&]() {
            for (auto &row : trace) {
                for (double &val : row) {
                    val *= config.trace_decay;
                }
            }
            for (const auto &elite : elites) {
                for (int i = 0; i < n; ++i) {
                    const int u = elite.perm[static_cast<std::size_t>(i)];
                    const int v = elite.perm[static_cast<std::size_t>((i + 1) % n)];
                    trace[u][v] += 1.0;
                }
            }
        };
        update_trace();

        std::vector<int> candidate_buf;
        std::vector<int> pool_buf;

        auto hlns_destroy_repair = [&](Individual &ind) {
            if (n <= 3 || tracker.budget_exhausted()) {
                return;
            }
            std::uniform_int_distribution<int> pos_dist(0, n - 2);
            int pos1 = pos_dist(rng);
            int pos2 = pos_dist(rng);
            if (pos1 > pos2) {
                std::swap(pos1, pos2);
            }
            if (pos2 - pos1 <= 1) {
                return;
            }

            candidate_buf = ind.perm;
            pool_buf.assign(candidate_buf.begin() + pos1 + 1, candidate_buf.begin() + pos2 + 1);
            int prev = candidate_buf[static_cast<std::size_t>(pos1)];

            for (int write_idx = pos1 + 1; write_idx <= pos2; ++write_idx) {
                if (pool_buf.size() == 1) {
                    candidate_buf[static_cast<std::size_t>(write_idx)] = pool_buf.front();
                    break;
                }

                double weight_sum = 0.0;
                for (int v : pool_buf) {
                    weight_sum += trace[prev][v];
                }

                std::size_t chosen_idx = pool_buf.size() - 1;
                if (weight_sum <= 1e-12) {
                    std::uniform_int_distribution<std::size_t> uni(0, pool_buf.size() - 1);
                    chosen_idx = uni(rng);
                } else {
                    const double r = unit_dist(rng) * weight_sum;
                    double acc = 0.0;
                    for (std::size_t k = 0; k < pool_buf.size(); ++k) {
                        acc += trace[prev][pool_buf[k]];
                        if (acc >= r) {
                            chosen_idx = k;
                            break;
                        }
                    }
                }

                const int chosen_node = pool_buf[chosen_idx];
                candidate_buf[static_cast<std::size_t>(write_idx)] = chosen_node;
                prev = chosen_node;
                pool_buf[chosen_idx] = pool_buf.back();
                pool_buf.pop_back();
            }

            const Score cand_score = tracker.evaluate(evaluate, candidate_buf);
            if (is_better(cand_score, ind.score)) {
                ind.perm = candidate_buf;
                ind.score = cand_score;
            }
        };

        int total_epochs = 0;
        std::vector<Score> history;
        std::vector<std::size_t> history_evals;
        if (config.record_history && config.max_epochs > 0) {
            history.reserve(static_cast<std::size_t>(config.max_epochs));
            history_evals.reserve(static_cast<std::size_t>(config.max_epochs));
        }
        std::vector<Individual> offspring;
        offspring.reserve(static_cast<std::size_t>(config.population_size) * 2);

        std::vector<std::vector<int>> observer_agents;
        if constexpr (!is_noop_observer_v<ObserverFn>) {
            observer_agents.resize(population.size());
        }

        for (int epoch = 1; !tracker.epoch_limit_reached(epoch - 1); ++epoch) {
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            total_epochs = epoch;
            const Score prev_best = best.score;
            offspring.clear();

            const int cur_pop = static_cast<int>(population.size());
            std::uniform_int_distribution<int> pop_dist(0, cur_pop - 1);
            for (int i = 0; i < cur_pop; ++i) {
                if (tracker.budget_exhausted()) {
                    break;
                }
                std::vector<int> child = population[static_cast<std::size_t>(i)].perm;
                if (unit_dist(rng) < config.crossover_rate) {
                    int mate = pop_dist(rng);
                    if (mate == i && cur_pop > 1) {
                        mate = (i + 1) % cur_pop;
                    }
                    child = encoding::order_crossover(
                        child, population[static_cast<std::size_t>(mate)].perm, rng);
                }
                if (unit_dist(rng) < config.mutation_rate) {
                    child = encoding::mutate_permutation(child, rng);
                }
                Score s = tracker.evaluate(evaluate, child);
                offspring.push_back(Individual{std::move(child), s});
            }

            for (auto &ind : offspring) {
                if (tracker.budget_exhausted()) {
                    break;
                }
                hlns_destroy_repair(ind);
            }

            for (const auto &parent : population) {
                offspring.push_back(parent);
            }
            std::sort(offspring.begin(), offspring.end(), cmp);

            population.clear();
            population.push_back(offspring.front());
            std::uniform_int_distribution<int> tour_dist(0, static_cast<int>(offspring.size()) - 1);
            while (static_cast<int>(population.size()) < config.population_size) {
                const int a = tour_dist(rng);
                const int b = tour_dist(rng);
                const int c = tour_dist(rng);
                population.push_back(offspring[static_cast<std::size_t>(std::min({a, b, c}))]);
            }

            const int cur_elite_cap = std::min(elite_cap, static_cast<int>(offspring.size()));
            elites.assign(offspring.begin(), offspring.begin() + cur_elite_cap);
            update_trace();

            if (is_better(elites.front().score, best.score)) {
                best = elites.front();
            }

            if (config.record_history) {
                history.push_back(best.score);
                history_evals.push_back(tracker.eval_count());
            }
            if constexpr (!is_noop_observer_v<ObserverFn>) {
                observer_agents.resize(population.size());
                for (std::size_t i = 0; i < population.size(); ++i) {
                    observer_agents[i] = population[i].perm;
                }
                observer(EpochSnapshot<std::vector<int>, Score>{
                    epoch, tracker.eval_count(), best.score, best.perm, observer_agents});
            }

            if (tracker.update_epoch(epoch, best.score, prev_best, is_better)) {
                break;
            }
        }

        return OptimizationResult<std::vector<int>, Score>{best.score,
                                                           std::move(best.perm),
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
                                  const HLNSConfig &config = {},
                                  ObserverFn &&observer = {}) {
        return solve_permutation(n,
                                 std::forward<EvalFn>(evaluate),
                                 concepts::LessComparator{},
                                 config,
                                 std::forward<ObserverFn>(observer));
    }
};

} // namespace gacha
