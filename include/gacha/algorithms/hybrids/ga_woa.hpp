#pragma once

#include "../../core/concepts.hpp"
#include "../../core/observer.hpp"
#include "../../core/result.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/discrete.hpp"
#include "../swarm/woa.hpp"

#include <algorithm>
#include <cstddef>
#include <random>
#include <utility>
#include <vector>

namespace gacha {

struct HybridGAWOAConfig : RunOptions {
    int population_size = 60;
    int switch_patience = 20; // Switch between GA and WOA after this many stagnant epochs
    double crossover_rate = 0.9;
    double mutation_rate = 0.2;
    double spiral_b = 1.0;

    HybridGAWOAConfig() noexcept {
        max_epochs = 500;
        patience = 40; // Total stop patience across phase switches
    }
};

/**
 * @brief Hybrid Genetic + Whale Optimization Algorithm (HGWA) for discrete integer vectors.
 *
 * Evolves with elitist GA and switches to rounded WOA moves upon stagnation to
 * escape local optima, switching back to GA when better solutions are found.
 */
class HybridGAWOA {
  public:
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
                               const HybridGAWOAConfig &config = {},
                               ObserverFn &&observer = {}) {
        const encoding::DiscreteSpace space{dimension, min_val, max_val};
        space.validate();
        detail::require(config.population_size > 1,
                        "HybridGAWOA: population_size must be > 1");

        using Score = concepts::EvaluatedScore<EvalFn, std::vector<int>>;
        using Agent = detail::WhaleAgent<int, Score>;

        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        std::vector<Agent> population;
        population.reserve(static_cast<std::size_t>(config.population_size));
        for (int i = 0; i < config.population_size; ++i) {
            if (i > 0 && tracker.budget_exhausted()) {
                break;
            }
            auto g = encoding::random_discrete(dimension, min_val, max_val, rng);
            const Score s = tracker.evaluate(evaluate, g);
            population.push_back(Agent{std::move(g), s});
        }

        auto cmp = [&](const Agent &a, const Agent &b) { return is_better(a.score, b.score); };
        std::sort(population.begin(), population.end(), cmp);

        Agent best = population.front();
        int phase_stagnation = 0;
        int total_epochs = 0;
        bool use_ga = true;

        std::vector<Score> history;
        std::vector<std::size_t> history_evals;
        if (config.record_history && config.max_epochs > 0) {
            history.reserve(static_cast<std::size_t>(config.max_epochs));
            history_evals.reserve(static_cast<std::size_t>(config.max_epochs));
        }

        std::vector<Agent> combined;
        combined.reserve(population.size() * 2);

        std::vector<std::vector<int>> observer_agents;
        if constexpr (!is_noop_observer_v<ObserverFn>) {
            observer_agents.resize(population.size());
        }

        auto repair_fn = [min_val, max_val](std::vector<int> &pos) {
            for (int &x : pos) {
                x = std::clamp(x, min_val, max_val);
            }
        };

        const int epoch_scale = (config.max_epochs > 0)
                                    ? config.max_epochs
                                    : std::max(1, static_cast<int>(config.max_evals /
                                                                   static_cast<std::size_t>(config.population_size)));

        for (int epoch = 1; !tracker.epoch_limit_reached(epoch - 1); ++epoch) {
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            total_epochs = epoch;
            const Score prev_best = best.score;

            if (use_ga) {
                combined.clear();
                const int cur_pop = static_cast<int>(population.size());
                std::uniform_int_distribution<int> pop_dist(0, cur_pop - 1);
                for (int i = 0; i < cur_pop; ++i) {
                    if (tracker.budget_exhausted()) {
                        break;
                    }
                    std::vector<int> child = population[static_cast<std::size_t>(i)].pos;
                    if (unit_dist(rng) < config.crossover_rate) {
                        const int mate = pop_dist(rng);
                        child = encoding::discrete_single_point_crossover(
                            child, population[static_cast<std::size_t>(mate)].pos, rng);
                    }
                    if (unit_dist(rng) < config.mutation_rate) {
                        child = encoding::mutate_discrete(child, min_val, max_val, rng);
                    }
                    Score s = tracker.evaluate(evaluate, child);
                    combined.push_back(Agent{std::move(child), s});
                }
                for (const auto &parent : population) {
                    combined.push_back(parent);
                }
                const int keep = std::min(config.population_size, static_cast<int>(combined.size()));
                std::partial_sort(combined.begin(), combined.begin() + keep, combined.end(), cmp);
                population.assign(combined.begin(), combined.begin() + keep);
                if (is_better(population.front().score, best.score)) {
                    best = population.front();
                }
            } else {
                detail::step_woa_swarm(population,
                                      best,
                                      epoch,
                                      epoch_scale,
                                      config.spiral_b,
                                      repair_fn,
                                      evaluate,
                                      is_better,
                                      tracker,
                                      rng);
            }

            if (is_better(best.score, prev_best)) {
                phase_stagnation = 0;
                if (!use_ga && unit_dist(rng) < 0.6) {
                    use_ga = true;
                }
            } else {
                ++phase_stagnation;
                if (config.switch_patience > 0 && phase_stagnation >= config.switch_patience) {
                    use_ga = !use_ga;
                    phase_stagnation = 0;
                }
            }

            if (config.record_history) {
                history.push_back(best.score);
                history_evals.push_back(tracker.eval_count());
            }
            if constexpr (!is_noop_observer_v<ObserverFn>) {
                observer_agents.resize(population.size());
                for (std::size_t i = 0; i < population.size(); ++i) {
                    observer_agents[i] = population[i].pos;
                }
                observer(EpochSnapshot<std::vector<int>, Score>{
                    epoch, tracker.eval_count(), best.score, best.pos, observer_agents});
            }

            if (tracker.update_epoch(epoch, best.score, prev_best, is_better)) {
                break;
            }
        }

        return OptimizationResult<std::vector<int>, Score>{best.score,
                                                           std::move(best.pos),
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
    static auto solve_discrete(int dimension,
                               int min_val,
                               int max_val,
                               EvalFn &&evaluate,
                               const HybridGAWOAConfig &config = {},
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
