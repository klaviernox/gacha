#pragma once

#include "../../core/concepts.hpp"
#include "../../core/observer.hpp"
#include "../../core/result.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/discrete.hpp"
#include "../swarm/pso.hpp"
#include "../trajectory/sa.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <utility>
#include <vector>

namespace gacha {

struct HybridPSOSAConfig {
    PSOConfig pso{};
    SAConfig sa = [] {
        SAConfig cfg;
        cfg.max_epochs = 200;
        return cfg;
    }();
    int sa_trigger_patience = 4; // Trigger SA refinement every N stagnant PSO epochs (<= 0 disables)
};

/**
 * @brief Hybrid PSO + Simulated Annealing solver for discrete integer vectors.
 *
 * Evolves with discrete PSO and triggers temperature-scaled SA local refinement from the
 * global best solution whenever PSO stagnates, sharing a single NFE budget and RNG stream.
 */
class HybridPSOSA {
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
                               const HybridPSOSAConfig &config = {},
                               ObserverFn &&observer = {}) {
        const encoding::DiscreteSpace space{dimension, min_val, max_val};
        space.validate();
        detail::require(config.pso.population_size > 0,
                        "HybridPSOSA: pso.population_size must be > 0");

        using Score = concepts::EvaluatedScore<EvalFn, std::vector<int>>;
        detail::StopTracker tracker(config.pso);
        std::mt19937 rng(config.pso.seed);

        const double max_vel = std::max(1.0, 0.5 * static_cast<double>(max_val - min_val));
        std::uniform_real_distribution<double> vel_dist(-max_vel, max_vel);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        std::vector<detail::PSOParticle<int, Score>> particles(
            static_cast<std::size_t>(config.pso.population_size));
        Score g_best{};
        std::vector<int> g_best_pos(static_cast<std::size_t>(dimension));
        bool has_best = false;

        for (auto &p : particles) {
            p.pos = encoding::random_discrete(dimension, min_val, max_val, rng);
            p.vel.resize(static_cast<std::size_t>(dimension));
            for (double &v : p.vel) {
                v = vel_dist(rng);
            }
            p.p_best_pos = p.pos;
            p.p_best = tracker.evaluate(evaluate, p.pos);
            if (!has_best || is_better(p.p_best, g_best)) {
                has_best = true;
                g_best = p.p_best;
                g_best_pos = p.pos;
            }
            if (tracker.budget_exhausted()) {
                break;
            }
        }

        const double log_max_temp = std::log2(std::max(1e-9, config.sa.initial_temp) + 1.0);
        std::uniform_int_distribution<int> val_dist(min_val, max_val);

        std::vector<std::vector<int>> observer_agents;
        if constexpr (!is_noop_observer_v<ObserverFn>) {
            observer_agents.resize(particles.size());
        }

        int total_epochs = 0;
        std::vector<Score> history;
        std::vector<std::size_t> history_evals;
        if (config.pso.record_history && config.pso.max_epochs > 0) {
            history.reserve(static_cast<std::size_t>(config.pso.max_epochs));
            history_evals.reserve(static_cast<std::size_t>(config.pso.max_epochs));
        }

        for (int epoch = 1; !tracker.epoch_limit_reached(epoch - 1); ++epoch) {
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            total_epochs = epoch;
            const Score prev_best = g_best;

            for (auto &p : particles) {
                if (tracker.budget_exhausted()) {
                    break;
                }
                for (int d = 0; d < dimension; ++d) {
                    const std::size_t idx = static_cast<std::size_t>(d);
                    const double r1 = unit_dist(rng);
                    const double r2 = unit_dist(rng);
                    p.vel[idx] = config.pso.w * p.vel[idx] +
                                 config.pso.c1 * r1 * (static_cast<double>(p.p_best_pos[idx]) - static_cast<double>(p.pos[idx])) +
                                 config.pso.c2 * r2 * (static_cast<double>(g_best_pos[idx]) - static_cast<double>(p.pos[idx]));
                    p.vel[idx] = std::clamp(p.vel[idx], -max_vel, max_vel);
                    const double raw = std::clamp(
                        static_cast<double>(p.pos[idx]) + p.vel[idx],
                        static_cast<double>(min_val),
                        static_cast<double>(max_val));
                    p.pos[idx] = static_cast<int>(std::llround(raw));
                }
                const Score score = tracker.evaluate(evaluate, p.pos);
                if (is_better(score, p.p_best)) {
                    p.p_best = score;
                    p.p_best_pos = p.pos;
                }
                if (is_better(score, g_best)) {
                    g_best = score;
                    g_best_pos = p.pos;
                }
            }

            if (config.sa_trigger_patience > 0 && tracker.stagnation() > 0 &&
                (tracker.stagnation() % config.sa_trigger_patience == 0) &&
                !tracker.budget_exhausted()) {
                auto perturb_fn = [&](const std::vector<int> &state, double temp, std::mt19937 &sa_rng) {
                    std::vector<int> next = state;
                    const double flip_prob = std::log2(std::max(0.0, temp) + 1.0) / log_max_temp;
                    for (int i = 0; i < dimension; ++i) {
                        const std::size_t idx = static_cast<std::size_t>(i);
                        if (unit_dist(sa_rng) < flip_prob) {
                            if (static_cast<long long>(max_val) - static_cast<long long>(min_val) == 1) {
                                next[idx] = (next[idx] == min_val) ? max_val : min_val;
                            } else if (min_val < max_val) {
                                next[idx] = val_dist(sa_rng);
                            }
                        }
                    }
                    return next;
                };

                auto sa_res = SimulatedAnnealing::refine(g_best_pos,
                                                         g_best,
                                                         evaluate,
                                                         is_better,
                                                         perturb_fn,
                                                         rng,
                                                         tracker,
                                                         config.sa,
                                                         cooling::exponential(0.998));
                if (is_better(sa_res.best_score, g_best)) {
                    g_best = sa_res.best_score;
                    g_best_pos = std::move(sa_res.best_solution);
                }
            }

            if (config.pso.record_history) {
                history.push_back(g_best);
                history_evals.push_back(tracker.eval_count());
            }
            if constexpr (!is_noop_observer_v<ObserverFn>) {
                for (std::size_t i = 0; i < particles.size(); ++i) {
                    observer_agents[i] = particles[i].pos;
                }
                observer(EpochSnapshot<std::vector<int>, Score>{
                    epoch, tracker.eval_count(), g_best, g_best_pos, observer_agents});
            }

            if (tracker.update_epoch(epoch, g_best, prev_best, is_better)) {
                break;
            }
        }

        return OptimizationResult<std::vector<int>, Score>{g_best,
                                                           std::move(g_best_pos),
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
                               const HybridPSOSAConfig &config = {},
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
