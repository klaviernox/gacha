#pragma once

#include "../../core/batch_eval.hpp"
#include "../../core/bounds.hpp"
#include "../../core/concepts.hpp"
#include "../../core/observer.hpp"
#include "../../core/result.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/continuous.hpp"
#include "../../encoding/discrete.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

namespace gacha {

struct PSOConfig : RunOptions {
    int population_size = 40;
    double w = 0.729;
    double c1 = 1.49445;
    double c2 = 1.49445;
    ContinuousBounds bounds{};

    PSOConfig() noexcept {
        max_epochs = 400;
        patience = 30;
        improve_eps = 1e-6;
    }
};

namespace detail {

template <typename Coord, typename Score>
struct PSOParticle {
    std::vector<Coord> pos;
    std::vector<double> vel;
    std::vector<Coord> p_best_pos;
    Score p_best{};
};

template <typename Coord,
          typename Score,
          typename InitFn,
          typename UpdateBoundsFn,
          typename EvalFn,
          typename BetterFn,
          typename ObserverFn>
OptimizationResult<std::vector<Coord>, Score> run_pso_core(int dimension,
                                                           double vel_limit,
                                                           InitFn &&init_pos,
                                                           UpdateBoundsFn &&repair_particle,
                                                           EvalFn &&evaluate,
                                                           BetterFn &&is_better,
                                                           const PSOConfig &config,
                                                           ObserverFn &&observer) {
    detail::require(config.population_size > 0,
                    "ParticleSwarm: population_size must be > 0");
    detail::StopTracker tracker(config);
    std::mt19937 rng(config.seed);
    std::uniform_real_distribution<double> vel_dist(-vel_limit, vel_limit);
    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

    std::vector<PSOParticle<Coord, Score>> particles(
        static_cast<std::size_t>(config.population_size));
    Score g_best{};
    std::vector<Coord> g_best_pos(static_cast<std::size_t>(dimension));
    bool has_best = false;

    std::vector<std::vector<Coord>> batch_pos;
    batch_pos.reserve(particles.size());
    for (auto &p : particles) {
        p.pos = init_pos(rng);
        p.vel.resize(static_cast<std::size_t>(dimension));
        for (double &v : p.vel) {
            v = vel_dist(rng);
        }
        repair_particle(p.pos, p.vel);
        p.p_best_pos = p.pos;
        batch_pos.push_back(p.pos);
    }
    const std::size_t init_cap = tracker.remaining_budget(batch_pos.size());
    std::vector<Score> batch_scores;
    evaluate_batch(evaluate, std::span<const std::vector<Coord>>(batch_pos.data(), init_cap), batch_scores, tracker);
    for (std::size_t i = 0; i < init_cap; ++i) {
        particles[i].p_best = batch_scores[i];
        if (!has_best || is_better(particles[i].p_best, g_best)) {
            has_best = true;
            g_best = particles[i].p_best;
            g_best_pos = particles[i].pos;
        }
    }

    std::vector<std::vector<Coord>> observer_agents;
    if constexpr (!is_noop_observer_v<ObserverFn>) {
        observer_agents.resize(particles.size());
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
        const Score prev_best = g_best;

        const std::size_t max_batch = tracker.remaining_budget(particles.size());
        if constexpr (concepts::BatchEvaluator<EvalFn, std::vector<Coord>>) {
            batch_pos.resize(max_batch);
        }

        for (std::size_t i = 0; i < max_batch; ++i) {
            auto &p = particles[i];
            for (int d = 0; d < dimension; ++d) {
                const std::size_t idx = static_cast<std::size_t>(d);
                const double r1 = unit_dist(rng);
                const double r2 = unit_dist(rng);
                p.vel[idx] = config.w * p.vel[idx] +
                             config.c1 * r1 * (static_cast<double>(p.p_best_pos[idx]) - static_cast<double>(p.pos[idx])) +
                             config.c2 * r2 * (static_cast<double>(g_best_pos[idx]) - static_cast<double>(p.pos[idx]));
                if constexpr (std::is_integral_v<Coord>) {
                    p.vel[idx] = std::clamp(p.vel[idx], -vel_limit, vel_limit);
                    const double raw = std::clamp(
                        static_cast<double>(p.pos[idx]) + p.vel[idx],
                        static_cast<double>(std::numeric_limits<Coord>::lowest()),
                        static_cast<double>(std::numeric_limits<Coord>::max()));
                    p.pos[idx] = static_cast<Coord>(std::llround(raw));
                } else {
                    p.pos[idx] += p.vel[idx];
                }
            }
            repair_particle(p.pos, p.vel);
            if constexpr (concepts::BatchEvaluator<EvalFn, std::vector<Coord>>) {
                batch_pos[i] = p.pos;
            } else {
                const Score sc = tracker.evaluate(evaluate, p.pos);
                if (is_better(sc, p.p_best)) {
                    p.p_best = sc;
                    p.p_best_pos = p.pos;
                }
                if (is_better(sc, g_best)) {
                    g_best = sc;
                    g_best_pos = p.pos;
                }
            }
        }
        if constexpr (concepts::BatchEvaluator<EvalFn, std::vector<Coord>>) {
            evaluate_batch(evaluate, std::span<const std::vector<Coord>>(batch_pos), batch_scores, tracker);
            for (std::size_t i = 0; i < max_batch; ++i) {
                if (is_better(batch_scores[i], particles[i].p_best)) {
                    particles[i].p_best = batch_scores[i];
                    particles[i].p_best_pos = particles[i].pos;
                }
                if (is_better(batch_scores[i], g_best)) {
                    g_best = batch_scores[i];
                    g_best_pos = particles[i].pos;
                }
            }
        }

        if (config.record_history) {
            history.push_back(g_best);
            history_evals.push_back(tracker.eval_count());
        }
        if constexpr (!is_noop_observer_v<ObserverFn>) {
            for (std::size_t i = 0; i < particles.size(); ++i) {
                observer_agents[i] = particles[i].pos;
            }
            observer(EpochSnapshot<std::vector<Coord>, Score>{
                epoch, tracker.eval_count(), g_best, g_best_pos, observer_agents});
        }

        if (tracker.update_epoch(epoch, g_best, prev_best, is_better)) {
            break;
        }
    }

    return OptimizationResult<std::vector<Coord>, Score>{g_best,
                                                         std::move(g_best_pos),
                                                         tracker.converged_step(),
                                                         total_epochs,
                                                         tracker.eval_count(),
                                                         tracker.elapsed_ms(),
                                                         tracker.stop_reason(),
                                                         std::move(history),
                                                         std::move(history_evals)};
}

} // namespace detail

/**
 * @brief Unified Particle Swarm Optimization (PSO) for continuous and discrete problems.
 */
class ParticleSwarm {
  public:
    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires (concepts::ContinuousObjective<EvalFn> ||
                  concepts::BatchEvaluator<EvalFn, std::vector<double>>) &&
                 concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<double>, double>>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        double init_low,
        double init_high,
        EvalFn &&fitness,
        const PSOConfig &config = {},
        ObserverFn &&observer = {}) {
        const encoding::ContinuousSpace space{dimension, init_low, init_high, config.bounds};
        space.validate();

        double max_span = 0.0;
        for (int d = 0; d < dimension; ++d) {
            const std::size_t idx = static_cast<std::size_t>(d);
            max_span = std::max(max_span, space.high_at(idx) - space.low_at(idx));
        }
        const double vel_span = std::max(1e-9, max_span * 0.1);

        auto init_fn = [&space](std::mt19937 &rng) {
            return encoding::random_continuous(space, rng);
        };
        auto repair_fn = [&bounds = space.bounds](std::vector<double> &pos,
                                                  std::vector<double> &vel) {
            apply_bounds(pos, bounds, vel);
        };

        return detail::run_pso_core<double, double>(dimension,
                                                    vel_span,
                                                    init_fn,
                                                    repair_fn,
                                                    std::forward<EvalFn>(fitness),
                                                    concepts::LessComparator{},
                                                    config,
                                                    std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires (concepts::ContinuousObjective<EvalFn> ||
                  concepts::BatchEvaluator<EvalFn, std::vector<double>>) &&
                 concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<double>, double>>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        const ContinuousBounds &bounds,
        EvalFn &&fitness,
        const PSOConfig &config = {},
        ObserverFn &&observer = {}) {
        PSOConfig eff = config;
        eff.bounds = bounds;
        return solve_continuous(dimension,
                                bounds.low,
                                bounds.high,
                                std::forward<EvalFn>(fitness),
                                eff,
                                std::forward<ObserverFn>(observer));
    }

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
                               const PSOConfig &config = {},
                               ObserverFn &&observer = {}) {
        const encoding::DiscreteSpace space{dimension, min_val, max_val};
        space.validate();

        using Score = concepts::EvaluatedScore<EvalFn, std::vector<int>>;
        const double max_vel = std::max(1.0, 0.5 * static_cast<double>(max_val - min_val));

        auto init_fn = [dimension, min_val, max_val](std::mt19937 &rng) {
            return encoding::random_discrete(dimension, min_val, max_val, rng);
        };
        auto repair_fn = [min_val, max_val](std::vector<int> &pos, std::vector<double> &) {
            for (int &x : pos) {
                x = std::clamp(x, min_val, max_val);
            }
        };

        return detail::run_pso_core<int, Score>(dimension,
                                                max_vel,
                                                init_fn,
                                                repair_fn,
                                                std::forward<EvalFn>(evaluate),
                                                std::forward<BetterFn>(is_better),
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
                               const PSOConfig &config = {},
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
