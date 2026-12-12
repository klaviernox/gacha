#pragma once

#include "../utilities/bounds.hpp"
#include "../utilities/concepts.hpp"
#include "../utilities/operators.hpp"
#include "../utilities/result.hpp"
#include "../utilities/validation.hpp"
#include "sa.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

namespace gene_gym {

struct PSOConfig {
    int num_particles = 40;
    int max_epochs = 400;
    int patience = 7; // Stop after `patience` epochs without significant improvement (<= 0 disables)
    double w = 0.729;
    double c1 = 1.49445;
    double c2 = 1.49445;
    double eps = 1e-6;
    ContinuousBounds bounds{};
    bool record_history = false;
    std::uint32_t seed = 42;
};

namespace detail {

template <typename Score>
struct DiscreteParticle {
    std::vector<double> vel;
    std::vector<int> pos;
    std::vector<int> p_best_pos;
    Score p_best{};
};

template <typename Score, typename EvalFn, typename BetterFn>
std::vector<DiscreteParticle<Score>> init_discrete_swarm(int num_particles,
                                                         int dimension,
                                                         int min_val,
                                                         int max_val,
                                                         EvalFn &&evaluate,
                                                         BetterFn &&is_better,
                                                         Score &g_best,
                                                         std::vector<int> &g_best_pos,
                                                         std::mt19937 &rng) {
    const double max_vel = std::max(1.0, 0.5 * static_cast<double>(max_val - min_val));
    std::uniform_real_distribution<double> vel_dist(-max_vel, max_vel);
    std::vector<DiscreteParticle<Score>> particles(num_particles);

    for (int i = 0; i < num_particles; ++i) {
        auto &p = particles[i];
        p.pos = random_discrete(dimension, min_val, max_val, rng);
        p.vel.resize(dimension);
        for (double &v : p.vel) {
            v = vel_dist(rng);
        }
        p.p_best_pos = p.pos;
        p.p_best = evaluate(p.pos);
        if (i == 0 || is_better(p.p_best, g_best)) {
            g_best = p.p_best;
            g_best_pos = p.pos;
        }
    }
    return particles;
}

template <typename Score, typename EvalFn, typename BetterFn>
void step_discrete_swarm(std::vector<DiscreteParticle<Score>> &particles,
                         int min_val,
                         int max_val,
                         const PSOConfig &config,
                         EvalFn &&evaluate,
                         BetterFn &&is_better,
                         Score &g_best,
                         std::vector<int> &g_best_pos,
                         std::mt19937 &rng) {
    const int dimension = static_cast<int>(g_best_pos.size());
    const double max_vel = std::max(1.0, 0.5 * static_cast<double>(max_val - min_val));
    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

    for (auto &p : particles) {
        for (int d = 0; d < dimension; ++d) {
            const double r1 = unit_dist(rng);
            const double r2 = unit_dist(rng);
            p.vel[d] = config.w * p.vel[d] +
                       config.c1 * r1 * static_cast<double>(p.p_best_pos[d] - p.pos[d]) +
                       config.c2 * r2 * static_cast<double>(g_best_pos[d] - p.pos[d]);
            p.vel[d] = std::clamp(p.vel[d], -max_vel, max_vel);
            const int candidate =
                static_cast<int>(std::llround(static_cast<double>(p.pos[d]) + p.vel[d]));
            p.pos[d] = std::clamp(candidate, min_val, max_val);
        }
        const Score score = evaluate(p.pos);
        if (is_better(score, p.p_best)) {
            p.p_best = score;
            p.p_best_pos = p.pos;
        }
        if (is_better(score, g_best)) {
            g_best = score;
            g_best_pos = p.pos;
        }
    }
}

} // namespace detail

/**
 * @brief Domain-agnostic Particle Swarm Optimization (PSO) for continuous and discrete optimization.
 */
class ParticleSwarm {
  public:
    template <typename EvalFn>
        requires concepts::ContinuousObjective<EvalFn>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        double init_low,
        double init_high,
        EvalFn &&fitness,
        const PSOConfig &config = {}) {
        detail::require(dimension > 0, "ParticleSwarm::solve_continuous: dimension must be > 0");
        detail::require(init_low < init_high,
                        "ParticleSwarm::solve_continuous: init_low must be < init_high");
        detail::require(config.num_particles > 0 && config.max_epochs > 0,
                        "ParticleSwarm: num_particles and max_epochs must be > 0");

        struct Particle {
            std::vector<double> pos;
            std::vector<double> vel;
            std::vector<double> p_best_pos;
            double p_best = std::numeric_limits<double>::max();
        };

        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> pos_dist(init_low, init_high);
        const double vel_span = (init_high - init_low) * 0.1;
        std::uniform_real_distribution<double> vel_dist(-vel_span, vel_span);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        std::vector<Particle> particles(config.num_particles);
        double g_best = std::numeric_limits<double>::max();
        std::vector<double> g_best_pos(dimension, 0.0);

        for (auto &p : particles) {
            p.pos.resize(dimension);
            p.vel.resize(dimension);
            for (int d = 0; d < dimension; ++d) {
                p.pos[d] = pos_dist(rng);
                p.vel[d] = vel_dist(rng);
            }
            apply_bounds(p.pos, config.bounds, &p.vel);
            p.p_best_pos = p.pos;
            p.p_best = fitness(p.pos);
            if (p.p_best < g_best) {
                g_best = p.p_best;
                g_best_pos = p.pos;
            }
        }

        int stagnation = 0;
        int converged_epoch = 0;
        int total_epochs = 0;
        std::vector<double> history;
        if (config.record_history) {
            history.reserve(config.max_epochs);
        }

        for (int epoch = 1; epoch <= config.max_epochs; ++epoch) {
            total_epochs = epoch;
            double best_before = g_best;
            for (auto &p : particles) {
                for (int d = 0; d < dimension; ++d) {
                    const double r1 = unit_dist(rng);
                    const double r2 = unit_dist(rng);
                    p.vel[d] = config.w * p.vel[d] +
                               config.c1 * r1 * (p.p_best_pos[d] - p.pos[d]) +
                               config.c2 * r2 * (g_best_pos[d] - p.pos[d]);
                    p.pos[d] += p.vel[d];
                }
                apply_bounds(p.pos, config.bounds, &p.vel);
                const double val = fitness(p.pos);
                if (val < p.p_best) {
                    p.p_best = val;
                    p.p_best_pos = p.pos;
                }
                if (val < g_best) {
                    g_best = val;
                    g_best_pos = p.pos;
                }
            }

            if (config.record_history) {
                history.push_back(g_best);
            }

            if (best_before - g_best > config.eps) {
                stagnation = 0;
                converged_epoch = epoch;
            } else {
                ++stagnation;
                if (config.patience > 0 && stagnation >= config.patience) {
                    break;
                }
            }
        }

        return OptimizationResult<std::vector<double>, double>{
            g_best, std::move(g_best_pos), converged_epoch, total_epochs, std::move(history)};
    }

    /**
     * @brief Bounded continuous PSO minimization using @p bounds for initialization and enforcement.
     */
    template <typename EvalFn>
        requires concepts::ContinuousObjective<EvalFn>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        const ContinuousBounds &bounds,
        EvalFn &&fitness,
        const PSOConfig &config = {}) {
        PSOConfig eff = config;
        eff.bounds = bounds;
        return solve_continuous(
            dimension, bounds.low, bounds.high, std::forward<EvalFn>(fitness), eff);
    }

    /**
     * @brief Discrete integer-vector PSO over [min_val, max_val]^dimension.
     */
    template <typename Score = void,
              typename EvalFn,
              typename BetterFn>
        requires concepts::ScoreComparator<BetterFn, EvalFn, std::vector<int>>
    static auto solve_discrete(int dimension,
                               int min_val,
                               int max_val,
                               EvalFn &&evaluate,
                               BetterFn &&is_better,
                               const PSOConfig &config = {}) {
        detail::require(dimension > 0, "ParticleSwarm::solve_discrete: dimension must be > 0");
        detail::require(min_val <= max_val,
                        "ParticleSwarm::solve_discrete: min_val must be <= max_val");
        detail::require(config.num_particles > 0 && config.max_epochs > 0,
                        "ParticleSwarm: num_particles and max_epochs must be > 0");

        using ActualScore = std::conditional_t<
            std::is_void_v<Score>,
            std::decay_t<decltype(evaluate(std::declval<const std::vector<int> &>()))>,
            Score>;

        std::mt19937 rng(config.seed);
        ActualScore g_best{};
        std::vector<int> g_best_pos;
        auto particles = detail::init_discrete_swarm<ActualScore>(
            config.num_particles, dimension, min_val, max_val, evaluate, is_better, g_best, g_best_pos, rng);

        int stagnation = 0;
        int converged_epoch = 0;
        int total_epochs = 0;
        std::vector<ActualScore> history;
        if (config.record_history) {
            history.reserve(config.max_epochs);
        }

        for (int epoch = 1; epoch <= config.max_epochs; ++epoch) {
            total_epochs = epoch;
            const ActualScore prev_best = g_best;
            detail::step_discrete_swarm(
                particles, min_val, max_val, config, evaluate, is_better, g_best, g_best_pos, rng);

            if (config.record_history) {
                history.push_back(g_best);
            }

            if (is_better(g_best, prev_best)) {
                stagnation = 0;
                converged_epoch = epoch;
            } else {
                ++stagnation;
                if (config.patience > 0 && stagnation >= config.patience) {
                    break;
                }
            }
        }

        return OptimizationResult<std::vector<int>, ActualScore>{
            g_best, std::move(g_best_pos), converged_epoch, total_epochs, std::move(history)};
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
                               const PSOConfig &config = {}) {
        return solve_discrete<void>(
            dimension, min_val, max_val, std::forward<EvalFn>(evaluate), std::less<>{}, config);
    }
};

struct HybridPSOSAConfig {
    PSOConfig pso{};
    SAConfig sa{};
    int sa_trigger_patience = 4; // Trigger SA refinement after this many stagnant PSO epochs
};

/**
 * @brief Domain-agnostic Hybrid PSO + Simulated Annealing solver for discrete integer vectors.
 *
 * Evolves with discrete PSO and triggers temperature-scaled SA local refinement from the
 * global best solution whenever PSO stagnates.
 */
class HybridPSOSA {
  public:
    template <typename Score = void,
              typename EvalFn,
              typename BetterFn>
        requires concepts::ScoreComparator<BetterFn, EvalFn, std::vector<int>>
    static auto solve_discrete(int dimension,
                               int min_val,
                               int max_val,
                               EvalFn &&evaluate,
                               BetterFn &&is_better,
                               const HybridPSOSAConfig &config = {}) {
        detail::require(dimension > 0, "HybridPSOSA::solve_discrete: dimension must be > 0");
        detail::require(min_val <= max_val,
                        "HybridPSOSA::solve_discrete: min_val must be <= max_val");
        detail::require(config.pso.num_particles > 0 && config.pso.max_epochs > 0,
                        "HybridPSOSA: num_particles and max_epochs must be > 0");

        using ActualScore = std::conditional_t<
            std::is_void_v<Score>,
            std::decay_t<decltype(evaluate(std::declval<const std::vector<int> &>()))>,
            Score>;

        std::mt19937 rng(config.pso.seed);
        ActualScore g_best{};
        std::vector<int> g_best_pos;
        auto particles = detail::init_discrete_swarm<ActualScore>(
            config.pso.num_particles, dimension, min_val, max_val, evaluate, is_better, g_best, g_best_pos, rng);

        const double log_max_temp = std::log2(std::max(1e-9, config.sa.initial_temp) + 1.0);
        std::uniform_int_distribution<int> val_dist(min_val, max_val);
        int stagnation = 0;
        int converged_epoch = 0;
        int total_epochs = 0;
        std::vector<ActualScore> history;
        if (config.pso.record_history) {
            history.reserve(config.pso.max_epochs);
        }

        for (int epoch = 1; epoch <= config.pso.max_epochs; ++epoch) {
            total_epochs = epoch;
            const ActualScore prev_best = g_best;
            detail::step_discrete_swarm(
                particles, min_val, max_val, config.pso, evaluate, is_better, g_best, g_best_pos, rng);

            if (stagnation >= config.sa_trigger_patience) {
                SAConfig sa_cfg = config.sa;
                sa_cfg.seed = rng();
                sa_cfg.record_history = false;

                auto sa_res = SimulatedAnnealing::solve<std::vector<int>, ActualScore>(
                    g_best_pos,
                    evaluate,
                    is_better,
                    [&](const std::vector<int> &state, double temp, std::mt19937 &sa_rng) {
                        std::vector<int> next = state;
                        const double flip_prob = std::log2(std::max(0.0, temp) + 1.0) / log_max_temp;
                        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
                        for (int i = 0; i < dimension; ++i) {
                            if (unit_dist(sa_rng) < flip_prob) {
                                if (max_val - min_val == 1) {
                                    next[i] = min_val + max_val - next[i];
                                } else if (min_val < max_val) {
                                    next[i] = val_dist(sa_rng);
                                }
                            }
                        }
                        return next;
                    },
                    cooling::exponential(0.998),
                    sa_cfg);

                if (is_better(sa_res.best_score, g_best)) {
                    g_best = sa_res.best_score;
                    g_best_pos = std::move(sa_res.best_solution);
                }
            }

            if (config.pso.record_history) {
                history.push_back(g_best);
            }

            if (is_better(g_best, prev_best)) {
                stagnation = 0;
                converged_epoch = epoch;
            } else {
                ++stagnation;
                if (config.pso.patience > 0 && stagnation >= config.pso.patience) {
                    break;
                }
            }
        }

        return OptimizationResult<std::vector<int>, ActualScore>{
            g_best, std::move(g_best_pos), converged_epoch, total_epochs, std::move(history)};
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
                               const HybridPSOSAConfig &config = {}) {
        return solve_discrete<void>(
            dimension, min_val, max_val, std::forward<EvalFn>(evaluate), std::less<>{}, config);
    }
};

} // namespace gene_gym
