#pragma once

#include "../utilities/bounds.hpp"
#include "../utilities/graph_generator.hpp"
#include "../utilities/result.hpp"
#include "sa.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace gene_gym {

struct PSOConfig {
    int num_particles = 40;
    int max_epochs = 400;
    int patience = 7; // Stop after `patience` epochs without significant improvement
    double w = 0.729;
    double c1 = 1.49445;
    double c2 = 1.49445;
    double eps = 1e-6;
    ContinuousBounds bounds{};
    bool record_history = false;
    std::uint32_t seed = std::random_device{}();
};

/**
 * @brief Continuous Particle Swarm Optimization (minimization).
 */
class ContinuousPSO {
  public:
    template <typename EvalFn>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        double init_low,
        double init_high,
        EvalFn &&fitness,
        const PSOConfig &config = {}) {
        assert(dimension > 0);
        assert(config.num_particles > 0 && config.max_epochs > 0);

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
};

namespace detail {

inline int evaluate_cut(const graph::AdjacencyList &adj, const std::vector<int> &partition) {
    const int n = static_cast<int>(adj.size());
    bool has_zero = false;
    bool has_one = false;
    for (int side : partition) {
        if (side == 0) {
            has_zero = true;
        } else {
            has_one = true;
        }
    }
    if (!has_zero || !has_one) {
        return -1;
    }

    int cut = 0;
    for (int u = 0; u < n; ++u) {
        for (int v : adj[u]) {
            if (u < v && partition[u] != partition[v]) {
                ++cut;
            }
        }
    }
    return cut;
}

struct BinaryParticle {
    std::vector<double> vel;
    std::vector<int> pos;
    std::vector<int> p_best_pos;
    int p_best = -1;
};

inline void step_binary_pso(std::vector<BinaryParticle> &particles,
                            const graph::AdjacencyList &adj,
                            const PSOConfig &config,
                            int &g_best,
                            std::vector<int> &g_best_pos,
                            std::mt19937 &rng) {
    const int n = static_cast<int>(adj.size());
    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

    for (auto &p : particles) {
        for (int i = 0; i < n; ++i) {
            const double r1 = unit_dist(rng);
            const double r2 = unit_dist(rng);
            p.vel[i] = config.w * p.vel[i] +
                       config.c1 * r1 * static_cast<double>(p.p_best_pos[i] - p.pos[i]) +
                       config.c2 * r2 * static_cast<double>(g_best_pos[i] - p.pos[i]);
            const double tmp_pos = static_cast<double>(p.pos[i]) + p.vel[i];
            p.pos[i] = (std::fabs(tmp_pos) < std::fabs(tmp_pos - 1.0)) ? 0 : 1;
        }
        const int score = evaluate_cut(adj, p.pos);
        if (score > p.p_best) {
            p.p_best = score;
            p.p_best_pos = p.pos;
        }
        if (score > g_best) {
            g_best = score;
            g_best_pos = p.pos;
        }
    }
}

inline std::vector<BinaryParticle> init_binary_swarm(const graph::AdjacencyList &adj,
                                                     int num_particles,
                                                     int &g_best,
                                                     std::vector<int> &g_best_pos,
                                                     std::mt19937 &rng) {
    const int n = static_cast<int>(adj.size());
    std::uniform_int_distribution<int> bit_dist(0, 1);
    std::uniform_real_distribution<double> vel_dist(-1.0, 1.0);

    std::vector<BinaryParticle> particles(num_particles);
    g_best = -1;
    g_best_pos.assign(n, 0);

    for (auto &p : particles) {
        p.pos.resize(n);
        p.vel.resize(n);
        for (int i = 0; i < n; ++i) {
            p.pos[i] = bit_dist(rng);
            p.vel[i] = vel_dist(rng);
        }
        p.p_best_pos = p.pos;
        p.p_best = evaluate_cut(adj, p.pos);
        if (p.p_best > g_best) {
            g_best = p.p_best;
            g_best_pos = p.pos;
        }
    }
    return particles;
}

} // namespace detail

/**
 * @brief Binary Particle Swarm Optimization for the Max-Cut problem.
 */
class BinaryMaxCutPSO {
  public:
    static OptimizationResult<std::vector<int>, int> solve(const graph::AdjacencyList &adj,
                                                           const PSOConfig &config = {}) {
        assert(adj.size() > 1);
        std::mt19937 rng(config.seed);

        int g_best = -1;
        std::vector<int> g_best_pos;
        auto particles = detail::init_binary_swarm(adj, config.num_particles, g_best, g_best_pos, rng);

        int stagnation = 0;
        int converged_epoch = 0;
        int total_epochs = 0;
        std::vector<int> history;
        if (config.record_history) {
            history.reserve(config.max_epochs);
        }

        for (int epoch = 1; epoch <= config.max_epochs; ++epoch) {
            total_epochs = epoch;
            const int prev_best = g_best;
            detail::step_binary_pso(particles, adj, config, g_best, g_best_pos, rng);
            if (config.record_history) {
                history.push_back(g_best);
            }
            if (g_best == prev_best) {
                ++stagnation;
                if (config.patience > 0 && stagnation >= config.patience) {
                    break;
                }
            } else {
                stagnation = 0;
                converged_epoch = epoch;
            }
        }

        return OptimizationResult<std::vector<int>, int>{
            g_best, std::move(g_best_pos), converged_epoch, total_epochs, std::move(history)};
    }
};

struct HybridMaxCutConfig {
    PSOConfig pso{};
    SAConfig sa{};
    int sa_trigger_patience = 4; // Trigger SA refinement after this many stagnant PSO epochs
};

/**
 * @brief Hybrid PSO + Simulated Annealing solver for Max-Cut.
 *
 * Runs binary PSO, and when global best stagnates, invokes Simulated Annealing
 * to escape local optima before continuing PSO updates.
 */
class HybridMaxCutPSO {
  public:
    static OptimizationResult<std::vector<int>, int> solve(const graph::AdjacencyList &adj,
                                                           const HybridMaxCutConfig &config = {}) {
        const int n = static_cast<int>(adj.size());
        assert(n > 1);
        std::mt19937 rng(config.pso.seed);

        int g_best = -1;
        std::vector<int> g_best_pos;
        auto particles = detail::init_binary_swarm(adj, config.pso.num_particles, g_best, g_best_pos, rng);

        const double log_max_temp = std::log2(config.sa.initial_temp + 1.0);
        int stagnation = 0;
        int converged_epoch = 0;
        int total_epochs = 0;
        std::vector<int> history;
        if (config.pso.record_history) {
            history.reserve(config.pso.max_epochs);
        }

        for (int epoch = 1; epoch <= config.pso.max_epochs; ++epoch) {
            total_epochs = epoch;
            const int prev_best = g_best;
            detail::step_binary_pso(particles, adj, config.pso, g_best, g_best_pos, rng);

            if (stagnation >= config.sa_trigger_patience) {
                SAConfig sa_cfg = config.sa;
                sa_cfg.seed = rng();
                sa_cfg.record_history = false;

                auto sa_res = SimulatedAnnealing::solve<std::vector<int>, int>(
                    g_best_pos,
                    [&](const std::vector<int> &state) { return detail::evaluate_cut(adj, state); },
                    [](int a, int b) { return a > b; },
                    [&](const std::vector<int> &state, double temp, std::mt19937 &sa_rng) {
                        std::vector<int> next = state;
                        const double flip_prob = std::log2(temp + 1.0) / log_max_temp;
                        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
                        for (int i = 0; i < n; ++i) {
                            if (unit_dist(sa_rng) < flip_prob) {
                                next[i] = 1 - next[i];
                            }
                        }
                        return next;
                    },
                    cooling::exponential(0.998),
                    sa_cfg);

                if (sa_res.best_score > g_best) {
                    g_best = sa_res.best_score;
                    g_best_pos = std::move(sa_res.best_solution);
                }
            }

            if (config.pso.record_history) {
                history.push_back(g_best);
            }

            if (g_best == prev_best) {
                ++stagnation;
                if (config.pso.patience > 0 && stagnation >= config.pso.patience) {
                    break;
                }
            } else {
                stagnation = 0;
                converged_epoch = epoch;
            }
        }

        return OptimizationResult<std::vector<int>, int>{
            g_best, std::move(g_best_pos), converged_epoch, total_epochs, std::move(history)};
    }
};

} // namespace gene_gym
