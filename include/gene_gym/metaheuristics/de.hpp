#pragma once

#include "../utilities/bounds.hpp"
#include "../utilities/concepts.hpp"
#include "../utilities/result.hpp"
#include "../utilities/validation.hpp"

#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace gene_gym {

enum class DEStrategy {
    Rand1Bin, // DE/rand/1/bin (robust multimodal exploration)
    Best1Bin, // DE/best/1/bin (faster local/unimodal convergence)
};

struct DEConfig {
    int population_size = 50;
    int max_epochs = 400;
    int patience = 40;
    double mutation_factor = 0.7; // Differential weight F in (0, 2]
    double crossover_rate = 0.9;  // Binomial crossover probability CR in [0, 1]
    double eps = 1e-9;
    DEStrategy strategy = DEStrategy::Rand1Bin;
    ContinuousBounds bounds{};
    bool record_history = false;
    std::uint32_t seed = 42;
};

/**
 * @brief Differential Evolution (DE) solver for continuous minimization.
 */
class DifferentialEvolution {
  public:
    template <typename EvalFn>
        requires concepts::ContinuousObjective<EvalFn>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        double init_low,
        double init_high,
        EvalFn &&fitness,
        const DEConfig &config = {}) {
        detail::require(dimension > 0,
                        "DifferentialEvolution::solve_continuous: dimension must be > 0");
        detail::require(init_low < init_high,
                        "DifferentialEvolution::solve_continuous: init_low must be < init_high");
        detail::require(config.population_size >= 4 && config.max_epochs > 0,
                        "DifferentialEvolution: population_size must be >= 4 and max_epochs > 0");
        detail::require(config.mutation_factor > 0.0 && config.crossover_rate >= 0.0 &&
                            config.crossover_rate <= 1.0,
                        "DifferentialEvolution: invalid mutation_factor or crossover_rate");

        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> pos_dist(init_low, init_high);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
        std::uniform_int_distribution<int> pop_dist(0, config.population_size - 1);
        std::uniform_int_distribution<int> dim_dist(0, dimension - 1);

        std::vector<std::vector<double>> pop(config.population_size,
                                             std::vector<double>(dimension));
        std::vector<double> scores(config.population_size, std::numeric_limits<double>::max());

        double best_value = std::numeric_limits<double>::max();
        std::vector<double> best_pos(dimension, 0.0);

        for (int i = 0; i < config.population_size; ++i) {
            for (int d = 0; d < dimension; ++d) {
                pop[i][d] = pos_dist(rng);
            }
            apply_bounds(pop[i], config.bounds);
            scores[i] = fitness(pop[i]);
            if (scores[i] < best_value) {
                best_value = scores[i];
                best_pos = pop[i];
            }
        }

        auto pick_distinct = [&](int exclude1, int exclude2, int exclude3) {
            int idx = pop_dist(rng);
            while (idx == exclude1 || idx == exclude2 || idx == exclude3) {
                idx = (idx + 1) % config.population_size;
            }
            return idx;
        };

        std::vector<double> trial(dimension);
        int stagnation = 0;
        int converged_epoch = 0;
        int total_epochs = 0;
        std::vector<double> history;
        if (config.record_history) {
            history.reserve(config.max_epochs);
        }

        for (int epoch = 1; epoch <= config.max_epochs; ++epoch) {
            total_epochs = epoch;
            const double prev_best = best_value;

            for (int i = 0; i < config.population_size; ++i) {
                const int r1 = pick_distinct(i, -1, -1);
                const int r2 = pick_distinct(i, r1, -1);
                const int r3 = (config.strategy == DEStrategy::Rand1Bin)
                                   ? pick_distinct(i, r1, r2)
                                   : -1;
                const auto &base =
                    (config.strategy == DEStrategy::Rand1Bin) ? pop[r1] : best_pos;
                const auto &diff_a = (config.strategy == DEStrategy::Rand1Bin) ? pop[r2] : pop[r1];
                const auto &diff_b = (config.strategy == DEStrategy::Rand1Bin) ? pop[r3] : pop[r2];

                const int j_rand = dim_dist(rng);
                for (int d = 0; d < dimension; ++d) {
                    if (d == j_rand || unit_dist(rng) < config.crossover_rate) {
                        trial[d] = base[d] + config.mutation_factor * (diff_a[d] - diff_b[d]);
                    } else {
                        trial[d] = pop[i][d];
                    }
                }
                apply_bounds(trial, config.bounds);

                const double trial_score = fitness(trial);
                if (trial_score <= scores[i]) {
                    pop[i] = trial;
                    scores[i] = trial_score;
                    if (trial_score < best_value) {
                        best_value = trial_score;
                        best_pos = pop[i];
                    }
                }
            }

            if (config.record_history) {
                history.push_back(best_value);
            }

            if (prev_best - best_value > config.eps) {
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
            best_value, std::move(best_pos), converged_epoch, total_epochs, std::move(history)};
    }

    /**
     * @brief Bounded continuous DE minimization using @p bounds for initialization and repair.
     */
    template <typename EvalFn>
        requires concepts::ContinuousObjective<EvalFn>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        const ContinuousBounds &bounds,
        EvalFn &&fitness,
        const DEConfig &config = {}) {
        DEConfig eff = config;
        eff.bounds = bounds;
        return solve_continuous(
            dimension, bounds.low, bounds.high, std::forward<EvalFn>(fitness), eff);
    }
};

} // namespace gene_gym
