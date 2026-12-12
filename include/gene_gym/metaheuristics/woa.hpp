#pragma once

#include "../utilities/bounds.hpp"
#include "../utilities/concepts.hpp"
#include "../utilities/operators.hpp"
#include "../utilities/result.hpp"
#include "../utilities/validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numbers>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

namespace gene_gym {

struct WOAConfig {
    int population_size = 40;
    int max_epochs = 300;
    int patience = 30;
    double spiral_b = 1.0;
    double eps = 1e-9;
    ContinuousBounds bounds{};
    bool record_history = false;
    std::uint32_t seed = 42;
};

namespace detail {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

template <typename Score>
struct DiscreteIndividual {
    std::vector<int> genome;
    Score score;
};

template <typename Score, typename EvalFn, typename BetterFn>
DiscreteIndividual<Score> step_discrete_woa(std::vector<DiscreteIndividual<Score>> &population,
                                            const DiscreteIndividual<Score> &global_best,
                                            int min_val,
                                            int max_val,
                                            int epoch,
                                            int max_epochs,
                                            double spiral_b,
                                            EvalFn &&evaluate,
                                            BetterFn &&is_better,
                                            std::mt19937 &rng) {
    const int pop_size = static_cast<int>(population.size());
    const int dimension = static_cast<int>(global_best.genome.size());
    const double a = 2.0 - 2.0 * static_cast<double>(epoch) / static_cast<double>(max_epochs);

    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
    std::uniform_real_distribution<double> spiral_dist(-1.0, 1.0);
    std::uniform_int_distribution<int> pop_dist(0, pop_size - 1);

    DiscreteIndividual<Score> epoch_best = global_best;

    for (int i = 0; i < pop_size; ++i) {
        auto &ind = population[i];
        const double r1 = unit_dist(rng);
        const double r2 = unit_dist(rng);
        const double A = 2.0 * a * r1 - a;
        const double C = 2.0 * r2;
        const double prob = unit_dist(rng);

        if (prob < 0.5) {
            if (std::fabs(A) < 1.0) {
                for (int j = 0; j < dimension; ++j) {
                    const double dist = std::fabs(C * static_cast<double>(global_best.genome[j]) -
                                                  static_cast<double>(ind.genome[j]));
                    ind.genome[j] = static_cast<int>(
                        std::llround(static_cast<double>(global_best.genome[j]) - A * dist));
                }
            } else {
                int rand_idx = pop_dist(rng);
                if (rand_idx == i) {
                    rand_idx = (i + 1) % pop_size;
                }
                const auto &rand_ind = population[rand_idx].genome;
                for (int j = 0; j < dimension; ++j) {
                    const double dist = std::fabs(C * static_cast<double>(rand_ind[j]) -
                                                  static_cast<double>(ind.genome[j]));
                    ind.genome[j] = static_cast<int>(
                        std::llround(static_cast<double>(rand_ind[j]) - A * dist));
                }
            }
        } else {
            const double l = spiral_dist(rng);
            const double factor = std::exp(spiral_b * l) * std::cos(kTwoPi * l);
            for (int j = 0; j < dimension; ++j) {
                const double dist = std::fabs(static_cast<double>(global_best.genome[j]) -
                                              static_cast<double>(ind.genome[j]));
                ind.genome[j] = static_cast<int>(
                    std::llround(dist * factor + static_cast<double>(global_best.genome[j])));
            }
        }

        for (int &x : ind.genome) {
            x = std::clamp(x, min_val, max_val);
        }
        ind.score = evaluate(ind.genome);
        if (is_better(ind.score, epoch_best.score)) {
            epoch_best = ind;
        }
    }

    return epoch_best;
}

template <typename Score, typename EvalFn, typename BetterFn>
std::vector<DiscreteIndividual<Score>> init_discrete_population(int pop_size,
                                                                int dimension,
                                                                int min_val,
                                                                int max_val,
                                                                EvalFn &&evaluate,
                                                                BetterFn &&is_better,
                                                                std::mt19937 &rng) {
    std::uniform_int_distribution<int> val_dist(min_val, max_val);
    std::vector<DiscreteIndividual<Score>> population;
    population.reserve(pop_size);
    for (int i = 0; i < pop_size; ++i) {
        std::vector<int> g(dimension);
        for (int &x : g) {
            x = val_dist(rng);
        }
        Score s = evaluate(g);
        population.push_back(DiscreteIndividual<Score>{std::move(g), s});
    }
    std::sort(population.begin(), population.end(), [&](const auto &a, const auto &b) {
        return is_better(a.score, b.score);
    });
    return population;
}

} // namespace detail

/**
 * @brief Whale Optimization Algorithm (WOA) for continuous and discrete optimization.
 */
class WhaleOptimization {
  public:
    template <typename EvalFn>
        requires concepts::ContinuousObjective<EvalFn>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        double init_low,
        double init_high,
        EvalFn &&fitness,
        const WOAConfig &config = {}) {
        detail::require(dimension > 0, "WhaleOptimization::solve_continuous: dimension must be > 0");
        detail::require(init_low < init_high,
                        "WhaleOptimization::solve_continuous: init_low must be < init_high");
        detail::require(config.population_size > 1 && config.max_epochs > 0,
                        "WhaleOptimization: population_size must be > 1 and max_epochs > 0");

        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> pos_dist(init_low, init_high);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
        std::uniform_real_distribution<double> spiral_dist(-1.0, 1.0);
        std::uniform_int_distribution<int> whale_dist(0, config.population_size - 1);

        std::vector<std::vector<double>> whales(config.population_size,
                                                std::vector<double>(dimension));
        std::vector<double> scores(config.population_size, std::numeric_limits<double>::max());

        double best_score = std::numeric_limits<double>::max();
        std::vector<double> best_pos(dimension, 0.0);

        for (int i = 0; i < config.population_size; ++i) {
            for (int d = 0; d < dimension; ++d) {
                whales[i][d] = pos_dist(rng);
            }
            apply_bounds(whales[i], config.bounds);
            scores[i] = fitness(whales[i]);
            if (scores[i] < best_score) {
                best_score = scores[i];
                best_pos = whales[i];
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
            const double prev_best = best_score;
            const double a =
                2.0 - 2.0 * static_cast<double>(epoch) / static_cast<double>(config.max_epochs);

            for (int i = 0; i < config.population_size; ++i) {
                const double r1 = unit_dist(rng);
                const double r2 = unit_dist(rng);
                const double A = 2.0 * a * r1 - a;
                const double C = 2.0 * r2;
                const double prob = unit_dist(rng);

                if (prob < 0.5) {
                    if (std::fabs(A) < 1.0) {
                        for (int d = 0; d < dimension; ++d) {
                            const double dist = std::fabs(C * best_pos[d] - whales[i][d]);
                            whales[i][d] = best_pos[d] - A * dist;
                        }
                    } else {
                        int rand_idx = whale_dist(rng);
                        if (rand_idx == i) {
                            rand_idx = (i + 1) % config.population_size;
                        }
                        const auto &rand_whale = whales[rand_idx];
                        for (int d = 0; d < dimension; ++d) {
                            const double dist = std::fabs(C * rand_whale[d] - whales[i][d]);
                            whales[i][d] = rand_whale[d] - A * dist;
                        }
                    }
                } else {
                    const double l = spiral_dist(rng);
                    const double factor =
                        std::exp(config.spiral_b * l) * std::cos(detail::kTwoPi * l);
                    for (int d = 0; d < dimension; ++d) {
                        const double dist = std::fabs(best_pos[d] - whales[i][d]);
                        whales[i][d] = dist * factor + best_pos[d];
                    }
                }

                apply_bounds(whales[i], config.bounds);
                scores[i] = fitness(whales[i]);
                if (scores[i] < best_score) {
                    best_score = scores[i];
                    best_pos = whales[i];
                }
            }

            if (config.record_history) {
                history.push_back(best_score);
            }

            if (best_score < prev_best - config.eps) {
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
            best_score, std::move(best_pos), converged_epoch, total_epochs, std::move(history)};
    }

    /**
     * @brief Bounded continuous WOA minimization using @p bounds for initialization and repair.
     */
    template <typename EvalFn>
        requires concepts::ContinuousObjective<EvalFn>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        const ContinuousBounds &bounds,
        EvalFn &&fitness,
        const WOAConfig &config = {}) {
        WOAConfig eff = config;
        eff.bounds = bounds;
        return solve_continuous(
            dimension, bounds.low, bounds.high, std::forward<EvalFn>(fitness), eff);
    }

    /**
     * @brief Discrete WOA for integer-vector optimization in [min_val, max_val].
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
                               const WOAConfig &config = {}) {
        detail::require(dimension > 0, "WhaleOptimization::solve_discrete: dimension must be > 0");
        detail::require(min_val <= max_val,
                        "WhaleOptimization::solve_discrete: min_val must be <= max_val");
        detail::require(config.population_size > 1 && config.max_epochs > 0,
                        "WhaleOptimization: population_size must be > 1 and max_epochs > 0");

        using ActualScore = std::conditional_t<
            std::is_void_v<Score>,
            std::decay_t<decltype(evaluate(std::declval<const std::vector<int> &>()))>,
            Score>;

        std::mt19937 rng(config.seed);
        auto population = detail::init_discrete_population<ActualScore>(
            config.population_size, dimension, min_val, max_val, evaluate, is_better, rng);

        auto best = population.front();
        int last_improved_epoch = 0;
        int total_epochs = 0;
        std::vector<ActualScore> history;
        if (config.record_history) {
            history.reserve(config.max_epochs);
        }

        for (int epoch = 1; epoch <= config.max_epochs; ++epoch) {
            total_epochs = epoch;
            auto epoch_best = detail::step_discrete_woa(population,
                                                        best,
                                                        min_val,
                                                        max_val,
                                                        epoch,
                                                        config.max_epochs,
                                                        config.spiral_b,
                                                        evaluate,
                                                        is_better,
                                                        rng);
            if (is_better(epoch_best.score, best.score)) {
                best = std::move(epoch_best);
                last_improved_epoch = epoch;
            }
            if (config.record_history) {
                history.push_back(best.score);
            }
            if (!is_better(best.score, best.score) && epoch != last_improved_epoch &&
                config.patience > 0 && (epoch - last_improved_epoch) >= config.patience) {
                break;
            }
        }

        return OptimizationResult<std::vector<int>, ActualScore>{
            best.score, std::move(best.genome), last_improved_epoch, total_epochs, std::move(history)};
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
                               const WOAConfig &config = {}) {
        return solve_discrete<void>(
            dimension, min_val, max_val, std::forward<EvalFn>(evaluate), std::less<>{}, config);
    }
};

struct HybridGAWOAConfig {
    int population_size = 60;
    int max_epochs = 500;
    int switch_patience = 20; // Switch between GA and WOA after this many stagnant epochs
    int stop_patience = 40;   // Terminate if stagnant across phase switch
    double crossover_rate = 0.9;
    double mutation_rate = 0.2;
    double spiral_b = 1.0;
    bool record_history = false;
    std::uint32_t seed = 42;
};

/**
 * @brief Hybrid Genetic + Whale Optimization Algorithm (HGWA) for discrete integer vectors.
 *
 * Evolves with elitist GA and switches to rounded WOA moves upon stagnation to
 * escape local optima, switching back to GA when better solutions are found.
 */
class HybridGAWOA {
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
                               const HybridGAWOAConfig &config = {}) {
        detail::require(dimension > 0, "HybridGAWOA::solve_discrete: dimension must be > 0");
        detail::require(min_val <= max_val,
                        "HybridGAWOA::solve_discrete: min_val must be <= max_val");
        detail::require(config.population_size > 1 && config.max_epochs > 0,
                        "HybridGAWOA: population_size must be > 1 and max_epochs > 0");

        using ActualScore = std::conditional_t<
            std::is_void_v<Score>,
            std::decay_t<decltype(evaluate(std::declval<const std::vector<int> &>()))>,
            Score>;
        using Individual = detail::DiscreteIndividual<ActualScore>;

        std::mt19937 rng(config.seed);
        std::uniform_int_distribution<int> pop_dist(0, config.population_size - 1);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        auto population = detail::init_discrete_population<ActualScore>(
            config.population_size, dimension, min_val, max_val, evaluate, is_better, rng);

        auto cmp = [&](const Individual &a, const Individual &b) {
            return is_better(a.score, b.score);
        };

        Individual best = population.front();
        int last_improved_epoch = 0;
        int phase_stagnation = 0;
        int total_epochs = 0;
        bool use_ga = true;
        std::vector<ActualScore> history;
        if (config.record_history) {
            history.reserve(config.max_epochs);
        }

        std::vector<Individual> combined;
        combined.reserve(config.population_size * 2);

        for (int epoch = 1; epoch <= config.max_epochs; ++epoch) {
            total_epochs = epoch;
            Individual epoch_best = best;

            if (use_ga) {
                combined.clear();
                for (int i = 0; i < config.population_size; ++i) {
                    std::vector<int> child = population[i].genome;
                    if (unit_dist(rng) < config.crossover_rate) {
                        const int mate = pop_dist(rng);
                        child = detail::discrete_single_point_crossover(
                            child, population[mate].genome, rng);
                    }
                    if (unit_dist(rng) < config.mutation_rate) {
                        child = detail::mutate_discrete(child, min_val, max_val, rng);
                    }
                    ActualScore s = evaluate(child);
                    combined.push_back(Individual{std::move(child), s});
                }
                for (const auto &parent : population) {
                    combined.push_back(parent);
                }
                std::partial_sort(combined.begin(),
                                  combined.begin() + config.population_size,
                                  combined.end(),
                                  cmp);
                population.assign(combined.begin(), combined.begin() + config.population_size);
                epoch_best = population.front();
            } else {
                epoch_best = detail::step_discrete_woa(population,
                                                       best,
                                                       min_val,
                                                       max_val,
                                                       epoch,
                                                       config.max_epochs,
                                                       config.spiral_b,
                                                       evaluate,
                                                       is_better,
                                                       rng);
            }

            if (is_better(epoch_best.score, best.score)) {
                best = epoch_best;
                last_improved_epoch = epoch;
                phase_stagnation = 0;
                if (!use_ga && unit_dist(rng) < 0.6) {
                    use_ga = true;
                }
                if (config.record_history) {
                    history.push_back(best.score);
                }
            } else {
                if (config.record_history) {
                    history.push_back(best.score);
                }
                ++phase_stagnation;
                if (config.stop_patience > 0 && (epoch - last_improved_epoch) >= config.stop_patience) {
                    break;
                }
                if (config.switch_patience > 0 && phase_stagnation >= config.switch_patience) {
                    use_ga = !use_ga;
                    phase_stagnation = 0;
                }
            }
        }

        return OptimizationResult<std::vector<int>, ActualScore>{
            best.score, std::move(best.genome), last_improved_epoch, total_epochs, std::move(history)};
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
                               const HybridGAWOAConfig &config = {}) {
        return solve_discrete<void>(
            dimension, min_val, max_val, std::forward<EvalFn>(evaluate), std::less<>{}, config);
    }
};

} // namespace gene_gym
