#pragma once

#include "../utilities/bounds.hpp"
#include "../utilities/concepts.hpp"
#include "../utilities/operators.hpp"
#include "../utilities/result.hpp"
#include "../utilities/validation.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <numeric>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

namespace gene_gym {

struct GAConfig {
    int population_size = 60;
    int max_epochs = 500;
    int patience = 20; // Early stop after `patience` epochs without improvement (<= 0 disables)
    double crossover_rate = 0.9;
    double mutation_rate = 0.2;
    double eta_c = 20.0; // SBX distribution index (continuous mode)
    double eta_m = 20.0; // Polynomial mutation index (continuous mode)
    ContinuousBounds bounds{};
    bool record_history = false;
    std::uint32_t seed = 42;
};

/**
 * @brief Generic (mu + lambda) Elitist Genetic Algorithm solver.
 */
class GeneticAlgorithm {
  public:
    template <typename Genome,
              typename Score,
              typename InitFn,
              typename EvalFn,
              typename BetterFn,
              typename CrossoverFn,
              typename MutateFn>
        requires concepts::RngInitializer<InitFn, Genome> &&
                 concepts::ScoreComparator<BetterFn, EvalFn, Genome> &&
                 concepts::CrossoverOperator<CrossoverFn, Genome> &&
                 concepts::MutationOperator<MutateFn, Genome>
    static OptimizationResult<Genome, Score> solve(InitFn &&init_genome,
                                         EvalFn &&evaluate,
                                         BetterFn &&is_better,
                                         CrossoverFn &&crossover,
                                         MutateFn &&mutate,
                                         const GAConfig &config = {}) {
        detail::require(config.population_size > 1 && config.max_epochs > 0,
                        "GeneticAlgorithm::solve: population_size must be > 1 and max_epochs > 0");

        struct Individual {
            Genome genome;
            Score score;
        };

        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
        std::uniform_int_distribution<int> pop_dist(0, config.population_size - 1);

        std::vector<Individual> population;
        population.reserve(config.population_size);
        for (int i = 0; i < config.population_size; ++i) {
            Genome g = init_genome(rng);
            Score s = evaluate(g);
            population.push_back(Individual{std::move(g), s});
        }

        auto cmp = [&](const Individual &a, const Individual &b) {
            return is_better(a.score, b.score);
        };
        std::sort(population.begin(), population.end(), cmp);

        Individual best = population.front();
        int last_improved_epoch = 0;
        int total_epochs = 0;
        std::vector<Score> history;
        if (config.record_history) {
            history.reserve(config.max_epochs);
        }

        std::vector<Individual> combined;
        combined.reserve(config.population_size * 2);

        for (int epoch = 1; epoch <= config.max_epochs; ++epoch) {
            total_epochs = epoch;
            combined.clear();

            for (int i = 0; i < config.population_size; ++i) {
                Genome child = population[i].genome;
                if (unit_dist(rng) < config.crossover_rate) {
                    const int mate_idx = pop_dist(rng);
                    child = crossover(child, population[mate_idx].genome, rng);
                }
                if (unit_dist(rng) < config.mutation_rate) {
                    child = mutate(child, rng);
                }
                Score s = evaluate(child);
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

            if (is_better(population.front().score, best.score)) {
                best = population.front();
                last_improved_epoch = epoch;
            }
            if (config.record_history) {
                history.push_back(best.score);
            }

            if (config.patience > 0 && (epoch - last_improved_epoch) >= config.patience) {
                break;
            }
        }

        return OptimizationResult<Genome, Score>{
            best.score, std::move(best.genome), last_improved_epoch, total_epochs, std::move(history)};
    }

    /**
     * @brief Real-coded continuous GA minimization via SBX crossover and polynomial mutation.
     */
    template <typename EvalFn>
        requires concepts::ContinuousObjective<EvalFn>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        double low,
        double high,
        EvalFn &&fitness,
        const GAConfig &config = {}) {
        detail::require(dimension > 0, "GeneticAlgorithm::solve_continuous: dimension must be > 0");
        detail::require(low < high, "GeneticAlgorithm::solve_continuous: low must be < high");

        const double per_var_mut = 1.0 / static_cast<double>(dimension);
        GAConfig eff_cfg = config;
        eff_cfg.mutation_rate = 1.0;

        auto init_fn = [&](std::mt19937 &rng) {
            std::uniform_real_distribution<double> dist(low, high);
            std::vector<double> x(dimension);
            for (double &v : x) {
                v = dist(rng);
            }
            apply_bounds(x, config.bounds);
            return x;
        };

        auto crossover_fn = [&](const std::vector<double> &a,
                                const std::vector<double> &b,
                                std::mt19937 &rng) {
            auto child = detail::sbx_crossover(a, b, low, high, config.eta_c, rng);
            apply_bounds(child, config.bounds);
            return child;
        };

        auto mutate_fn = [&](const std::vector<double> &x, std::mt19937 &rng) {
            auto child =
                detail::polynomial_mutation(x, low, high, per_var_mut, config.eta_m, rng);
            apply_bounds(child, config.bounds);
            return child;
        };

        return solve<std::vector<double>, double>(init_fn,
                                                  std::forward<EvalFn>(fitness),
                                                  std::less<double>{},
                                                  crossover_fn,
                                                  mutate_fn,
                                                  eff_cfg);
    }

    /**
     * @brief Bounded continuous GA minimization using @p bounds for initialization and repair.
     */
    template <typename EvalFn>
        requires concepts::ContinuousObjective<EvalFn>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        const ContinuousBounds &bounds,
        EvalFn &&fitness,
        const GAConfig &config = {}) {
        GAConfig eff = config;
        eff.bounds = bounds;
        return solve_continuous(
            dimension, bounds.low, bounds.high, std::forward<EvalFn>(fitness), eff);
    }

    /**
     * @brief Convenience wrapper for integer-vector genomes with values in [min_val, max_val].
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
                               const GAConfig &config = {}) {
        detail::require(dimension > 0, "GeneticAlgorithm::solve_discrete: dimension must be > 0");
        detail::require(min_val <= max_val,
                        "GeneticAlgorithm::solve_discrete: min_val must be <= max_val");

        using ActualScore = std::conditional_t<
            std::is_void_v<Score>,
            std::decay_t<decltype(evaluate(std::declval<const std::vector<int> &>()))>,
            Score>;

        auto init_fn = [&](std::mt19937 &rng) {
            return detail::random_discrete(dimension, min_val, max_val, rng);
        };

        auto crossover_fn = [](const std::vector<int> &a,
                               const std::vector<int> &b,
                               std::mt19937 &rng) {
            return detail::discrete_single_point_crossover(a, b, rng);
        };

        auto mutate_fn = [&](const std::vector<int> &g, std::mt19937 &rng) {
            return detail::mutate_discrete(g, min_val, max_val, rng);
        };

        return solve<std::vector<int>, ActualScore>(
            init_fn,
            std::forward<EvalFn>(evaluate),
            std::forward<BetterFn>(is_better),
            crossover_fn,
            mutate_fn,
            config);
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
                               const GAConfig &config = {}) {
        return solve_discrete<void>(
            dimension, min_val, max_val, std::forward<EvalFn>(evaluate), std::less<>{}, config);
    }

    /**
     * @brief Convenience wrapper for permutation genomes over {0, ..., n - 1}.
     */
    template <typename Score = void,
              typename EvalFn,
              typename BetterFn>
        requires concepts::ScoreComparator<BetterFn, EvalFn, std::vector<int>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  BetterFn &&is_better,
                                  const GAConfig &config = {}) {
        detail::require(n > 1, "GeneticAlgorithm::solve_permutation: n must be > 1");

        using ActualScore = std::conditional_t<
            std::is_void_v<Score>,
            std::decay_t<decltype(evaluate(std::declval<const std::vector<int> &>()))>,
            Score>;

        auto init_fn = [n](std::mt19937 &rng) { return detail::random_permutation(n, rng); };

        auto crossover_fn = [](const std::vector<int> &a,
                               const std::vector<int> &b,
                               std::mt19937 &rng) {
            return detail::order_crossover(a, b, rng);
        };

        auto mutate_fn = [](const std::vector<int> &perm, std::mt19937 &rng) {
            return detail::mutate_permutation(perm, rng);
        };

        return solve<std::vector<int>, ActualScore>(
            init_fn,
            std::forward<EvalFn>(evaluate),
            std::forward<BetterFn>(is_better),
            crossover_fn,
            mutate_fn,
            config);
    }

    /**
     * @brief Minimization shorthand for solve_permutation (defaults to std::less<>).
     */
    template <typename EvalFn>
        requires concepts::Evaluator<EvalFn, std::vector<int>>
    static auto solve_permutation(int n, EvalFn &&evaluate, const GAConfig &config = {}) {
        return solve_permutation<void>(n, std::forward<EvalFn>(evaluate), std::less<>{}, config);
    }
};

} // namespace gene_gym
