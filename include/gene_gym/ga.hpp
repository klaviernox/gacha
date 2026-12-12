#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace gene_gym {

struct GAConfig {
    int population_size = 60;
    int max_epochs = 500;
    int patience = 20; // Early stop after `patience` epochs without improvement (<= 0 disables)
    double crossover_rate = 0.9;
    double mutation_rate = 0.2;
    std::uint32_t seed = std::random_device{}();
};

template <typename Genome, typename Score>
struct GAResult {
    Score best_score;
    Genome best_genome;
    int converged_epoch = 0;
    int total_epochs = 0;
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
    static GAResult<Genome, Score> solve(InitFn &&init_genome,
                                         EvalFn &&evaluate,
                                         BetterFn &&is_better,
                                         CrossoverFn &&crossover,
                                         MutateFn &&mutate,
                                         const GAConfig &config = {}) {
        assert(config.population_size > 1);
        assert(config.max_epochs > 0);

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

            if (config.patience > 0 && (epoch - last_improved_epoch) >= config.patience) {
                break;
            }
        }

        return GAResult<Genome, Score>{best.score, std::move(best.genome), last_improved_epoch, total_epochs};
    }

    /**
     * @brief Convenience wrapper for integer-vector genomes with values in [min_val, max_val].
     */
    template <typename Score, typename EvalFn, typename BetterFn>
    static GAResult<std::vector<int>, Score> solve_discrete(int dimension,
                                                            int min_val,
                                                            int max_val,
                                                            EvalFn &&evaluate,
                                                            BetterFn &&is_better,
                                                            const GAConfig &config = {}) {
        assert(dimension > 0);
        assert(min_val <= max_val);

        auto init_fn = [&](std::mt19937 &rng) {
            std::uniform_int_distribution<int> val_dist(min_val, max_val);
            std::vector<int> genome(dimension);
            for (int &x : genome) {
                x = val_dist(rng);
            }
            return genome;
        };

        auto crossover_fn = [&](const std::vector<int> &a,
                                const std::vector<int> &b,
                                std::mt19937 &rng) {
            std::vector<int> child = a;
            std::uniform_int_distribution<int> cut_dist(0, dimension - 1);
            const int cut = cut_dist(rng);
            for (int i = cut; i < dimension; ++i) {
                child[i] = b[i];
            }
            return child;
        };

        auto mutate_fn = [&](const std::vector<int> &g, std::mt19937 &rng) {
            std::vector<int> next = g;
            std::uniform_int_distribution<int> idx_dist(0, dimension - 1);
            std::uniform_int_distribution<int> val_dist(min_val, max_val);
            next[idx_dist(rng)] = val_dist(rng);
            return next;
        };

        return solve<std::vector<int>, Score>(
            init_fn,
            std::forward<EvalFn>(evaluate),
            std::forward<BetterFn>(is_better),
            crossover_fn,
            mutate_fn,
            config);
    }
};

} // namespace gene_gym
