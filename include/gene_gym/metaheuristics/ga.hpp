#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <numeric>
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
    bool record_history = false;
    std::uint32_t seed = std::random_device{}();
};

template <typename Genome, typename Score>
struct GAResult {
    Score best_score;
    Genome best_genome;
    int converged_epoch = 0;
    int total_epochs = 0;
    std::vector<Score> history{};
};

namespace detail {

/**
 * @brief Order Crossover (OX1) for permutation genomes over {0, ..., n-1}.
 */
inline std::vector<int> order_crossover(const std::vector<int> &a,
                                        const std::vector<int> &b,
                                        std::mt19937 &rng) {
    const int n = static_cast<int>(a.size());
    if (n <= 2) {
        return a;
    }
    std::uniform_int_distribution<int> pos_dist(0, n - 1);
    int l = pos_dist(rng);
    int r = pos_dist(rng);
    if (l > r) {
        std::swap(l, r);
    }

    std::vector<int> child(n, -1);
    std::vector<bool> used(n, false);
    for (int i = l; i <= r; ++i) {
        child[i] = a[i];
        used[a[i]] = true;
    }

    int write_pos = (r + 1) % n;
    for (int k = 0; k < n; ++k) {
        const int gene = b[(r + 1 + k) % n];
        if (!used[gene]) {
            child[write_pos] = gene;
            used[gene] = true;
            write_pos = (write_pos + 1) % n;
        }
    }
    return child;
}

/**
 * @brief Permutation mutation: randomly applies swap or subsegment reversal (2-opt).
 */
inline std::vector<int> mutate_permutation(const std::vector<int> &perm, std::mt19937 &rng) {
    const int n = static_cast<int>(perm.size());
    std::vector<int> next = perm;
    if (n < 2) {
        return next;
    }
    std::uniform_int_distribution<int> pos_dist(0, n - 1);
    int i = pos_dist(rng);
    int j = pos_dist(rng);
    if (i == j) {
        j = (i + 1) % n;
    }
    if (i > j) {
        std::swap(i, j);
    }
    std::uniform_int_distribution<int> mode_dist(0, 1);
    if (mode_dist(rng) == 0) {
        std::swap(next[i], next[j]);
    } else {
        std::reverse(next.begin() + i, next.begin() + j + 1);
    }
    return next;
}

} // namespace detail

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

        return GAResult<Genome, Score>{
            best.score, std::move(best.genome), last_improved_epoch, total_epochs, std::move(history)};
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

    /**
     * @brief Convenience wrapper for permutation genomes over {0, ..., n - 1}.
     */
    template <typename Score, typename EvalFn, typename BetterFn>
    static GAResult<std::vector<int>, Score> solve_permutation(int n,
                                                               EvalFn &&evaluate,
                                                               BetterFn &&is_better,
                                                               const GAConfig &config = {}) {
        assert(n > 1);

        auto init_fn = [&](std::mt19937 &rng) {
            std::vector<int> perm(n);
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), rng);
            return perm;
        };

        auto crossover_fn = [](const std::vector<int> &a,
                               const std::vector<int> &b,
                               std::mt19937 &rng) {
            return detail::order_crossover(a, b, rng);
        };

        auto mutate_fn = [](const std::vector<int> &perm, std::mt19937 &rng) {
            return detail::mutate_permutation(perm, rng);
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
