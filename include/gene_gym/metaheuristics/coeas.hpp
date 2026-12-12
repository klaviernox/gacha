#pragma once

#include "../utilities/concepts.hpp"
#include "../utilities/operators.hpp"
#include "../utilities/result.hpp"
#include "../utilities/validation.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace gene_gym {

struct COEASConfig {
    int population_size = 60;
    int elite_archive_size = 6;
    int max_epochs = 200;
    int patience = 20;
    double crossover_rate = 0.85;
    double mutation_rate = 0.2;
    int replacement_trials = 5;
    bool record_history = false;
    std::uint32_t seed = 42;
};

namespace detail {

template <typename Genome>
struct COEASIndividual {
    Genome genome;
    double fitness = 0.0;
};

template <typename Genome>
std::vector<COEASIndividual<Genome>> roulette_select(
    const std::vector<COEASIndividual<Genome>> &pool,
    const std::vector<double> &weights,
    int count,
    std::mt19937 &rng) {
    const int n = static_cast<int>(pool.size());
    assert(n > 0);
    std::vector<COEASIndividual<Genome>> selected;
    selected.reserve(count);

    double sum = 0.0;
    for (double w : weights) {
        if (w > 0.0) {
            sum += w;
        }
    }

    if (sum <= 0.0) {
        std::uniform_int_distribution<int> uni(0, n - 1);
        for (int i = 0; i < count; ++i) {
            selected.push_back(pool[uni(rng)]);
        }
        return selected;
    }

    std::uniform_real_distribution<double> unit_dist(0.0, sum);
    for (int i = 0; i < count; ++i) {
        const double r = unit_dist(rng);
        double acc = 0.0;
        int chosen = n - 1;
        for (int j = 0; j < n; ++j) {
            if (weights[j] > 0.0) {
                acc += weights[j];
                if (acc >= r) {
                    chosen = j;
                    break;
                }
            }
        }
        selected.push_back(pool[chosen]);
    }
    return selected;
}

template <typename Genome, typename DistFn>
std::vector<COEASIndividual<Genome>> mating_selection(
    const std::vector<COEASIndividual<Genome>> &pool,
    int target_size,
    DistFn &&distance_fn,
    std::mt19937 &rng) {
    const int n = static_cast<int>(pool.size());
    assert(n > 0);

    std::uniform_int_distribution<int> idx_dist(0, n - 1);
    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

    std::vector<COEASIndividual<Genome>> result;
    result.reserve(target_size);

    while (static_cast<int>(result.size()) < target_size) {
        const int x_idx = idx_dist(rng);
        const auto &x = pool[x_idx];

        int nearest_idx = -1;
        double min_dist = std::numeric_limits<double>::max();
        for (int i = 0; i < n; ++i) {
            if (i == x_idx) {
                continue;
            }
            const double d = distance_fn(x.genome, pool[i].genome);
            if (d > 0.0 && d < min_dist) {
                min_dist = d;
                nearest_idx = i;
            }
        }

        if (nearest_idx == -1) {
            result.push_back(x);
            continue;
        }

        const auto &y = pool[nearest_idx];
        // Diversity-aware selection: accept nearest neighbor if it improves fitness or passes threshold
        const double diversity_prob = std::clamp(min_dist, 0.0, 1.0);
        if (unit_dist(rng) < diversity_prob || y.fitness > x.fitness) {
            result.push_back(y);
        } else {
            result.push_back(x);
        }
    }

    return result;
}

template <typename Genome, typename CrossoverFn, typename MutateFn>
std::vector<COEASIndividual<Genome>> generate_offspring(
    const std::vector<COEASIndividual<Genome>> &parents,
    double crossover_rate,
    double mutation_rate,
    CrossoverFn &&crossover,
    MutateFn &&mutate,
    std::mt19937 &rng) {
    const int n = static_cast<int>(parents.size());
    std::uniform_int_distribution<int> idx_dist(0, n - 1);
    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

    std::vector<COEASIndividual<Genome>> offspring;
    offspring.reserve(n);
    for (int i = 0; i < n; ++i) {
        Genome child = parents[i].genome;
        if (n > 1 && unit_dist(rng) < crossover_rate) {
            int mate = idx_dist(rng);
            if (mate == i) {
                mate = (i + 1) % n;
            }
            child = crossover(child, parents[mate].genome, rng);
        }
        if (unit_dist(rng) < mutation_rate) {
            child = mutate(child, rng);
        }
        offspring.push_back(COEASIndividual<Genome>{std::move(child), 0.0});
    }
    return offspring;
}

template <typename Genome>
std::vector<COEASIndividual<Genome>> competitive_select_original(
    const std::vector<COEASIndividual<Genome>> &candidates,
    double best_fitness,
    int target_size,
    std::mt19937 &rng) {
    const int n = static_cast<int>(candidates.size());
    std::vector<double> quality(n, 0.0);

    for (int i = 0; i < n; ++i) {
        double q = candidates[i].fitness;
        if (best_fitness > candidates[i].fitness) {
            for (int j = 0; j < n; ++j) {
                if (candidates[j].fitness > candidates[i].fitness) {
                    q = std::min(q, candidates[j].fitness * 0.5);
                }
            }
        }
        quality[i] = std::max(0.0, q);
    }

    return roulette_select(candidates, quality, target_size, rng);
}

template <typename Genome, typename DistFn>
std::vector<COEASIndividual<Genome>> competitive_select_helper(
    const std::vector<COEASIndividual<Genome>> &candidates,
    double main_best_helper_fitness,
    int target_size,
    DistFn &&distance_fn,
    std::mt19937 &rng) {
    std::vector<COEASIndividual<Genome>> better_or_equal;
    std::vector<COEASIndividual<Genome>> worse;
    for (const auto &ind : candidates) {
        if (ind.fitness >= main_best_helper_fitness) {
            better_or_equal.push_back(ind);
        } else {
            worse.push_back(ind);
        }
    }

    if (static_cast<int>(better_or_equal.size()) <= target_size) {
        std::vector<COEASIndividual<Genome>> selected = std::move(better_or_equal);
        const int remaining = target_size - static_cast<int>(selected.size());
        if (remaining > 0 && !worse.empty()) {
            std::vector<double> weights;
            weights.reserve(worse.size());
            for (const auto &w : worse) {
                weights.push_back(std::max(0.0, w.fitness));
            }
            auto extra = roulette_select(worse, weights, remaining, rng);
            selected.insert(selected.end(), extra.begin(), extra.end());
        } else if (remaining > 0 && !candidates.empty()) {
            std::uniform_int_distribution<int> uni(0, static_cast<int>(candidates.size()) - 1);
            for (int i = 0; i < remaining; ++i) {
                selected.push_back(candidates[uni(rng)]);
            }
        }
        return selected;
    }

    // Prune most crowded individuals when feasible/high-helper pool exceeds target_size
    while (static_cast<int>(better_or_equal.size()) > target_size) {
        const int cur_n = static_cast<int>(better_or_equal.size());
        int most_crowded_idx = 0;
        double min_total_dist = std::numeric_limits<double>::max();
        for (int i = 0; i < cur_n; ++i) {
            double total_dist = 0.0;
            for (int j = 0; j < cur_n; ++j) {
                if (i != j) {
                    total_dist += distance_fn(better_or_equal[i].genome, better_or_equal[j].genome);
                }
            }
            if (total_dist < min_total_dist) {
                min_total_dist = total_dist;
                most_crowded_idx = i;
            }
        }
        better_or_equal.erase(better_or_equal.begin() + most_crowded_idx);
    }

    return better_or_equal;
}

} // namespace detail

/**
 * @brief Dual-Population Cooperative Evolutionary Algorithm (COEAS).
 *
 * Maintains a main population P_C evaluated on the strict/original objective,
 * an auxiliary population P_D evaluated on a relaxed helper objective, and an
 * elite archive EA with cross-population knowledge transfer.
 *
 * Both evaluate_original and evaluate_helper must return scalar fitness values
 * where larger is better.
 */
class COEAS {
  public:
    template <typename Genome,
              typename InitFn,
              typename EvalOrigFn,
              typename EvalHelpFn,
              typename DistFn,
              typename CrossoverFn,
              typename MutateFn>
        requires concepts::RngInitializer<InitFn, Genome> &&
                 concepts::Evaluator<EvalOrigFn, Genome> &&
                 concepts::Evaluator<EvalHelpFn, Genome> &&
                 concepts::DistanceMetric<DistFn, Genome> &&
                 concepts::CrossoverOperator<CrossoverFn, Genome> &&
                 concepts::MutationOperator<MutateFn, Genome>
    static OptimizationResult<Genome, double> solve(InitFn &&init_genome,
                                     EvalOrigFn &&evaluate_original,
                                     EvalHelpFn &&evaluate_helper,
                                     DistFn &&distance_fn,
                                     CrossoverFn &&crossover,
                                     MutateFn &&mutate,
                                     const COEASConfig &config = {}) {
        detail::require(config.population_size >= 4, "COEAS::solve: population_size must be >= 4");
        detail::require(config.elite_archive_size >= 1, "COEAS::solve: elite_archive_size must be >= 1");
        detail::require(config.max_epochs > 0, "COEAS::solve: max_epochs must be > 0");

        using Individual = detail::COEASIndividual<Genome>;

        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        std::vector<Individual> pop_c;
        std::vector<Individual> pop_d;
        pop_c.reserve(config.population_size);
        pop_d.reserve(config.population_size);

        for (int i = 0; i < config.population_size; ++i) {
            Genome gc = init_genome(rng);
            const double fc = static_cast<double>(evaluate_original(gc));
            pop_c.push_back(Individual{std::move(gc), fc});

            Genome gd = init_genome(rng);
            const double fd = static_cast<double>(evaluate_helper(gd));
            pop_d.push_back(Individual{std::move(gd), fd});
        }

        auto sort_desc = [](std::vector<Individual> &pop) {
            std::sort(pop.begin(), pop.end(), [](const Individual &a, const Individual &b) {
                return a.fitness > b.fitness;
            });
        };

        sort_desc(pop_c);
        std::vector<Individual> archive;
        archive.reserve(config.elite_archive_size);
        for (int i = 0; i < std::min(config.elite_archive_size, config.population_size); ++i) {
            archive.push_back(pop_c[i]);
        }

        Individual best = archive.front();
        int converged_epoch = 0;
        int total_epochs = 0;
        int stagnation = 0;
        std::vector<double> history;
        if (config.record_history) {
            history.reserve(config.max_epochs);
        }

        const int half_pop = std::max(2, config.population_size / 2);

        for (int epoch = 1; epoch <= config.max_epochs; ++epoch) {
            total_epochs = epoch;

            // 1. Mix half of the elite archive into main mating pool P_C0
            std::vector<Individual> archive_sample = archive;
            std::shuffle(archive_sample.begin(), archive_sample.end(), rng);
            const int sample_count = std::max(1, static_cast<int>(archive_sample.size()) / 2);

            std::vector<Individual> pool_c0 = pop_c;
            pool_c0.insert(pool_c0.end(), archive_sample.begin(), archive_sample.begin() + sample_count);

            // 2. Diversity-aware mating selection + offspring generation
            auto parents_c = detail::mating_selection(pool_c0, half_pop, distance_fn, rng);
            auto parents_d = detail::mating_selection(pop_d, half_pop, distance_fn, rng);

            auto off_c = detail::generate_offspring(
                parents_c, config.crossover_rate, config.mutation_rate, crossover, mutate, rng);
            auto off_d = detail::generate_offspring(
                parents_d, config.crossover_rate, config.mutation_rate, crossover, mutate, rng);

            for (auto &ind : off_c) {
                ind.fitness = static_cast<double>(evaluate_original(ind.genome));
            }
            for (auto &ind : off_d) {
                ind.fitness = static_cast<double>(evaluate_helper(ind.genome));
            }

            // 3. Competitive environmental selection for P_C and P_D
            std::vector<Individual> merged_c = pop_c;
            merged_c.insert(merged_c.end(), off_c.begin(), off_c.end());
            double merged_c_best = best.fitness;
            for (const auto &ind : merged_c) {
                merged_c_best = std::max(merged_c_best, ind.fitness);
            }
            pop_c = detail::competitive_select_original(
                merged_c, merged_c_best, config.population_size, rng);

            const auto best_c_it = std::max_element(
                pop_c.begin(), pop_c.end(), [](const Individual &a, const Individual &b) {
                    return a.fitness < b.fitness;
                });
            const double main_best_helper_fit =
                static_cast<double>(evaluate_helper(best_c_it->genome));

            std::vector<Individual> merged_d = pop_d;
            merged_d.insert(merged_d.end(), off_d.begin(), off_d.end());
            pop_d = detail::competitive_select_helper(
                merged_d, main_best_helper_fit, config.population_size, distance_fn, rng);

            // 4. Update Elite Archive EA and stagnation count
            bool archive_improved = false;
            const double archive_floor = archive.back().fitness;
            for (const auto &ind : pop_c) {
                if (ind.fitness > archive_floor) {
                    archive.push_back(ind);
                }
                if (ind.fitness > best.fitness) {
                    best = ind;
                    converged_epoch = epoch;
                    archive_improved = true;
                }
            }
            sort_desc(archive);
            if (static_cast<int>(archive.size()) > config.elite_archive_size) {
                archive.resize(config.elite_archive_size);
            }

            if (archive_improved) {
                stagnation = 0;
            } else {
                ++stagnation;
            }

            // 5. Replacement Operation (RO): cross-population knowledge transfer
            for (int trial = 0; trial < config.replacement_trials; ++trial) {
                auto worst_c_it = std::min_element(
                    pop_c.begin(), pop_c.end(), [](const Individual &a, const Individual &b) {
                        return a.fitness < b.fitness;
                    });
                auto worst_d_it = std::min_element(
                    pop_d.begin(), pop_d.end(), [](const Individual &a, const Individual &b) {
                        return a.fitness < b.fitness;
                    });

                std::uniform_int_distribution<int> ea_dist(0, static_cast<int>(archive.size()) - 1);
                Genome candidate_genome = mutate(archive[ea_dist(rng)].genome, rng);
                const double cand_orig_fit = static_cast<double>(evaluate_original(candidate_genome));
                const double cand_help_fit = static_cast<double>(evaluate_helper(candidate_genome));

                if (cand_orig_fit > best.fitness) {
                    best = Individual{candidate_genome, cand_orig_fit};
                    converged_epoch = epoch;
                }

                if (cand_orig_fit > worst_c_it->fitness) {
                    *worst_c_it = Individual{candidate_genome, cand_orig_fit};
                    stagnation = 0;
                } else {
                    const double spread = std::max(1e-9, best.fitness - worst_c_it->fitness);
                    const double prob = std::exp(-(best.fitness - cand_orig_fit) / spread);
                    if (unit_dist(rng) < prob) {
                        *worst_c_it = Individual{candidate_genome, cand_orig_fit};
                    }
                }

                if (cand_help_fit > worst_d_it->fitness) {
                    *worst_d_it = Individual{std::move(candidate_genome), cand_help_fit};
                }

                if (stagnation == 0) {
                    break;
                }
            }

            // Also test P_D's best on the original objective to transfer feasible discoveries
            const auto best_d_it = std::max_element(
                pop_d.begin(), pop_d.end(), [](const Individual &a, const Individual &b) {
                    return a.fitness < b.fitness;
                });
            const double d_orig_fit = static_cast<double>(evaluate_original(best_d_it->genome));
            if (d_orig_fit > best.fitness) {
                best = Individual{best_d_it->genome, d_orig_fit};
                converged_epoch = epoch;
                stagnation = 0;
                archive.push_back(best);
                sort_desc(archive);
                if (static_cast<int>(archive.size()) > config.elite_archive_size) {
                    archive.resize(config.elite_archive_size);
                }
            }

            if (config.record_history) {
                history.push_back(best.fitness);
            }

            if (config.patience > 0 && stagnation >= config.patience) {
                break;
            }
        }

        return OptimizationResult<Genome, double>{
            best.fitness, std::move(best.genome), converged_epoch, total_epochs, std::move(history)};
    }

    /**
     * @brief Convenience wrapper for discrete integer-vector genomes in [min_val, max_val].
     */
    template <typename EvalOrigFn, typename EvalHelpFn>
    static OptimizationResult<std::vector<int>, double> solve_discrete(int dimension,
                                                                       int min_val,
                                                                       int max_val,
                                                                       EvalOrigFn &&evaluate_original,
                                                                       EvalHelpFn &&evaluate_helper,
                                                                       const COEASConfig &config = {}) {
        detail::require(dimension > 0, "COEAS::solve_discrete: dimension must be > 0");
        detail::require(min_val <= max_val, "COEAS::solve_discrete: min_val must be <= max_val");

        auto init_fn = [&](std::mt19937 &rng) {
            return detail::random_discrete(dimension, min_val, max_val, rng);
        };

        auto distance_fn = [](const std::vector<int> &a, const std::vector<int> &b) {
            return detail::normalized_hamming_distance(a, b);
        };

        auto crossover_fn = [&](const std::vector<int> &a,
                                const std::vector<int> &b,
                                std::mt19937 &rng) {
            std::vector<int> child = a;
            std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
            for (int i = 0; i < dimension; ++i) {
                if (unit_dist(rng) < 0.5) {
                    child[i] = b[i];
                }
            }
            return child;
        };

        auto mutate_fn = [&](const std::vector<int> &g, std::mt19937 &rng) {
            return detail::mutate_discrete(g, min_val, max_val, rng);
        };

        return solve<std::vector<int>>(init_fn,
                                     std::forward<EvalOrigFn>(evaluate_original),
                                     std::forward<EvalHelpFn>(evaluate_helper),
                                     distance_fn,
                                     crossover_fn,
                                     mutate_fn,
                                     config);
    }

    /**
     * @brief Convenience wrapper for permutation genomes over {0, ..., n - 1}.
     */
    template <typename EvalOrigFn, typename EvalHelpFn>
    static OptimizationResult<std::vector<int>, double> solve_permutation(
        int n,
        EvalOrigFn &&evaluate_original,
        EvalHelpFn &&evaluate_helper,
        const COEASConfig &config = {}) {
        detail::require(n > 1, "COEAS::solve_permutation: n must be > 1");

        auto init_fn = [n](std::mt19937 &rng) { return detail::random_permutation(n, rng); };

        auto distance_fn = [](const std::vector<int> &a, const std::vector<int> &b) {
            return detail::normalized_hamming_distance(a, b);
        };

        auto crossover_fn = [](const std::vector<int> &a,
                               const std::vector<int> &b,
                               std::mt19937 &rng) {
            return detail::order_crossover(a, b, rng);
        };

        auto mutate_fn = [](const std::vector<int> &perm, std::mt19937 &rng) {
            return detail::mutate_permutation(perm, rng);
        };

        return solve<std::vector<int>>(init_fn,
                                     std::forward<EvalOrigFn>(evaluate_original),
                                     std::forward<EvalHelpFn>(evaluate_helper),
                                     distance_fn,
                                     crossover_fn,
                                     mutate_fn,
                                     config);
    }
};

} // namespace gene_gym
