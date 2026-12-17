#pragma once

#include "../../core/concepts.hpp"
#include "../../core/observer.hpp"
#include "../../core/result.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/discrete.hpp"
#include "../../encoding/permutation.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace gacha {

struct COEASConfig : RunOptions {
    int population_size = 60;
    int elite_archive_size = 6;
    double crossover_rate = 0.85;
    double mutation_rate = 0.2;
    int replacement_trials = 5;

    COEASConfig() noexcept {
        max_epochs = 200;
        patience = 20;
    }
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
    selected.reserve(static_cast<std::size_t>(count));

    double sum = 0.0;
    for (double w : weights) {
        if (w > 0.0) {
            sum += w;
        }
    }

    if (sum <= 0.0) {
        std::uniform_int_distribution<int> uni(0, n - 1);
        for (int i = 0; i < count; ++i) {
            selected.push_back(pool[static_cast<std::size_t>(uni(rng))]);
        }
        return selected;
    }

    std::uniform_real_distribution<double> unit_dist(0.0, sum);
    for (int i = 0; i < count; ++i) {
        const double r = unit_dist(rng);
        double acc = 0.0;
        int chosen = n - 1;
        for (int j = 0; j < n; ++j) {
            if (weights[static_cast<std::size_t>(j)] > 0.0) {
                acc += weights[static_cast<std::size_t>(j)];
                if (acc >= r) {
                    chosen = j;
                    break;
                }
            }
        }
        selected.push_back(pool[static_cast<std::size_t>(chosen)]);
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
    result.reserve(static_cast<std::size_t>(target_size));

    while (static_cast<int>(result.size()) < target_size) {
        const int x_idx = idx_dist(rng);
        const auto &x = pool[static_cast<std::size_t>(x_idx)];

        int nearest_idx = -1;
        double min_dist = std::numeric_limits<double>::max();
        for (int i = 0; i < n; ++i) {
            if (i == x_idx) {
                continue;
            }
            const double d = distance_fn(x.genome, pool[static_cast<std::size_t>(i)].genome);
            if (d > 0.0 && d < min_dist) {
                min_dist = d;
                nearest_idx = i;
            }
        }

        if (nearest_idx == -1) {
            result.push_back(x);
            continue;
        }

        const auto &y = pool[static_cast<std::size_t>(nearest_idx)];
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
    offspring.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        Genome child = parents[static_cast<std::size_t>(i)].genome;
        if (n > 1 && unit_dist(rng) < crossover_rate) {
            int mate = idx_dist(rng);
            if (mate == i) {
                mate = (i + 1) % n;
            }
            child = crossover(child, parents[static_cast<std::size_t>(mate)].genome, rng);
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
    std::vector<double> quality(static_cast<std::size_t>(n), 0.0);

    for (int i = 0; i < n; ++i) {
        double q = candidates[static_cast<std::size_t>(i)].fitness;
        if (best_fitness > candidates[static_cast<std::size_t>(i)].fitness) {
            for (int j = 0; j < n; ++j) {
                if (candidates[static_cast<std::size_t>(j)].fitness >
                    candidates[static_cast<std::size_t>(i)].fitness) {
                    q = std::min(q, candidates[static_cast<std::size_t>(j)].fitness * 0.5);
                }
            }
        }
        quality[static_cast<std::size_t>(i)] = std::max(0.0, q);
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
                selected.push_back(candidates[static_cast<std::size_t>(uni(rng))]);
            }
        }
        return selected;
    }

    const std::size_t n = better_or_equal.size();
    std::vector<double> dist_mat(n * n, 0.0);
    std::vector<double> dist_sum(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const double d = distance_fn(better_or_equal[i].genome, better_or_equal[j].genome);
            dist_mat[i * n + j] = d;
            dist_mat[j * n + i] = d;
            dist_sum[i] += d;
            dist_sum[j] += d;
        }
    }

    std::vector<bool> alive(n, true);
    std::size_t alive_count = n;
    const std::size_t target = static_cast<std::size_t>(target_size);
    while (alive_count > target) {
        std::size_t most_crowded_idx = n;
        double min_total_dist = std::numeric_limits<double>::max();
        for (std::size_t i = 0; i < n; ++i) {
            if (!alive[i]) {
                continue;
            }
            if (most_crowded_idx == n || dist_sum[i] < min_total_dist) {
                min_total_dist = dist_sum[i];
                most_crowded_idx = i;
            }
        }
        alive[most_crowded_idx] = false;
        --alive_count;
        const std::size_t row_off = most_crowded_idx * n;
        for (std::size_t j = 0; j < n; ++j) {
            if (alive[j]) {
                dist_sum[j] -= dist_mat[row_off + j];
            }
        }
    }

    std::vector<COEASIndividual<Genome>> pruned;
    pruned.reserve(target);
    for (std::size_t i = 0; i < n; ++i) {
        if (alive[i]) {
            pruned.push_back(std::move(better_or_equal[i]));
        }
    }
    return pruned;
}

} // namespace detail

/**
 * @brief Dual-Population Cooperative Evolutionary Algorithm (COEAS).
 *
 * Maintains a main population P_C evaluated on the strict/original objective,
 * an auxiliary population P_D evaluated on a relaxed helper objective, and an
 * elite archive EA with cross-population knowledge transfer.
 *
 * Both evaluate_original and evaluate_helper must return non-negative scalar
 * fitness values where larger is better (used directly by roulette selection).
 */
class COEAS {
  public:
    template <typename Genome,
              typename InitFn,
              typename EvalOrigFn,
              typename EvalHelpFn,
              typename DistFn,
              typename CrossoverFn,
              typename MutateFn,
              typename ObserverFn = NoopObserver>
        requires concepts::RngInitializer<InitFn, Genome> &&
                 concepts::Evaluator<EvalOrigFn, Genome> &&
                 concepts::Evaluator<EvalHelpFn, Genome> &&
                 concepts::DistanceMetric<DistFn, Genome> &&
                 concepts::CrossoverOperator<CrossoverFn, Genome> &&
                 concepts::MutationOperator<MutateFn, Genome> &&
                 concepts::EpochObserver<ObserverFn, EpochSnapshot<Genome, double>>
    static OptimizationResult<Genome, double> solve(InitFn &&init_genome,
                                                    EvalOrigFn &&evaluate_original,
                                                    EvalHelpFn &&evaluate_helper,
                                                    DistFn &&distance_fn,
                                                    CrossoverFn &&crossover,
                                                    MutateFn &&mutate,
                                                    const COEASConfig &config = {},
                                                    ObserverFn &&observer = {}) {
        detail::require(config.population_size >= 4, "COEAS::solve: population_size must be >= 4");
        detail::require(config.elite_archive_size >= 1,
                        "COEAS::solve: elite_archive_size must be >= 1");

        using Individual = detail::COEASIndividual<Genome>;
        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        std::vector<Individual> pop_c;
        std::vector<Individual> pop_d;
        pop_c.reserve(static_cast<std::size_t>(config.population_size));
        pop_d.reserve(static_cast<std::size_t>(config.population_size));

        for (int i = 0; i < config.population_size; ++i) {
            if (i > 0 && tracker.budget_exhausted()) {
                break;
            }
            Genome gc = init_genome(rng);
            const double fc = static_cast<double>(tracker.evaluate(evaluate_original, gc));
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
        archive.reserve(static_cast<std::size_t>(config.elite_archive_size));
        for (int i = 0;
             i < std::min(config.elite_archive_size, static_cast<int>(pop_c.size())); ++i) {
            archive.push_back(pop_c[static_cast<std::size_t>(i)]);
        }

        Individual best = archive.front();
        int total_epochs = 0;
        std::vector<double> history;
        std::vector<std::size_t> history_evals;
        if (config.record_history && config.max_epochs > 0) {
            history.reserve(static_cast<std::size_t>(config.max_epochs));
            history_evals.reserve(static_cast<std::size_t>(config.max_epochs));
        }

        std::vector<Genome> observer_agents;
        if constexpr (!is_noop_observer_v<ObserverFn>) {
            observer_agents.resize(pop_c.size());
        }

        const int half_pop = std::max(2, config.population_size / 2);

        for (int epoch = 1; !tracker.epoch_limit_reached(epoch - 1); ++epoch) {
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            total_epochs = epoch;
            const double prev_best = best.fitness;

            std::vector<Individual> archive_sample = archive;
            std::ranges::shuffle(archive_sample, rng);
            const int sample_count = std::max(1, static_cast<int>(archive_sample.size()) / 2);

            std::vector<Individual> pool_c0 = pop_c;
            pool_c0.insert(pool_c0.end(), archive_sample.begin(),
                           archive_sample.begin() + sample_count);

            auto parents_c = detail::mating_selection(pool_c0, half_pop, distance_fn, rng);
            auto parents_d = detail::mating_selection(pop_d, half_pop, distance_fn, rng);

            auto off_c = detail::generate_offspring(
                parents_c, config.crossover_rate, config.mutation_rate, crossover, mutate, rng);
            auto off_d = detail::generate_offspring(
                parents_d, config.crossover_rate, config.mutation_rate, crossover, mutate, rng);

            std::size_t evaluated_c = 0;
            for (auto &ind : off_c) {
                if (tracker.budget_exhausted()) {
                    break;
                }
                ind.fitness = static_cast<double>(tracker.evaluate(evaluate_original, ind.genome));
                ++evaluated_c;
            }
            off_c.resize(evaluated_c);
            for (auto &ind : off_d) {
                ind.fitness = static_cast<double>(evaluate_helper(ind.genome));
            }

            std::vector<Individual> merged_c = pop_c;
            merged_c.insert(merged_c.end(), off_c.begin(), off_c.end());
            double merged_c_best = best.fitness;
            for (const auto &ind : merged_c) {
                merged_c_best = std::max(merged_c_best, ind.fitness);
            }
            pop_c = detail::competitive_select_original(
                merged_c, merged_c_best, static_cast<int>(pop_c.size()), rng);

            const auto best_c_it = std::max_element(
                pop_c.begin(), pop_c.end(), [](const Individual &a, const Individual &b) {
                    return a.fitness < b.fitness;
                });
            const double main_best_helper_fit =
                static_cast<double>(evaluate_helper(best_c_it->genome));

            std::vector<Individual> merged_d = pop_d;
            merged_d.insert(merged_d.end(), off_d.begin(), off_d.end());
            pop_d = detail::competitive_select_helper(
                merged_d, main_best_helper_fit, static_cast<int>(pop_d.size()), distance_fn, rng);

            auto insert_archive = [&](const Individual &cand) {
                if constexpr (std::equality_comparable<Genome>) {
                    for (auto &existing : archive) {
                        if (existing.genome == cand.genome) {
                            if (cand.fitness > existing.fitness) {
                                existing.fitness = cand.fitness;
                            }
                            return;
                        }
                    }
                }
                archive.push_back(cand);
            };

            const double archive_floor = archive.back().fitness;
            for (const auto &ind : pop_c) {
                if (ind.fitness > archive_floor) {
                    insert_archive(ind);
                }
                if (ind.fitness > best.fitness) {
                    best = ind;
                }
            }
            sort_desc(archive);
            if (static_cast<int>(archive.size()) > config.elite_archive_size) {
                archive.resize(static_cast<std::size_t>(config.elite_archive_size));
            }

            // Replacement Operation (RO): cross-population knowledge transfer
            bool ro_improved = false;
            for (int trial = 0; trial < config.replacement_trials && !tracker.budget_exhausted();
                 ++trial) {
                auto worst_c_it = std::min_element(
                    pop_c.begin(), pop_c.end(), [](const Individual &a, const Individual &b) {
                        return a.fitness < b.fitness;
                    });
                auto worst_d_it = std::min_element(
                    pop_d.begin(), pop_d.end(), [](const Individual &a, const Individual &b) {
                        return a.fitness < b.fitness;
                    });

                std::uniform_int_distribution<int> ea_dist(0, static_cast<int>(archive.size()) - 1);
                Genome candidate_genome = mutate(archive[static_cast<std::size_t>(ea_dist(rng))].genome, rng);
                const double cand_orig_fit =
                    static_cast<double>(tracker.evaluate(evaluate_original, candidate_genome));
                const double cand_help_fit = static_cast<double>(evaluate_helper(candidate_genome));

                if (cand_orig_fit > best.fitness) {
                    best = Individual{candidate_genome, cand_orig_fit};
                    insert_archive(best);
                    sort_desc(archive);
                    if (static_cast<int>(archive.size()) > config.elite_archive_size) {
                        archive.resize(static_cast<std::size_t>(config.elite_archive_size));
                    }
                    ro_improved = true;
                }

                if (cand_orig_fit > worst_c_it->fitness) {
                    *worst_c_it = Individual{candidate_genome, cand_orig_fit};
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

                if (ro_improved) {
                    break;
                }
            }

            if (!tracker.budget_exhausted()) {
                const auto best_d_it = std::max_element(
                    pop_d.begin(), pop_d.end(), [](const Individual &a, const Individual &b) {
                        return a.fitness < b.fitness;
                    });
                const double d_orig_fit =
                    static_cast<double>(tracker.evaluate(evaluate_original, best_d_it->genome));
                if (d_orig_fit > best.fitness) {
                    best = Individual{best_d_it->genome, d_orig_fit};
                    archive.push_back(best);
                    sort_desc(archive);
                    if (static_cast<int>(archive.size()) > config.elite_archive_size) {
                        archive.resize(static_cast<std::size_t>(config.elite_archive_size));
                    }
                }
            }

            if (config.record_history) {
                history.push_back(best.fitness);
                history_evals.push_back(tracker.eval_count());
            }
            if constexpr (!is_noop_observer_v<ObserverFn>) {
                observer_agents.resize(pop_c.size());
                for (std::size_t i = 0; i < pop_c.size(); ++i) {
                    observer_agents[i] = pop_c[i].genome;
                }
                observer(EpochSnapshot<Genome, double>{
                    epoch, tracker.eval_count(), best.fitness, best.genome, observer_agents});
            }

            if (tracker.update_epoch(epoch, best.fitness, prev_best, concepts::GreaterComparator{})) {
                break;
            }
        }

        return OptimizationResult<Genome, double>{best.fitness,
                                                  std::move(best.genome),
                                                  tracker.converged_step(),
                                                  total_epochs,
                                                  tracker.eval_count(),
                                                  tracker.elapsed_ms(),
                                                  tracker.stop_reason(),
                                                  std::move(history),
                                                  std::move(history_evals)};
    }

    template <typename EvalOrigFn, typename EvalHelpFn, typename ObserverFn = NoopObserver>
        requires concepts::Evaluator<EvalOrigFn, std::vector<int>> &&
                 concepts::Evaluator<EvalHelpFn, std::vector<int>> &&
                 concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<int>, double>>
    static OptimizationResult<std::vector<int>, double> solve_discrete(
        int dimension,
        int min_val,
        int max_val,
        EvalOrigFn &&evaluate_original,
        EvalHelpFn &&evaluate_helper,
        const COEASConfig &config = {},
        ObserverFn &&observer = {}) {
        const encoding::DiscreteSpace space{dimension, min_val, max_val};
        space.validate();

        auto init_fn = [dimension, min_val, max_val](std::mt19937 &rng) {
            return encoding::random_discrete(dimension, min_val, max_val, rng);
        };
        auto distance_fn = [](const std::vector<int> &a, const std::vector<int> &b) {
            return encoding::normalized_hamming_distance(a, b);
        };
        auto crossover_fn = [](const std::vector<int> &a,
                               const std::vector<int> &b,
                               std::mt19937 &rng) {
            return encoding::discrete_uniform_crossover(a, b, rng);
        };
        auto mutate_fn = [min_val, max_val](const std::vector<int> &g, std::mt19937 &rng) {
            return encoding::mutate_discrete(g, min_val, max_val, rng);
        };

        return solve<std::vector<int>>(init_fn,
                                       std::forward<EvalOrigFn>(evaluate_original),
                                       std::forward<EvalHelpFn>(evaluate_helper),
                                       distance_fn,
                                       crossover_fn,
                                       mutate_fn,
                                       config,
                                       std::forward<ObserverFn>(observer));
    }

    template <typename EvalOrigFn, typename EvalHelpFn, typename ObserverFn = NoopObserver>
        requires concepts::Evaluator<EvalOrigFn, std::vector<int>> &&
                 concepts::Evaluator<EvalHelpFn, std::vector<int>> &&
                 concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<int>, double>>
    static OptimizationResult<std::vector<int>, double> solve_permutation(
        int n,
        EvalOrigFn &&evaluate_original,
        EvalHelpFn &&evaluate_helper,
        const COEASConfig &config = {},
        ObserverFn &&observer = {}) {
        const encoding::PermutationSpace space{n};
        space.validate();

        auto init_fn = [n](std::mt19937 &rng) { return encoding::random_permutation(n, rng); };
        auto distance_fn = [](const std::vector<int> &a, const std::vector<int> &b) {
            return encoding::normalized_hamming_distance(a, b);
        };
        auto crossover_fn = [](const std::vector<int> &a,
                               const std::vector<int> &b,
                               std::mt19937 &rng) {
            return encoding::order_crossover(a, b, rng);
        };
        auto mutate_fn = [](const std::vector<int> &perm, std::mt19937 &rng) {
            return encoding::mutate_permutation(perm, rng);
        };

        return solve<std::vector<int>>(init_fn,
                                       std::forward<EvalOrigFn>(evaluate_original),
                                       std::forward<EvalHelpFn>(evaluate_helper),
                                       distance_fn,
                                       crossover_fn,
                                       mutate_fn,
                                       config,
                                       std::forward<ObserverFn>(observer));
    }
};

} // namespace gacha
