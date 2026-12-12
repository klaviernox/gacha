#pragma once

#include "../utilities/bounds.hpp"
#include "../utilities/pareto.hpp"
#include "ga.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace gene_gym {

struct NSGA2Config {
    int population_size = 100;
    int max_epochs = 250;
    double crossover_rate = 0.9;
    /// Per-genome mutation trigger rate (generic) or per-variable probability when > 0
    /// in continuous mode (<= 0 defaults to 1.0 / dimension).
    double mutation_rate = 0.0;
    double eta_c = 20.0; // SBX distribution index (continuous)
    double eta_m = 20.0; // Polynomial mutation index (continuous)
    ContinuousBounds bounds{};
    bool record_history = false;
    std::uint32_t seed = std::random_device{}();
};

template <typename Genome>
struct NSGA2Solution {
    Genome genome;
    pareto::CostVector objectives;
    double crowding_distance = 0.0;
};

template <typename Genome>
struct NSGA2Result {
    std::vector<NSGA2Solution<Genome>> pareto_front;
    int total_epochs = 0;
    std::vector<std::vector<pareto::CostVector>> history{};
};

namespace detail {

template <typename Genome>
struct NSGA2Individual {
    Genome genome;
    pareto::CostVector objectives;
    int rank = 0;
    double crowding = 0.0;
};

template <typename Genome>
void assign_crowding_distance(std::vector<NSGA2Individual<Genome>> &pop,
                              const std::vector<int> &front) {
    const int l = static_cast<int>(front.size());
    if (l == 0) {
        return;
    }
    for (int idx : front) {
        pop[idx].crowding = 0.0;
    }
    if (l <= 2) {
        for (int idx : front) {
            pop[idx].crowding = std::numeric_limits<double>::infinity();
        }
        return;
    }

    const std::size_t num_obj = pop[front.front()].objectives.size();
    std::vector<int> sorted = front;

    for (std::size_t m = 0; m < num_obj; ++m) {
        std::sort(sorted.begin(), sorted.end(), [&](int a, int b) {
            return pop[a].objectives[m] < pop[b].objectives[m];
        });

        pop[sorted.front()].crowding = std::numeric_limits<double>::infinity();
        pop[sorted.back()].crowding = std::numeric_limits<double>::infinity();

        const double obj_min = pop[sorted.front()].objectives[m];
        const double obj_max = pop[sorted.back()].objectives[m];
        const double span = obj_max - obj_min;
        if (span <= 1e-12) {
            continue;
        }

        for (int k = 1; k < l - 1; ++k) {
            if (std::isfinite(pop[sorted[k]].crowding)) {
                pop[sorted[k]].crowding +=
                    (pop[sorted[k + 1]].objectives[m] - pop[sorted[k - 1]].objectives[m]) / span;
            }
        }
    }
}

template <typename Genome>
std::vector<std::vector<int>> fast_nondominated_sort(std::vector<NSGA2Individual<Genome>> &pop) {
    const int n = static_cast<int>(pop.size());
    std::vector<std::vector<int>> dominated_list(n);
    std::vector<int> dom_count(n, 0);
    std::vector<std::vector<int>> fronts;
    fronts.emplace_back();

    for (int p = 0; p < n; ++p) {
        for (int q = 0; q < n; ++q) {
            if (p == q) {
                continue;
            }
            if (pareto::strictly_dominates(pop[p].objectives, pop[q].objectives)) {
                dominated_list[p].push_back(q);
            } else if (pareto::strictly_dominates(pop[q].objectives, pop[p].objectives)) {
                ++dom_count[p];
            }
        }
        if (dom_count[p] == 0) {
            pop[p].rank = 0;
            fronts[0].push_back(p);
        }
    }

    int front_idx = 0;
    while (front_idx < static_cast<int>(fronts.size()) && !fronts[front_idx].empty()) {
        std::vector<int> next_front;
        for (int p : fronts[front_idx]) {
            for (int q : dominated_list[p]) {
                --dom_count[q];
                if (dom_count[q] == 0) {
                    pop[q].rank = front_idx + 1;
                    next_front.push_back(q);
                }
            }
        }
        if (!next_front.empty()) {
            fronts.push_back(std::move(next_front));
        }
        ++front_idx;
    }

    return fronts;
}

template <typename Genome>
bool crowded_less(const NSGA2Individual<Genome> &a, const NSGA2Individual<Genome> &b) noexcept {
    return (a.rank < b.rank) || (a.rank == b.rank && a.crowding > b.crowding);
}

inline std::vector<double> sbx_crossover(const std::vector<double> &p1,
                                         const std::vector<double> &p2,
                                         double low,
                                         double high,
                                         double eta_c,
                                         std::mt19937 &rng) {
    const std::size_t dim = p1.size();
    std::vector<double> child(dim);
    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

    for (std::size_t i = 0; i < dim; ++i) {
        if (unit_dist(rng) > 0.5 || std::fabs(p1[i] - p2[i]) <= 1e-14) {
            child[i] = (unit_dist(rng) < 0.5) ? p1[i] : p2[i];
            continue;
        }

        const double y1 = std::min(p1[i], p2[i]);
        const double y2 = std::max(p1[i], p2[i]);
        const double delta = y2 - y1;
        const double u = std::clamp(unit_dist(rng), 1e-12, 1.0 - 1e-12);
        const double inv_exp = 1.0 / (eta_c + 1.0);

        auto sample_beta_q = [&](double beta) {
            const double alpha = 2.0 - std::pow(beta, -(eta_c + 1.0));
            const double thresh = 1.0 / alpha;
            if (u <= thresh) {
                return std::pow(u * alpha, inv_exp);
            }
            return std::pow(1.0 / std::max(1e-12, 2.0 - u * alpha), inv_exp);
        };

        const double beta1 = 1.0 + (2.0 * (y1 - low) / delta);
        const double beta2 = 1.0 + (2.0 * (high - y2) / delta);
        const double c1 = std::clamp(0.5 * ((y1 + y2) - sample_beta_q(beta1) * delta), low, high);
        const double c2 = std::clamp(0.5 * ((y1 + y2) + sample_beta_q(beta2) * delta), low, high);
        child[i] = (unit_dist(rng) < 0.5) ? c1 : c2;
    }
    return child;
}

inline std::vector<double> polynomial_mutation(const std::vector<double> &parent,
                                               double low,
                                               double high,
                                               double prob_per_var,
                                               double eta_m,
                                               std::mt19937 &rng) {
    const std::size_t dim = parent.size();
    std::vector<double> child = parent;
    const double span = high - low;
    if (span <= 0.0) {
        return child;
    }

    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
    const double mut_pow = 1.0 / (eta_m + 1.0);

    for (std::size_t i = 0; i < dim; ++i) {
        if (unit_dist(rng) >= prob_per_var) {
            continue;
        }
        const double y = std::clamp(child[i], low, high);
        const double delta1 = (y - low) / span;
        const double delta2 = (high - y) / span;
        const double u = unit_dist(rng);

        double delta_q = 0.0;
        if (u <= 0.5) {
            const double xy = 1.0 - delta1;
            const double val = 2.0 * u + (1.0 - 2.0 * u) * std::pow(xy, eta_m + 1.0);
            delta_q = std::pow(std::max(0.0, val), mut_pow) - 1.0;
        } else {
            const double xy = 1.0 - delta2;
            const double val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * std::pow(xy, eta_m + 1.0);
            delta_q = 1.0 - std::pow(std::max(0.0, val), mut_pow);
        }
        child[i] = std::clamp(y + delta_q * span, low, high);
    }
    return child;
}

} // namespace detail

/**
 * @brief Non-dominated Sorting Genetic Algorithm II (NSGA-II) for multi-objective minimization.
 */
class NSGA2 {
  public:
    template <typename Genome,
              typename InitFn,
              typename EvalFn,
              typename CrossoverFn,
              typename MutateFn>
    static NSGA2Result<Genome> solve(InitFn &&init_genome,
                                     EvalFn &&evaluate_objectives,
                                     CrossoverFn &&crossover,
                                     MutateFn &&mutate,
                                     const NSGA2Config &config = {},
                                     bool continuous_per_var_mutation = false) {
        assert(config.population_size >= 4);
        assert(config.max_epochs > 0);

        using Individual = detail::NSGA2Individual<Genome>;
        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
        std::uniform_int_distribution<int> pop_dist(0, config.population_size - 1);

        std::vector<Individual> population;
        population.reserve(config.population_size);
        for (int i = 0; i < config.population_size; ++i) {
            Genome g = init_genome(rng);
            pareto::CostVector obj = evaluate_objectives(g);
            assert(!obj.empty());
            population.push_back(Individual{std::move(g), std::move(obj), 0, 0.0});
        }

        auto assign_ranks_and_crowding = [&](std::vector<Individual> &pop) {
            auto fronts = detail::fast_nondominated_sort(pop);
            for (const auto &front : fronts) {
                detail::assign_crowding_distance(pop, front);
            }
            return fronts;
        };

        assign_ranks_and_crowding(population);

        const double mut_trigger =
            continuous_per_var_mutation
                ? 1.0
                : (config.mutation_rate > 0.0 ? config.mutation_rate : 0.2);

        std::vector<std::vector<pareto::CostVector>> history;
        if (config.record_history) {
            history.reserve(config.max_epochs);
        }

        for (int epoch = 1; epoch <= config.max_epochs; ++epoch) {
            std::vector<Individual> combined;
            combined.reserve(static_cast<std::size_t>(config.population_size) * 2);
            for (auto &ind : population) {
                combined.push_back(ind);
            }

            // Generate N offspring via binary crowded-tournament selection
            for (int i = 0; i < config.population_size; ++i) {
                const int a1 = pop_dist(rng);
                const int b1 = pop_dist(rng);
                const int p1 = detail::crowded_less(population[a1], population[b1]) ? a1 : b1;

                const int a2 = pop_dist(rng);
                const int b2 = pop_dist(rng);
                const int p2 = detail::crowded_less(population[a2], population[b2]) ? a2 : b2;

                Genome child = (unit_dist(rng) < config.crossover_rate)
                                   ? crossover(population[p1].genome, population[p2].genome, rng)
                                   : population[p1].genome;
                if (unit_dist(rng) < mut_trigger) {
                    child = mutate(child, rng);
                }
                pareto::CostVector obj = evaluate_objectives(child);
                combined.push_back(Individual{std::move(child), std::move(obj), 0, 0.0});
            }

            // Fast non-dominated sorting on R_t = P_t U Q_t -> select next N survivors
            auto fronts = detail::fast_nondominated_sort(combined);
            std::vector<Individual> next_pop;
            next_pop.reserve(config.population_size);

            for (auto &front : fronts) {
                detail::assign_crowding_distance(combined, front);
                if (static_cast<int>(next_pop.size() + front.size()) <= config.population_size) {
                    for (int idx : front) {
                        next_pop.push_back(std::move(combined[idx]));
                    }
                } else {
                    std::sort(front.begin(), front.end(), [&](int lhs, int rhs) {
                        return combined[lhs].crowding > combined[rhs].crowding;
                    });
                    const int need = config.population_size - static_cast<int>(next_pop.size());
                    for (int k = 0; k < need; ++k) {
                        next_pop.push_back(std::move(combined[front[k]]));
                    }
                    break;
                }
            }

            population = std::move(next_pop);

            if (config.record_history) {
                std::vector<pareto::CostVector> snapshot;
                for (const auto &ind : population) {
                    if (ind.rank == 0) {
                        snapshot.push_back(ind.objectives);
                    }
                }
                std::sort(snapshot.begin(), snapshot.end(), pareto::LexCostLess{});
                history.push_back(std::move(snapshot));
            }
        }

        // Finalize rank-0 Pareto front ordered lexicographically
        assign_ranks_and_crowding(population);
        std::vector<NSGA2Solution<Genome>> front;
        for (const auto &ind : population) {
            if (ind.rank == 0) {
                front.push_back(NSGA2Solution<Genome>{ind.genome, ind.objectives, ind.crowding});
            }
        }
        std::sort(front.begin(),
                  front.end(),
                  [](const NSGA2Solution<Genome> &a, const NSGA2Solution<Genome> &b) {
                      return pareto::LexCostLess{}(a.objectives, b.objectives);
                  });

        return NSGA2Result<Genome>{std::move(front), config.max_epochs, std::move(history)};
    }

    /**
     * @brief Real-coded NSGA-II using SBX crossover and polynomial mutation in [low, high]^dim.
     */
    template <typename EvalFn>
    static NSGA2Result<std::vector<double>> solve_continuous(int dimension,
                                                             double low,
                                                             double high,
                                                             EvalFn &&evaluate_objectives,
                                                             const NSGA2Config &config = {}) {
        assert(dimension > 0);
        assert(low < high);

        const ContinuousBounds eff_bounds =
            (config.bounds.mode == BoundaryMode::Unconstrained)
                ? ContinuousBounds::clamp(low, high)
                : config.bounds;
        const double mut_prob =
            (config.mutation_rate > 0.0) ? config.mutation_rate : 1.0 / static_cast<double>(dimension);

        auto init_fn = [&](std::mt19937 &rng) {
            std::uniform_real_distribution<double> dist(low, high);
            std::vector<double> x(dimension);
            for (double &v : x) {
                v = dist(rng);
            }
            apply_bounds(x, eff_bounds);
            return x;
        };

        auto crossover_fn = [&](const std::vector<double> &a,
                                const std::vector<double> &b,
                                std::mt19937 &rng) {
            auto child = detail::sbx_crossover(a, b, low, high, config.eta_c, rng);
            apply_bounds(child, eff_bounds);
            return child;
        };

        auto mutate_fn = [&](const std::vector<double> &x, std::mt19937 &rng) {
            auto child =
                detail::polynomial_mutation(x, low, high, mut_prob, config.eta_m, rng);
            apply_bounds(child, eff_bounds);
            return child;
        };

        return solve<std::vector<double>>(
            init_fn, std::forward<EvalFn>(evaluate_objectives), crossover_fn, mutate_fn, config, true);
    }

    /**
     * @brief Multi-objective permutation NSGA-II over {0, ..., n - 1} using OX1 + swap/2-opt.
     */
    template <typename EvalFn>
    static NSGA2Result<std::vector<int>> solve_permutation(int n,
                                                           EvalFn &&evaluate_objectives,
                                                           const NSGA2Config &config = {}) {
        assert(n > 1);

        auto init_fn = [n](std::mt19937 &rng) { return detail::random_permutation(n, rng); };

        auto crossover_fn = [](const std::vector<int> &a,
                               const std::vector<int> &b,
                               std::mt19937 &rng) {
            return detail::order_crossover(a, b, rng);
        };

        auto mutate_fn = [](const std::vector<int> &perm, std::mt19937 &rng) {
            return detail::mutate_permutation(perm, rng);
        };

        return solve<std::vector<int>>(
            init_fn, std::forward<EvalFn>(evaluate_objectives), crossover_fn, mutate_fn, config, false);
    }

    /**
     * @brief Multi-objective discrete integer-vector NSGA-II over [min_val, max_val]^dim.
     */
    template <typename EvalFn>
    static NSGA2Result<std::vector<int>> solve_discrete(int dimension,
                                                        int min_val,
                                                        int max_val,
                                                        EvalFn &&evaluate_objectives,
                                                        const NSGA2Config &config = {}) {
        assert(dimension > 0);
        assert(min_val <= max_val);

        auto init_fn = [dimension, min_val, max_val](std::mt19937 &rng) {
            return detail::random_discrete(dimension, min_val, max_val, rng);
        };

        auto crossover_fn = [](const std::vector<int> &a,
                               const std::vector<int> &b,
                               std::mt19937 &rng) {
            return detail::discrete_single_point_crossover(a, b, rng);
        };

        auto mutate_fn = [min_val, max_val](const std::vector<int> &g, std::mt19937 &rng) {
            return detail::mutate_discrete(g, min_val, max_val, rng);
        };

        return solve<std::vector<int>>(
            init_fn, std::forward<EvalFn>(evaluate_objectives), crossover_fn, mutate_fn, config, false);
    }
};

} // namespace gene_gym
