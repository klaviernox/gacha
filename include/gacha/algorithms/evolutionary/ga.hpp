#pragma once

#include "../../core/batch_eval.hpp"
#include "../../core/bounds.hpp"
#include "../../core/concepts.hpp"
#include "../../core/observer.hpp"
#include "../../core/result.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/continuous.hpp"
#include "../../encoding/discrete.hpp"
#include "../../encoding/mixed.hpp"
#include "../../encoding/permutation.hpp"

#include <algorithm>
#include <cstddef>
#include <random>
#include <utility>
#include <vector>

namespace gacha {

struct GAConfig : RunOptions {
    int population_size = 60;
    double crossover_rate = 0.9;
    double mutation_rate = 0.2;
    double per_var_mutation_rate = 0.0; // Continuous polynomial mutation prob/var (<= 0 -> 1/dim)
    double eta_c = 20.0;                // SBX distribution index (continuous mode)
    double eta_m = 20.0;                // Polynomial mutation index (continuous mode)
    ContinuousBounds bounds{};

    GAConfig() noexcept {
        max_epochs = 500;
        patience = 20;
    }
};

/**
 * @brief Generic (mu + lambda) Elitist Genetic Algorithm solver.
 */
class GeneticAlgorithm {
  public:
    template <typename Genome,
              typename InitFn,
              typename EvalFn,
              typename BetterFn = concepts::LessComparator,
              typename CrossoverFn,
              typename MutateFn,
              typename ObserverFn = NoopObserver>
        requires concepts::RngInitializer<InitFn, Genome> &&
                 concepts::AnyScoreComparator<BetterFn, EvalFn, Genome> &&
                 concepts::CrossoverOperator<CrossoverFn, Genome> &&
                 concepts::MutationOperator<MutateFn, Genome> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<Genome, concepts::AnyEvaluatedScore<EvalFn, Genome>>>
    static auto solve(InitFn &&init_genome,
                      EvalFn &&evaluate,
                      BetterFn &&is_better,
                      CrossoverFn &&crossover,
                      MutateFn &&mutate,
                      const GAConfig &config = {},
                      ObserverFn &&observer = {}) {
        detail::require(config.population_size > 1,
                        "GeneticAlgorithm::solve: population_size must be > 1");
        detail::require(config.crossover_rate >= 0.0 && config.crossover_rate <= 1.0,
                        "GeneticAlgorithm::solve: crossover_rate must be in [0, 1]");
        detail::require(config.mutation_rate >= 0.0 && config.mutation_rate <= 1.0,
                        "GeneticAlgorithm::solve: mutation_rate must be in [0, 1]");
        detail::require(config.eta_c >= 0.0 && config.eta_m >= 0.0,
                        "GeneticAlgorithm::solve: eta_c and eta_m must be >= 0");

        using Score = concepts::AnyEvaluatedScore<EvalFn, Genome>;
        struct Individual {
            Genome genome;
            Score score;
        };

        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
        std::uniform_int_distribution<int> pop_dist(0, config.population_size - 1);

        std::vector<Individual> population;
        population.reserve(static_cast<std::size_t>(config.population_size));
        {
            std::vector<Genome> init_genomes;
            init_genomes.reserve(static_cast<std::size_t>(config.population_size));
            for (int i = 0; i < config.population_size; ++i) {
                if (config.max_evals > 0 && static_cast<std::size_t>(i) >= config.max_evals) {
                    break;
                }
                init_genomes.push_back(init_genome(rng));
            }
            std::vector<Score> init_scores;
            evaluate_batch(evaluate, std::span<const Genome>(init_genomes), init_scores, tracker);
            for (std::size_t i = 0; i < init_genomes.size(); ++i) {
                population.push_back(Individual{std::move(init_genomes[i]), std::move(init_scores[i])});
            }
        }

        auto cmp = [&](const Individual &a, const Individual &b) {
            return is_better(a.score, b.score);
        };
        std::sort(population.begin(), population.end(), cmp);

        Individual best = population.front();
        int total_epochs = 0;
        std::vector<Score> history;
        std::vector<std::size_t> history_evals;
        if (config.record_history && config.max_epochs > 0) {
            history.reserve(static_cast<std::size_t>(config.max_epochs));
            history_evals.reserve(static_cast<std::size_t>(config.max_epochs));
        }

        std::vector<Individual> combined;
        combined.reserve(static_cast<std::size_t>(config.population_size) * 2);
        std::vector<Genome> offspring_genomes;
        offspring_genomes.reserve(static_cast<std::size_t>(config.population_size));
        std::vector<Score> offspring_scores;

        std::vector<Genome> observer_agents;
        if constexpr (!is_noop_observer_v<ObserverFn>) {
            observer_agents.resize(population.size());
        }

        for (int epoch = 1; !tracker.epoch_limit_reached(epoch - 1); ++epoch) {
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            total_epochs = epoch;
            const Score prev_best = best.score;
            combined.clear();
            offspring_genomes.clear();

            const int cur_pop = static_cast<int>(population.size());
            std::uniform_int_distribution<int> mate_dist(0, cur_pop - 1);
            const int max_children =
                (config.max_evals > 0)
                    ? std::min<int>(cur_pop,
                                    static_cast<int>(config.max_evals > tracker.eval_count()
                                                         ? (config.max_evals - tracker.eval_count())
                                                         : 0))
                    : cur_pop;
            for (int i = 0; i < max_children; ++i) {
                Genome child = population[static_cast<std::size_t>(i)].genome;
                if (unit_dist(rng) < config.crossover_rate) {
                    const int mate_idx = mate_dist(rng);
                    child = crossover(child, population[static_cast<std::size_t>(mate_idx)].genome, rng);
                }
                if (unit_dist(rng) < config.mutation_rate) {
                    child = mutate(child, rng);
                }
                offspring_genomes.push_back(std::move(child));
            }
            evaluate_batch(evaluate, std::span<const Genome>(offspring_genomes), offspring_scores,
                           tracker);
            for (std::size_t i = 0; i < offspring_genomes.size(); ++i) {
                combined.push_back(
                    Individual{std::move(offspring_genomes[i]), std::move(offspring_scores[i])});
            }

            for (const auto &parent : population) {
                combined.push_back(parent);
            }

            const int keep = std::min(config.population_size, static_cast<int>(combined.size()));
            std::partial_sort(combined.begin(), combined.begin() + keep, combined.end(), cmp);
            population.assign(combined.begin(), combined.begin() + keep);

            if (is_better(population.front().score, best.score)) {
                best = population.front();
            }
            if (config.record_history) {
                history.push_back(best.score);
                history_evals.push_back(tracker.eval_count());
            }
            if constexpr (!is_noop_observer_v<ObserverFn>) {
                observer_agents.resize(population.size());
                for (std::size_t i = 0; i < population.size(); ++i) {
                    observer_agents[i] = population[i].genome;
                }
                observer(EpochSnapshot<Genome, Score>{
                    epoch, tracker.eval_count(), best.score, best.genome, observer_agents});
            }

            if (tracker.update_epoch(epoch, best.score, prev_best, is_better)) {
                break;
            }
        }

        return OptimizationResult<Genome, Score>{best.score,
                                                 std::move(best.genome),
                                                 tracker.converged_step(),
                                                 total_epochs,
                                                 tracker.eval_count(),
                                                 tracker.elapsed_ms(),
                                                 tracker.stop_reason(),
                                                 std::move(history),
                                                 std::move(history_evals)};
    }

    template <typename Genome,
              typename InitFn,
              typename EvalFn,
              typename CrossoverFn,
              typename MutateFn,
              typename ObserverFn = NoopObserver>
        requires concepts::RngInitializer<InitFn, Genome> &&
                 concepts::Evaluator<EvalFn, Genome> &&
                 concepts::CrossoverOperator<CrossoverFn, Genome> &&
                 concepts::MutationOperator<MutateFn, Genome> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<Genome, concepts::EvaluatedScore<EvalFn, Genome>>>
    static auto solve(InitFn &&init_genome,
                      EvalFn &&evaluate,
                      CrossoverFn &&crossover,
                      MutateFn &&mutate,
                      const GAConfig &config = {},
                      ObserverFn &&observer = {}) {
        return solve<Genome>(std::forward<InitFn>(init_genome),
                             std::forward<EvalFn>(evaluate),
                             concepts::LessComparator{},
                             std::forward<CrossoverFn>(crossover),
                             std::forward<MutateFn>(mutate),
                             config,
                             std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Real-coded continuous GA minimization via SBX crossover and polynomial mutation.
     */
    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires(concepts::ContinuousObjective<EvalFn> ||
                 concepts::BatchEvaluator<EvalFn, std::vector<double>>) &&
                concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<double>, double>>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        double init_low,
        double init_high,
        EvalFn &&fitness,
        const GAConfig &config = {},
        ObserverFn &&observer = {}) {
        const encoding::ContinuousSpace space{dimension, init_low, init_high, config.bounds};
        space.validate();

        const double per_var_mut = (config.per_var_mutation_rate > 0.0)
                                       ? config.per_var_mutation_rate
                                       : 1.0 / static_cast<double>(dimension);
        GAConfig eff_cfg = config;
        eff_cfg.mutation_rate = 1.0;

        auto init_fn = [&space](std::mt19937 &rng) {
            return encoding::random_continuous(space, rng);
        };
        auto crossover_fn = [&space, eta_c = config.eta_c](const std::vector<double> &a,
                                                           const std::vector<double> &b,
                                                           std::mt19937 &rng) {
            return encoding::sbx_crossover(a, b, space, eta_c, rng);
        };
        auto mutate_fn = [&space, per_var_mut, eta_m = config.eta_m](
                             const std::vector<double> &x, std::mt19937 &rng) {
            return encoding::polynomial_mutation(x, space, per_var_mut, eta_m, rng);
        };

        return solve<std::vector<double>>(init_fn,
                                          std::forward<EvalFn>(fitness),
                                          concepts::LessComparator{},
                                          crossover_fn,
                                          mutate_fn,
                                          eff_cfg,
                                          std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires(concepts::ContinuousObjective<EvalFn> ||
                 concepts::BatchEvaluator<EvalFn, std::vector<double>>) &&
                concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<double>, double>>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        const ContinuousBounds &bounds,
        EvalFn &&fitness,
        const GAConfig &config = {},
        ObserverFn &&observer = {}) {
        GAConfig eff = config;
        eff.bounds = bounds;
        return solve_continuous(dimension,
                                bounds.low,
                                bounds.high,
                                std::forward<EvalFn>(fitness),
                                eff,
                                std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Convenience wrapper for integer-vector genomes with values in `[min_val, max_val]`.
     */
    template <typename EvalFn,
              typename BetterFn = concepts::LessComparator,
              typename ObserverFn = NoopObserver>
        requires concepts::ScoreComparator<BetterFn, EvalFn, std::vector<int>> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_discrete(int dimension,
                               int min_val,
                               int max_val,
                               EvalFn &&evaluate,
                               BetterFn &&is_better,
                               const GAConfig &config = {},
                               ObserverFn &&observer = {}) {
        const encoding::DiscreteSpace space{dimension, min_val, max_val};
        space.validate();

        auto init_fn = [dimension, min_val, max_val](std::mt19937 &rng) {
            return encoding::random_discrete(dimension, min_val, max_val, rng);
        };
        auto crossover_fn = [](const std::vector<int> &a,
                               const std::vector<int> &b,
                               std::mt19937 &rng) {
            return encoding::discrete_single_point_crossover(a, b, rng);
        };
        auto mutate_fn = [min_val, max_val](const std::vector<int> &g, std::mt19937 &rng) {
            return encoding::mutate_discrete(g, min_val, max_val, rng);
        };

        return solve<std::vector<int>>(init_fn,
                                       std::forward<EvalFn>(evaluate),
                                       std::forward<BetterFn>(is_better),
                                       crossover_fn,
                                       mutate_fn,
                                       config,
                                       std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::Evaluator<EvalFn, std::vector<int>> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_discrete(int dimension,
                               int min_val,
                               int max_val,
                               EvalFn &&evaluate,
                               const GAConfig &config = {},
                               ObserverFn &&observer = {}) {
        return solve_discrete(dimension,
                              min_val,
                              max_val,
                              std::forward<EvalFn>(evaluate),
                              concepts::LessComparator{},
                              config,
                              std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Convenience wrapper for permutation genomes over `{0, ..., n - 1}`.
     */
    template <typename EvalFn,
              typename BetterFn = concepts::LessComparator,
              typename ObserverFn = NoopObserver>
        requires concepts::ScoreComparator<BetterFn, EvalFn, std::vector<int>> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  BetterFn &&is_better,
                                  const GAConfig &config = {},
                                  ObserverFn &&observer = {}) {
        const encoding::PermutationSpace space{n};
        space.validate();

        auto init_fn = [n](std::mt19937 &rng) { return encoding::random_permutation(n, rng); };
        auto crossover_fn = [](const std::vector<int> &a,
                               const std::vector<int> &b,
                               std::mt19937 &rng) {
            return encoding::order_crossover(a, b, rng);
        };
        auto mutate_fn = [](const std::vector<int> &perm, std::mt19937 &rng) {
            return encoding::mutate_permutation(perm, rng);
        };

        return solve<std::vector<int>>(init_fn,
                                       std::forward<EvalFn>(evaluate),
                                       std::forward<BetterFn>(is_better),
                                       crossover_fn,
                                       mutate_fn,
                                       config,
                                       std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::Evaluator<EvalFn, std::vector<int>> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  const GAConfig &config = {},
                                  ObserverFn &&observer = {}) {
        return solve_permutation(n,
                                 std::forward<EvalFn>(evaluate),
                                 concepts::LessComparator{},
                                 config,
                                 std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Mixed-integer Genetic Algorithm over a heterogeneous @p MixedSpace.
     */
    template <typename EvalFn,
              typename BetterFn = concepts::LessComparator,
              typename ObserverFn = NoopObserver>
        requires concepts::ScoreComparator<BetterFn, EvalFn, encoding::MixedGenome> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<encoding::MixedGenome,
                                   concepts::EvaluatedScore<EvalFn, encoding::MixedGenome>>>
    static auto solve_mixed(const encoding::MixedSpace &space,
                            EvalFn &&evaluate,
                            BetterFn &&is_better,
                            const GAConfig &config = {},
                            ObserverFn &&observer = {}) {
        space.validate();
        const double cont_prob =
            (space.continuous_dim() > 0)
                ? ((config.per_var_mutation_rate > 0.0)
                       ? config.per_var_mutation_rate
                       : 1.0 / static_cast<double>(space.continuous_dim()))
                : 0.0;
        const double disc_prob =
            (space.discrete_dim() > 0)
                ? (1.0 / static_cast<double>(space.discrete_dim()))
                : 0.0;

        GAConfig eff_cfg = config;
        eff_cfg.mutation_rate = 1.0;

        auto init_fn = [&space](std::mt19937 &rng) { return encoding::random_mixed(space, rng); };
        auto crossover_fn = [&space, eta_c = config.eta_c](const encoding::MixedGenome &a,
                                                           const encoding::MixedGenome &b,
                                                           std::mt19937 &rng) {
            return encoding::mixed_crossover(a, b, space, eta_c, rng);
        };
        auto mutate_fn = [&space, cont_prob, disc_prob, eta_m = config.eta_m](
                             const encoding::MixedGenome &g, std::mt19937 &rng) {
            return encoding::mixed_mutate(g, space, cont_prob, disc_prob, eta_m, rng);
        };

        return solve<encoding::MixedGenome>(init_fn,
                                            std::forward<EvalFn>(evaluate),
                                            std::forward<BetterFn>(is_better),
                                            crossover_fn,
                                            mutate_fn,
                                            eff_cfg,
                                            std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::Evaluator<EvalFn, encoding::MixedGenome> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<encoding::MixedGenome,
                                   concepts::EvaluatedScore<EvalFn, encoding::MixedGenome>>>
    static auto solve_mixed(const encoding::MixedSpace &space,
                            EvalFn &&evaluate,
                            const GAConfig &config = {},
                            ObserverFn &&observer = {}) {
        return solve_mixed(space,
                           std::forward<EvalFn>(evaluate),
                           concepts::LessComparator{},
                           config,
                           std::forward<ObserverFn>(observer));
    }
};

} // namespace gacha
