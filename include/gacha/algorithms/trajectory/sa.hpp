#pragma once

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
#include <cmath>
#include <cstdint>
#include <functional>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

namespace gacha {

namespace cooling {

struct Exponential {
    double alpha = 0.998;
    constexpr double operator()(double temp, int) const noexcept { return temp * alpha; }
};

struct Linear {
    double step = 0.168;
    constexpr double operator()(double temp, int) const noexcept { return temp - step; }
};

struct Inverse {
    double beta = 0.0012;
    constexpr double operator()(double temp, int) const noexcept {
        return temp / (beta * temp + 1.0);
    }
};

struct Quick {
    constexpr double operator()(double temp, int iter) const noexcept {
        const int k = (iter < 1) ? 1 : iter;
        return temp * static_cast<double>(k) / static_cast<double>(k + 1);
    }
};

struct Logarithmic {
    double c = 3000.0;
    double operator()(double, int iter) const noexcept {
        return c / (std::log1p(static_cast<double>(iter)) + 1.0);
    }
};

[[nodiscard]] constexpr Exponential exponential(double alpha = 0.998) noexcept { return {alpha}; }
[[nodiscard]] constexpr Linear linear(double step = 0.168) noexcept { return {step}; }
[[nodiscard]] constexpr Inverse inverse(double beta = 0.0012) noexcept { return {beta}; }
[[nodiscard]] constexpr Quick quick() noexcept { return {}; }
[[nodiscard]] constexpr Logarithmic logarithmic(double c = 3000.0) noexcept { return {c}; }

} // namespace cooling

struct SAConfig : RunOptions {
    double initial_temp = 3000.0;
    double min_temp = 1e-12;
    double step_scale = 0.25;
    ContinuousBounds bounds{};

    SAConfig() noexcept {
        max_epochs = 0; // 0 = cool until min_temp unless capped by max_epochs / max_evals
        patience = 0;
    }
};

/**
 * @brief Simulated Annealing solver with generic kernel and built-in domain wrappers.
 */
class SimulatedAnnealing {
  public:
    /**
     * @brief Runs SA local refinement from an already-evaluated state using an external RNG and tracker.
     */
    template <typename State,
              typename Score,
              typename EvalFn,
              typename BetterFn,
              typename PerturbFn,
              typename ScheduleFn = cooling::Exponential>
        requires concepts::ScoreComparator<BetterFn, EvalFn, State> &&
                 std::invocable<PerturbFn &, const State &, double, std::mt19937 &> &&
                 concepts::CoolingSchedule<ScheduleFn>
    static OptimizationResult<State, Score> refine(
        const State &initial_state,
        const Score &initial_score,
        EvalFn &&evaluate,
        BetterFn &&is_better,
        PerturbFn &&perturb,
        std::mt19937 &rng,
        detail::StopTracker &tracker,
        const SAConfig &config = {},
        ScheduleFn &&schedule = cooling::exponential()) {
        detail::require(config.initial_temp > 0.0,
                        "SimulatedAnnealing: initial_temp must be > 0");
        detail::require(config.min_temp >= 0.0,
                        "SimulatedAnnealing: min_temp must be >= 0");
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        State current_state = initial_state;
        Score current_score = initial_score;
        State best_state = current_state;
        Score best_score = current_score;

        double temperature = config.initial_temp;
        int iter = 0;
        int converged_iter = 0;

        while (temperature > config.min_temp) {
            if ((config.max_epochs > 0 && iter >= config.max_epochs) ||
                tracker.budget_exhausted()) {
                break;
            }

            State candidate_state = perturb(current_state, temperature, rng);
            Score candidate_score = tracker.evaluate(evaluate, candidate_state);

            if (is_better(candidate_score, current_score)) {
                current_state = std::move(candidate_state);
                current_score = candidate_score;
                if (is_better(current_score, best_score)) {
                    best_state = current_state;
                    best_score = current_score;
                    converged_iter = iter + 1;
                }
            } else if (temperature > 0.0) {
                if (const auto diff = detail::score_distance(candidate_score, current_score);
                    diff.has_value() && std::exp(-(*diff) / temperature) > unit_dist(rng)) {
                    current_state = std::move(candidate_state);
                    current_score = candidate_score;
                }
            }

            ++iter;
            temperature = schedule(temperature, iter);
        }

        return OptimizationResult<State, Score>{
            best_score, std::move(best_state), converged_iter, iter,
            tracker.eval_count(), tracker.elapsed_ms(), tracker.stop_reason(), {}, {}};
    }

    template <typename State,
              typename EvalFn,
              typename BetterFn = concepts::LessComparator,
              typename PerturbFn,
              typename ScheduleFn = cooling::Exponential,
              typename ObserverFn = NoopObserver>
        requires concepts::ScoreComparator<BetterFn, EvalFn, State> &&
                 std::invocable<PerturbFn &, const State &, double, std::mt19937 &> &&
                 concepts::CoolingSchedule<ScheduleFn> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<State, concepts::EvaluatedScore<EvalFn, State>>>
    static auto solve(const State &initial_state,
                      EvalFn &&evaluate,
                      BetterFn &&is_better,
                      PerturbFn &&perturb,
                      const SAConfig &config = {},
                      ScheduleFn &&schedule = cooling::exponential(),
                      ObserverFn &&observer = {}) {
        using Score = concepts::EvaluatedScore<EvalFn, State>;
        detail::require(config.initial_temp > 0.0,
                        "SimulatedAnnealing::solve: initial_temp must be > 0");
        detail::require(config.min_temp >= 0.0,
                        "SimulatedAnnealing::solve: min_temp must be >= 0");
        detail::require(config.max_epochs >= 0,
                        "SimulatedAnnealing::solve: max_epochs must be >= 0");

        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
        detail::StopTracker tracker(config, false);

        State current_state = initial_state;
        Score current_score = tracker.evaluate(evaluate, current_state);
        State best_state = current_state;
        Score best_score = current_score;

        double temperature = config.initial_temp;
        int iter = 0;

        std::vector<Score> history;
        std::vector<std::size_t> history_evals;
        if (config.record_history && config.max_epochs > 0) {
            history.reserve(static_cast<std::size_t>(config.max_epochs));
            history_evals.reserve(static_cast<std::size_t>(config.max_epochs));
        }

        tracker.set_stop_reason(StopReason::ConditionMet);

        while (temperature > config.min_temp) {
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            if (config.max_epochs > 0 && iter >= config.max_epochs) {
                tracker.set_stop_reason(StopReason::MaxEpochs);
                break;
            }

            const Score prev_best = best_score;
            State candidate_state = perturb(current_state, temperature, rng);
            Score candidate_score = tracker.evaluate(evaluate, candidate_state);

            if (is_better(candidate_score, current_score)) {
                current_state = std::move(candidate_state);
                current_score = candidate_score;
                if (is_better(current_score, best_score)) {
                    best_state = current_state;
                    best_score = current_score;
                }
            } else if (temperature > 0.0) {
                if (const auto diff = detail::score_distance(candidate_score, current_score);
                    diff.has_value() && std::exp(-(*diff) / temperature) > unit_dist(rng)) {
                    current_state = std::move(candidate_state);
                    current_score = candidate_score;
                }
            }

            ++iter;
            if (config.record_history) {
                history.push_back(best_score);
                history_evals.push_back(tracker.eval_count());
            }
            if constexpr (!is_noop_observer_v<ObserverFn>) {
                std::span<const State> cur_view(&current_state, 1);
                observer(EpochSnapshot<State, Score>{
                    iter, tracker.eval_count(), best_score, best_state, cur_view});
            }

            if (tracker.update_epoch(iter, best_score, prev_best, is_better)) {
                break;
            }
            temperature = schedule(temperature, iter);
            if (temperature <= config.min_temp) {
                tracker.set_stop_reason(StopReason::ConditionMet);
            }
        }

        return OptimizationResult<State, Score>{best_score,
                                                std::move(best_state),
                                                tracker.converged_step(),
                                                iter,
                                                tracker.eval_count(),
                                                tracker.elapsed_ms(),
                                                tracker.stop_reason(),
                                                std::move(history),
                                                std::move(history_evals)};
    }

    /**
     * @brief Continuous SA minimization with temperature-scaled Gaussian perturbations.
     */
    template <typename EvalFn,
              typename ScheduleFn = cooling::Exponential,
              typename ObserverFn = NoopObserver>
        requires concepts::ContinuousObjective<EvalFn> &&
                 concepts::CoolingSchedule<ScheduleFn> &&
                 concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<double>, double>>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        double init_low,
        double init_high,
        EvalFn &&fitness,
        const SAConfig &config = {},
        ScheduleFn &&schedule = cooling::exponential(),
        ObserverFn &&observer = {}) {
        const encoding::ContinuousSpace space{dimension, init_low, init_high, config.bounds};
        space.validate();
        detail::require(config.step_scale > 0.0,
                        "SimulatedAnnealing::solve_continuous: step_scale must be > 0");

        std::mt19937 init_rng(config.seed ^ 0x9e3779b9U);
        const std::vector<double> initial_state = encoding::random_continuous(space, init_rng);

        const double init_temp = std::max(1e-12, config.initial_temp);
        auto perturb_fn = [space, init_temp, step_scale = config.step_scale](
                              const std::vector<double> &cur, double temp, std::mt19937 &rng) {
            std::vector<double> next = cur;
            const double ratio = std::clamp(temp / init_temp, 1e-8, 1.0);
            std::uniform_int_distribution<int> dim_dist(0, space.dimension - 1);
            const int d = dim_dist(rng);
            const double span = space.high_at(static_cast<std::size_t>(d)) -
                                space.low_at(static_cast<std::size_t>(d));
            if (span > 0.0) {
                const double sigma = std::max(1e-12, step_scale * span * std::sqrt(ratio));
                std::normal_distribution<double> step_dist(0.0, sigma);
                next[static_cast<std::size_t>(d)] += step_dist(rng);
            }
            apply_bounds(next, space.bounds);
            return next;
        };

        return solve(initial_state,
                     std::forward<EvalFn>(fitness),
                     concepts::LessComparator{},
                     perturb_fn,
                     config,
                     std::forward<ScheduleFn>(schedule),
                     std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn,
              typename ScheduleFn = cooling::Exponential,
              typename ObserverFn = NoopObserver>
        requires concepts::ContinuousObjective<EvalFn> &&
                 concepts::CoolingSchedule<ScheduleFn> &&
                 concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<double>, double>>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        const ContinuousBounds &bounds,
        EvalFn &&fitness,
        const SAConfig &config = {},
        ScheduleFn &&schedule = cooling::exponential(),
        ObserverFn &&observer = {}) {
        SAConfig eff = config;
        eff.bounds = bounds;
        return solve_continuous(dimension,
                                bounds.low,
                                bounds.high,
                                std::forward<EvalFn>(fitness),
                                eff,
                                std::forward<ScheduleFn>(schedule),
                                std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Discrete integer-vector SA over `[min_val, max_val]^dimension`.
     */
    template <typename EvalFn,
              typename BetterFn = concepts::LessComparator,
              typename ScheduleFn = cooling::Exponential,
              typename ObserverFn = NoopObserver>
        requires concepts::ScoreComparator<BetterFn, EvalFn, std::vector<int>> &&
                 concepts::CoolingSchedule<ScheduleFn> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_discrete(int dimension,
                               int min_val,
                               int max_val,
                               EvalFn &&evaluate,
                               BetterFn &&is_better,
                               const SAConfig &config = {},
                               ScheduleFn &&schedule = cooling::exponential(),
                               ObserverFn &&observer = {}) {
        const encoding::DiscreteSpace space{dimension, min_val, max_val};
        space.validate();

        std::mt19937 init_rng(config.seed ^ 0x85ebca6bU);
        const std::vector<int> initial_state =
            encoding::random_discrete(dimension, min_val, max_val, init_rng);

        auto perturb_fn = [min_val, max_val](const std::vector<int> &cur,
                                             double,
                                             std::mt19937 &rng) {
            return encoding::mutate_discrete(cur, min_val, max_val, rng);
        };

        return solve(initial_state,
                     std::forward<EvalFn>(evaluate),
                     std::forward<BetterFn>(is_better),
                     perturb_fn,
                     config,
                     std::forward<ScheduleFn>(schedule),
                     std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn,
              typename ScheduleFn = cooling::Exponential,
              typename ObserverFn = NoopObserver>
        requires concepts::Evaluator<EvalFn, std::vector<int>> &&
                 concepts::CoolingSchedule<ScheduleFn> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_discrete(int dimension,
                               int min_val,
                               int max_val,
                               EvalFn &&evaluate,
                               const SAConfig &config = {},
                               ScheduleFn &&schedule = cooling::exponential(),
                               ObserverFn &&observer = {}) {
        return solve_discrete(dimension,
                              min_val,
                              max_val,
                              std::forward<EvalFn>(evaluate),
                              concepts::LessComparator{},
                              config,
                              std::forward<ScheduleFn>(schedule),
                              std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Permutation SA over `{0, ..., n - 1}` using 2-opt moves.
     */
    template <typename EvalFn,
              typename BetterFn = concepts::LessComparator,
              typename ScheduleFn = cooling::Exponential,
              typename ObserverFn = NoopObserver>
        requires concepts::ScoreComparator<BetterFn, EvalFn, std::vector<int>> &&
                 concepts::CoolingSchedule<ScheduleFn> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  BetterFn &&is_better,
                                  const SAConfig &config = {},
                                  ScheduleFn &&schedule = cooling::exponential(),
                                  ObserverFn &&observer = {}) {
        const encoding::PermutationSpace space{n};
        space.validate();

        std::mt19937 init_rng(config.seed ^ 0xc2b2ae35U);
        const std::vector<int> initial_state = encoding::random_permutation(n, init_rng);

        auto perturb_fn = [n](const std::vector<int> &cur, double, std::mt19937 &rng) {
            std::uniform_int_distribution<int> idx_dist(0, n - 1);
            int i = idx_dist(rng);
            int j = idx_dist(rng);
            if (i == j) {
                j = (i + 1) % n;
            }
            return encoding::apply_2opt(cur, i, j);
        };

        return solve(initial_state,
                     std::forward<EvalFn>(evaluate),
                     std::forward<BetterFn>(is_better),
                     perturb_fn,
                     config,
                     std::forward<ScheduleFn>(schedule),
                     std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn,
              typename ScheduleFn = cooling::Exponential,
              typename ObserverFn = NoopObserver>
        requires concepts::Evaluator<EvalFn, std::vector<int>> &&
                 concepts::CoolingSchedule<ScheduleFn> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  const SAConfig &config = {},
                                  ScheduleFn &&schedule = cooling::exponential(),
                                  ObserverFn &&observer = {}) {
        return solve_permutation(n,
                                 std::forward<EvalFn>(evaluate),
                                 concepts::LessComparator{},
                                 config,
                                 std::forward<ScheduleFn>(schedule),
                                 std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Mixed-integer Simulated Annealing over a heterogeneous @p MixedSpace.
     */
    template <typename EvalFn,
              typename BetterFn = concepts::LessComparator,
              typename ScheduleFn = cooling::Exponential,
              typename ObserverFn = NoopObserver>
        requires concepts::ScoreComparator<BetterFn, EvalFn, encoding::MixedGenome> &&
                 concepts::CoolingSchedule<ScheduleFn> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<encoding::MixedGenome,
                                   concepts::EvaluatedScore<EvalFn, encoding::MixedGenome>>>
    static auto solve_mixed(const encoding::MixedSpace &space,
                            EvalFn &&evaluate,
                            BetterFn &&is_better,
                            const SAConfig &config = {},
                            ScheduleFn &&schedule = cooling::exponential(),
                            ObserverFn &&observer = {}) {
        space.validate();
        std::mt19937 init_rng(config.seed ^ 0xa53f12b7U);
        const encoding::MixedGenome initial_state = encoding::random_mixed(space, init_rng);
        const double init_temp = std::max(1e-12, config.initial_temp);

        auto perturb_fn = [space, init_temp, step_scale = config.step_scale](
                              const encoding::MixedGenome &cur, double temp, std::mt19937 &rng) {
            return encoding::mixed_perturb(cur, space, temp / init_temp, step_scale, rng);
        };

        return solve(initial_state,
                     std::forward<EvalFn>(evaluate),
                     std::forward<BetterFn>(is_better),
                     perturb_fn,
                     config,
                     std::forward<ScheduleFn>(schedule),
                     std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn,
              typename ScheduleFn = cooling::Exponential,
              typename ObserverFn = NoopObserver>
        requires concepts::Evaluator<EvalFn, encoding::MixedGenome> &&
                 concepts::CoolingSchedule<ScheduleFn> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<encoding::MixedGenome,
                                   concepts::EvaluatedScore<EvalFn, encoding::MixedGenome>>>
    static auto solve_mixed(const encoding::MixedSpace &space,
                            EvalFn &&evaluate,
                            const SAConfig &config = {},
                            ScheduleFn &&schedule = cooling::exponential(),
                            ObserverFn &&observer = {}) {
        return solve_mixed(space,
                           std::forward<EvalFn>(evaluate),
                           concepts::LessComparator{},
                           config,
                           std::forward<ScheduleFn>(schedule),
                           std::forward<ObserverFn>(observer));
    }
};

} // namespace gacha
