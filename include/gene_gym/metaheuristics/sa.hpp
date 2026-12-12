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
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

namespace gene_gym {

struct SAConfig {
    double initial_temp = 3000.0;
    double min_temp = 1e-12;
    int max_iterations = 0; // 0 means unlimited (stop by min_temp)
    double step_scale = 0.25;
    ContinuousBounds bounds{};
    bool record_history = false;
    std::uint32_t seed = 42;
};

namespace cooling {

using Schedule = std::function<double(double temp, int iter)>;

inline Schedule exponential(double alpha = 0.998) {
    return [alpha](double temp, int) { return temp * alpha; };
}

inline Schedule linear(double step = 0.168) {
    return [step](double temp, int) { return temp - step; };
}

inline Schedule inverse(double beta = 0.0012) {
    return [beta](double temp, int) { return temp / (beta * temp + 1.0); };
}

inline Schedule quick() {
    return [](double temp, int iter) { return temp / static_cast<double>(iter + 1); };
}

inline Schedule logarithmic(double c = 3000.0) {
    return [c](double, int iter) { return c / (std::log1p(static_cast<double>(iter)) + 1.0); };
}

} // namespace cooling

/**
 * @brief Generic Simulated Annealing solver with built-in continuous, discrete, and permutation helpers.
 */
class SimulatedAnnealing {
  public:
    template <typename State, typename Score, typename EvalFn, typename BetterFn, typename PerturbFn>
        requires concepts::ScoreComparator<BetterFn, EvalFn, State> &&
                 std::invocable<PerturbFn &, const State &, double, std::mt19937 &>
    static OptimizationResult<State, Score> solve(
        const State &initial_state,
        EvalFn &&evaluate,
        BetterFn &&is_better,
        PerturbFn &&perturb,
        const cooling::Schedule &schedule = cooling::exponential(),
        const SAConfig &config = {}) {
        detail::require(config.initial_temp > 0.0,
                        "SimulatedAnnealing::solve: initial_temp must be > 0");
        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        State current_state = initial_state;
        Score current_score = evaluate(current_state);

        State best_state = current_state;
        Score best_score = current_score;

        double temperature = config.initial_temp;
        int iter = 0;
        int converged_iter = 0;
        std::vector<Score> history;
        if (config.record_history && config.max_iterations > 0) {
            history.reserve(config.max_iterations);
        }

        while (temperature > config.min_temp) {
            if (config.max_iterations > 0 && iter >= config.max_iterations) {
                break;
            }

            State candidate_state = perturb(current_state, temperature, rng);
            Score candidate_score = evaluate(candidate_state);

            if (is_better(candidate_score, current_score)) {
                current_state = std::move(candidate_state);
                current_score = candidate_score;
                if (is_better(current_score, best_score)) {
                    best_state = current_state;
                    best_score = current_score;
                    converged_iter = iter + 1;
                }
            } else {
                const double diff =
                    std::abs(static_cast<double>(candidate_score) - static_cast<double>(current_score));
                const double accept_prob = std::exp(-diff / temperature);
                if (accept_prob > unit_dist(rng)) {
                    current_state = std::move(candidate_state);
                    current_score = candidate_score;
                }
            }

            if (config.record_history) {
                history.push_back(best_score);
            }

            ++iter;
            temperature = schedule(temperature, iter);
        }

        return OptimizationResult<State, Score>{
            best_score, std::move(best_state), converged_iter, iter, std::move(history)};
    }

    /**
     * @brief Continuous SA minimization with temperature-scaled Gaussian perturbations and bounds.
     */
    template <typename EvalFn>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        double init_low,
        double init_high,
        EvalFn &&fitness,
        const SAConfig &config = {},
        const cooling::Schedule &schedule = cooling::exponential()) {
        detail::require(dimension > 0,
                        "SimulatedAnnealing::solve_continuous: dimension must be > 0");
        detail::require(init_low < init_high,
                        "SimulatedAnnealing::solve_continuous: init_low must be < init_high");

        std::mt19937 init_rng(config.seed ^ 0x9e3779b9U);
        std::uniform_real_distribution<double> init_dist(init_low, init_high);
        std::vector<double> initial_state(dimension);
        for (double &x : initial_state) {
            x = init_dist(init_rng);
        }
        apply_bounds(initial_state, config.bounds);

        const double init_temp = std::max(1e-12, config.initial_temp);
        const double span = init_high - init_low;

        auto perturb_fn = [&](const std::vector<double> &cur, double temp, std::mt19937 &rng) {
            std::vector<double> next = cur;
            const double ratio = std::clamp(temp / init_temp, 1e-8, 1.0);
            const double sigma = config.step_scale * span * std::sqrt(ratio);
            std::normal_distribution<double> step_dist(0.0, sigma);
            std::uniform_int_distribution<int> dim_dist(0, dimension - 1);
            next[dim_dist(rng)] += step_dist(rng);
            apply_bounds(next, config.bounds);
            return next;
        };

        return solve<std::vector<double>, double>(initial_state,
                                                  std::forward<EvalFn>(fitness),
                                                  std::less<double>{},
                                                  perturb_fn,
                                                  schedule,
                                                  config);
    }

    /**
     * @brief Bounded continuous SA minimization using @p bounds for initialization and repair.
     */
    template <typename EvalFn>
        requires concepts::ContinuousObjective<EvalFn>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        const ContinuousBounds &bounds,
        EvalFn &&fitness,
        const SAConfig &config = {},
        const cooling::Schedule &schedule = cooling::exponential()) {
        SAConfig eff = config;
        eff.bounds = bounds;
        return solve_continuous(
            dimension, bounds.low, bounds.high, std::forward<EvalFn>(fitness), eff, schedule);
    }

    /**
     * @brief Convenience wrapper for discrete integer-vector optimization in [min_val, max_val].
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
                               const SAConfig &config = {},
                               const cooling::Schedule &schedule = cooling::exponential()) {
        detail::require(dimension > 0,
                        "SimulatedAnnealing::solve_discrete: dimension must be > 0");
        detail::require(min_val <= max_val,
                        "SimulatedAnnealing::solve_discrete: min_val must be <= max_val");

        using ActualScore = std::conditional_t<
            std::is_void_v<Score>,
            std::decay_t<decltype(evaluate(std::declval<const std::vector<int> &>()))>,
            Score>;

        std::mt19937 init_rng(config.seed ^ 0x85ebca6bU);
        const std::vector<int> initial_state =
            detail::random_discrete(dimension, min_val, max_val, init_rng);

        auto perturb_fn = [min_val, max_val](const std::vector<int> &cur,
                                             double,
                                             std::mt19937 &rng) {
            return detail::mutate_discrete(cur, min_val, max_val, rng);
        };

        return solve<std::vector<int>, ActualScore>(initial_state,
                                                    std::forward<EvalFn>(evaluate),
                                                    std::forward<BetterFn>(is_better),
                                                    perturb_fn,
                                                    schedule,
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
                               const SAConfig &config = {},
                               const cooling::Schedule &schedule = cooling::exponential()) {
        return solve_discrete<void>(dimension,
                                    min_val,
                                    max_val,
                                    std::forward<EvalFn>(evaluate),
                                    std::less<>{},
                                    config,
                                    schedule);
    }

    /**
     * @brief Convenience wrapper for permutation optimization over {0, ..., n - 1}.
     */
    template <typename Score = void,
              typename EvalFn,
              typename BetterFn>
        requires concepts::ScoreComparator<BetterFn, EvalFn, std::vector<int>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  BetterFn &&is_better,
                                  const SAConfig &config = {},
                                  const cooling::Schedule &schedule = cooling::exponential()) {
        detail::require(n > 1, "SimulatedAnnealing::solve_permutation: n must be > 1");

        using ActualScore = std::conditional_t<
            std::is_void_v<Score>,
            std::decay_t<decltype(evaluate(std::declval<const std::vector<int> &>()))>,
            Score>;

        std::mt19937 init_rng(config.seed ^ 0xc2b2ae35U);
        const std::vector<int> initial_state = detail::random_permutation(n, init_rng);

        auto perturb_fn = [n](const std::vector<int> &cur, double, std::mt19937 &rng) {
            std::uniform_int_distribution<int> idx_dist(0, n - 1);
            int i = idx_dist(rng);
            int j = idx_dist(rng);
            if (i == j) {
                j = (i + 1) % n;
            }
            return detail::apply_2opt(cur, i, j);
        };

        return solve<std::vector<int>, ActualScore>(initial_state,
                                                    std::forward<EvalFn>(evaluate),
                                                    std::forward<BetterFn>(is_better),
                                                    perturb_fn,
                                                    schedule,
                                                    config);
    }

    /**
     * @brief Minimization shorthand for solve_permutation (defaults to std::less<>).
     */
    template <typename EvalFn>
        requires concepts::Evaluator<EvalFn, std::vector<int>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  const SAConfig &config = {},
                                  const cooling::Schedule &schedule = cooling::exponential()) {
        return solve_permutation<void>(
            n, std::forward<EvalFn>(evaluate), std::less<>{}, config, schedule);
    }
};

} // namespace gene_gym
