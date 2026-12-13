#pragma once

#include <concepts>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

namespace gacha::concepts {

/**
 * @brief Callable initializing a genome from a pseudo-random generator.
 */
template <typename Fn, typename Genome>
concept RngInitializer =
    std::invocable<Fn &, std::mt19937 &> &&
    std::convertible_to<std::invoke_result_t<Fn &, std::mt19937 &>, Genome>;

/**
 * @brief Callable evaluating a candidate genome.
 */
template <typename EvalFn, typename Genome>
concept Evaluator = std::invocable<EvalFn &, const Genome &>;

/**
 * @brief Decayed score type produced by @p EvalFn for @p Genome.
 */
template <typename EvalFn, typename Genome>
    requires Evaluator<EvalFn, Genome>
using EvaluatedScore = std::decay_t<std::invoke_result_t<EvalFn &, const Genome &>>;

/**
 * @brief Strict weak-order predicate comparing two scores (`is_better(candidate, incumbent)`).
 */
template <typename BetterFn, typename Score>
concept BetterPredicate = std::predicate<BetterFn &, const Score &, const Score &>;

/**
 * @brief Combined concept requiring @p BetterFn to compare scores produced by @p EvalFn.
 */
template <typename BetterFn, typename EvalFn, typename Genome>
concept ScoreComparator =
    Evaluator<EvalFn, Genome> &&
    BetterPredicate<BetterFn, EvaluatedScore<EvalFn, Genome>>;

/**
 * @brief Scalar objective function over a continuous decision vector.
 */
template <typename EvalFn>
concept ContinuousObjective =
    std::invocable<EvalFn &, const std::vector<double> &> &&
    std::convertible_to<std::invoke_result_t<EvalFn &, const std::vector<double> &>, double>;

/**
 * @brief Multi-objective evaluation function returning a vector of scalar objective values.
 */
template <typename EvalFn>
concept MultiObjectiveObjective =
    std::invocable<EvalFn &, const std::vector<double> &> &&
    std::convertible_to<std::invoke_result_t<EvalFn &, const std::vector<double> &>,
                        std::vector<double>>;

/**
 * @brief Multi-objective evaluation function over an arbitrary @p Genome.
 */
template <typename EvalFn, typename Genome>
concept MultiObjectiveEvaluator =
    std::invocable<EvalFn &, const Genome &> &&
    std::convertible_to<std::invoke_result_t<EvalFn &, const Genome &>, std::vector<double>>;

/**
 * @brief Binary crossover operator combining two parent genomes into an offspring genome.
 */
template <typename Fn, typename Genome>
concept CrossoverOperator =
    std::invocable<Fn &, const Genome &, const Genome &, std::mt19937 &> &&
    std::convertible_to<std::invoke_result_t<Fn &, const Genome &, const Genome &, std::mt19937 &>,
                        Genome>;

/**
 * @brief Unary mutation / neighborhood proposal operator on a genome.
 */
template <typename Fn, typename Genome>
concept MutationOperator =
    std::invocable<Fn &, const Genome &, std::mt19937 &> &&
    std::convertible_to<std::invoke_result_t<Fn &, const Genome &, std::mt19937 &>, Genome>;

/**
 * @brief Symmetric distance metric between two genomes.
 */
template <typename Fn, typename Genome>
concept DistanceMetric =
    std::invocable<Fn &, const Genome &, const Genome &> &&
    std::convertible_to<std::invoke_result_t<Fn &, const Genome &, const Genome &>, double>;

/**
 * @brief Cooling schedule callable for Simulated Annealing: `(double temp, int iter) -> double`.
 */
template <typename Fn>
concept CoolingSchedule =
    std::invocable<Fn &, double, int> &&
    std::convertible_to<std::invoke_result_t<Fn &, double, int>, double>;

/**
 * @brief Observer callback invoked at the end of each iteration/epoch.
 */
template <typename ObsFn, typename Event>
concept EpochObserver = std::invocable<ObsFn &, const Event &>;

/**
 * @brief Stateless minimization comparator constrained by C++20/23 concepts.
 */
struct LessComparator {
    template <typename T>
        requires std::totally_ordered<T>
    constexpr bool operator()(const T &a, const T &b) const noexcept(noexcept(a < b)) {
        return a < b;
    }
};

/**
 * @brief Stateless maximization comparator constrained by C++20/23 concepts.
 */
struct GreaterComparator {
    template <typename T>
        requires std::totally_ordered<T>
    constexpr bool operator()(const T &a, const T &b) const noexcept(noexcept(a > b)) {
        return a > b;
    }
};

} // namespace gacha::concepts
