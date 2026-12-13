#pragma once

#include "pareto.hpp"
#include "stop.hpp"

#include <concepts>
#include <cstddef>
#include <exception>
#include <expected>
#include <functional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace gacha {

/**
 * @brief Unified result structure returned by all single-objective optimizers.
 */
template <typename Solution, typename Score = double>
struct OptimizationResult {
    Score best_score{};
    Solution best_solution{};
    int converged_step = 0;
    int total_steps = 0;
    std::size_t eval_count = 0;
    double elapsed_ms = 0.0;
    StopReason stop_reason = StopReason::MaxEpochs;
    std::vector<Score> history{};
    std::vector<std::size_t> history_evals{};
};

/**
 * @brief Single non-dominated solution in a multi-objective Pareto front.
 */
template <typename Genome>
struct ParetoSolution {
    Genome genome;
    pareto::CostVector objectives;
    double crowding_distance = 0.0;
    double violation = 0.0;

    [[nodiscard]] constexpr bool is_feasible(double tol = 0.0) const noexcept {
        return violation <= tol;
    }
};

/**
 * @brief Unified result structure returned by multi-objective optimizers (e.g., NSGA-II).
 */
template <typename Genome>
struct MultiObjectiveResult {
    std::vector<ParetoSolution<Genome>> pareto_front;
    int total_steps = 0;
    std::size_t eval_count = 0;
    double elapsed_ms = 0.0;
    StopReason stop_reason = StopReason::MaxEpochs;
    std::vector<std::vector<pareto::CostVector>> history{};
    std::vector<std::size_t> history_evals{};
};

/**
 * @brief Non-throwing result wrapper built on C++23 std::expected.
 */
template <typename T>
using ExpectedResult = std::expected<T, std::string>;

/**
 * @brief Invokes a solver or validation routine and captures std::exception failures
 *        as a std::expected<R, std::string>.
 */
template <typename Fn, typename... Args>
    requires std::invocable<Fn, Args...>
[[nodiscard]] inline auto try_solve(Fn &&fn, Args &&...args)
    -> ExpectedResult<std::decay_t<std::invoke_result_t<Fn, Args...>>> {
    using ReturnT = std::decay_t<std::invoke_result_t<Fn, Args...>>;
    try {
        if constexpr (std::is_void_v<ReturnT>) {
            std::invoke(std::forward<Fn>(fn), std::forward<Args>(args)...);
            return {};
        } else {
            return std::invoke(std::forward<Fn>(fn), std::forward<Args>(args)...);
        }
    } catch (const std::exception &ex) {
        return std::unexpected(std::string(ex.what()));
    }
}

} // namespace gacha
