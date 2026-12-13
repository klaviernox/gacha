#pragma once

#include "pareto.hpp"

#include <cstddef>
#include <span>
#include <type_traits>

namespace gacha {

/**
 * @brief Zero-overhead default observer that compiles away completely.
 */
struct NoopObserver {
    template <typename Event>
    constexpr void operator()(const Event &) const noexcept {}
};

template <typename Obs>
inline constexpr bool is_noop_observer_v = std::is_same_v<std::decay_t<Obs>, NoopObserver>;

/**
 * @brief Per-epoch telemetry event emitted by single-objective iterative solvers.
 */
template <typename Solution, typename Score>
struct EpochSnapshot {
    int epoch = 0;
    std::size_t eval_count = 0;
    const Score &best_score;
    const Solution &best_solution;
    std::span<const Solution> population{};
};

/**
 * @brief Per-epoch telemetry event emitted by multi-objective iterative solvers.
 */
struct MOEpochSnapshot {
    int epoch = 0;
    std::size_t eval_count = 0;
    std::span<const pareto::CostVector> front{};
};

} // namespace gacha
