#pragma once

#include "validation.hpp"

#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

namespace gacha {

enum class StopReason {
    MaxEpochs,
    MaxEvals,
    Patience,
    TargetReached,
    ConditionMet,
};

/**
 * @brief Shared execution, budget, and early-stopping options across iterative solvers.
 */
struct RunOptions {
    int max_epochs = 300;        // Maximum iterations/epochs (0 = unlimited when bounded by budget/condition)
    std::size_t max_evals = 0;   // Maximum objective function evaluations / NFE (0 = unlimited)
    int patience = 30;           // Stop after `patience` epochs without improvement (<= 0 disables)
    double improve_eps = 1e-9;   // Minimum improvement magnitude to reset stagnation (scalar scores)
    std::optional<double> target_score{}; // Optional target objective threshold for early stop
    bool record_history = false;
    std::uint32_t seed = 42;
};

namespace detail {

template <typename Score>
concept ConstrainedScoreLike = requires(const Score &s) {
    { s.objective };
    { s.violation } -> std::convertible_to<double>;
    { s.is_feasible() } -> std::convertible_to<bool>;
} && std::is_arithmetic_v<std::decay_t<decltype(std::declval<const Score &>().objective)>>;

template <typename Score>
[[nodiscard]] inline double score_magnitude(const Score &s) noexcept {
    if constexpr (std::is_arithmetic_v<Score>) {
        return std::abs(static_cast<double>(s));
    } else if constexpr (ConstrainedScoreLike<Score>) {
        return s.is_feasible() ? std::abs(static_cast<double>(s.objective))
                               : std::abs(static_cast<double>(s.violation));
    } else {
        return 1.0;
    }
}

template <typename Score>
[[nodiscard]] inline std::optional<double> score_distance(const Score &cand,
                                                          const Score &ref) noexcept {
    if constexpr (std::is_arithmetic_v<Score>) {
        return std::abs(static_cast<double>(cand) - static_cast<double>(ref));
    } else if constexpr (ConstrainedScoreLike<Score>) {
        const bool cand_feas = cand.is_feasible();
        const bool ref_feas = ref.is_feasible();
        if (cand_feas && ref_feas) {
            return std::abs(static_cast<double>(cand.objective) -
                            static_cast<double>(ref.objective));
        }
        if (!cand_feas && !ref_feas) {
            return std::abs(static_cast<double>(cand.violation) -
                            static_cast<double>(ref.violation));
        }
        if (cand_feas && !ref_feas) {
            return 0.0;
        }
        return std::nullopt;
    } else {
        return std::nullopt;
    }
}

template <typename Score, typename BetterFn>
[[nodiscard]] inline bool is_significant_improvement(const Score &candidate,
                                                     const Score &incumbent,
                                                     const BetterFn &is_better,
                                                     double eps) {
    if (!is_better(candidate, incumbent)) {
        return false;
    }
    if constexpr (std::is_arithmetic_v<Score>) {
        if (eps > 0.0) {
            const double diff =
                std::abs(static_cast<double>(candidate) - static_cast<double>(incumbent));
            return diff > eps;
        }
    } else if constexpr (ConstrainedScoreLike<Score>) {
        if (eps > 0.0) {
            if (candidate.is_feasible() && incumbent.is_feasible()) {
                const double diff = std::abs(static_cast<double>(candidate.objective) -
                                             static_cast<double>(incumbent.objective));
                return diff > eps;
            }
            if (!candidate.is_feasible() && !incumbent.is_feasible()) {
                return std::abs(static_cast<double>(candidate.violation) -
                                static_cast<double>(incumbent.violation)) > eps;
            }
        }
    }
    return true;
}

template <typename Score, typename BetterFn>
[[nodiscard]] inline bool is_target_reached(const Score &best_score,
                                            std::optional<double> target,
                                            const BetterFn &is_better) {
    if (!target.has_value()) {
        return false;
    }
    if constexpr (std::is_arithmetic_v<Score>) {
        // Infer direction from comparator on 0 vs 1; falls back cleanly for standard orders.
        const bool maximizing = is_better(Score{1}, Score{0});
        const double b = static_cast<double>(best_score);
        return maximizing ? (b >= *target) : (b <= *target);
    } else if constexpr (ConstrainedScoreLike<Score>) {
        if (!best_score.is_feasible()) {
            return false;
        }
        using ObjT = std::decay_t<decltype(best_score.objective)>;
        const bool maximizing = is_better(Score{ObjT{1}, 0.0}, Score{ObjT{0}, 0.0});
        const double b = static_cast<double>(best_score.objective);
        return maximizing ? (b >= *target) : (b <= *target);
    }
    return false;
}

/**
 * @brief Stateful controller tracking evaluations, epochs, stagnation, timing, and stop triggers.
 */
class StopTracker {
  public:
    explicit StopTracker(const RunOptions &opts, bool require_positive_epochs = true)
        : opts_(opts), t0_(std::chrono::steady_clock::now()) {
        if (require_positive_epochs) {
            detail::require(opts_.max_epochs > 0 || opts_.max_evals > 0,
                            "RunOptions: max_epochs or max_evals must be > 0");
        }
    }

    [[nodiscard]] bool budget_exhausted() const noexcept {
        return opts_.max_evals > 0 && eval_count_ >= opts_.max_evals;
    }

    [[nodiscard]] std::size_t remaining_budget(std::size_t requested) const noexcept {
        if (opts_.max_evals == 0) {
            return requested;
        }
        return (eval_count_ >= opts_.max_evals)
                   ? 0u
                   : std::min(requested, opts_.max_evals - eval_count_);
    }

    [[nodiscard]] bool epoch_limit_reached(int epoch) const noexcept {
        return opts_.max_epochs > 0 && epoch >= opts_.max_epochs;
    }

    template <typename EvalFn, typename Arg>
    auto evaluate(EvalFn &&fn, const Arg &x) -> decltype(fn(x)) {
        ++eval_count_;
        return fn(x);
    }

    void count_eval() noexcept { ++eval_count_; }

    [[nodiscard]] std::size_t eval_count() const noexcept { return eval_count_; }
    [[nodiscard]] int converged_step() const noexcept { return converged_step_; }
    [[nodiscard]] int stagnation() const noexcept { return stagnation_; }
    [[nodiscard]] StopReason stop_reason() const noexcept { return reason_; }

    void set_stop_reason(StopReason r) noexcept { reason_ = r; }

    [[nodiscard]] double elapsed_ms() const noexcept {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0_)
            .count();
    }

    template <typename Score, typename BetterFn>
    bool update_epoch(int epoch,
                      const Score &epoch_best,
                      const Score &prev_best,
                      const BetterFn &is_better) {
        if (is_significant_improvement(epoch_best, prev_best, is_better, opts_.improve_eps)) {
            stagnation_ = 0;
            converged_step_ = epoch;
        } else {
            ++stagnation_;
        }

        if (is_target_reached(epoch_best, opts_.target_score, is_better)) {
            reason_ = StopReason::TargetReached;
            return true;
        }
        if (budget_exhausted()) {
            reason_ = StopReason::MaxEvals;
            return true;
        }
        if (opts_.patience > 0 && stagnation_ >= opts_.patience) {
            reason_ = StopReason::Patience;
            return true;
        }
        if (epoch_limit_reached(epoch)) {
            reason_ = StopReason::MaxEpochs;
            return true;
        }
        return false;
    }

    void mark_improved(int epoch) noexcept {
        stagnation_ = 0;
        converged_step_ = epoch;
    }

    void mark_stagnant() noexcept { ++stagnation_; }

  private:
    RunOptions opts_;
    std::chrono::steady_clock::time_point t0_;
    std::size_t eval_count_ = 0;
    int converged_step_ = 0;
    int stagnation_ = 0;
    StopReason reason_ = StopReason::MaxEpochs;
};

} // namespace detail

} // namespace gacha
