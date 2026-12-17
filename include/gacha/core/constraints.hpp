#pragma once

#include "concepts.hpp"
#include "pareto.hpp"
#include "stop.hpp"

#include <algorithm>
#include <cmath>
#include <compare>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace gacha {

/**
 * @brief Objective score paired with total non-negative constraint violation.
 *
 * `violation <= 0.0` (or within tolerance) indicates a feasible candidate.
 */
template <typename Score = double>
struct ConstrainedScore {
    Score objective{};
    double violation = 0.0;

    [[nodiscard]] constexpr bool is_feasible(double tol = 0.0) const noexcept {
        return violation <= tol;
    }

    [[nodiscard]] explicit constexpr operator double() const noexcept {
        return static_cast<double>(objective) + violation * 1e6;
    }

    auto operator<=>(const ConstrainedScore &) const = default;
};

/**
 * @brief Deb's Feasibility Rules comparator for single-objective constrained optimization.
 *
 * 1. Any feasible solution beats any infeasible solution.
 * 2. Between two infeasible solutions, the one with smaller constraint violation wins.
 * 3. Between two feasible solutions, @p BaseBetter compares their objective scores.
 */
template <typename BaseBetter = concepts::LessComparator>
struct FeasibilityComparator {
    BaseBetter base_better{};
    double tolerance = 0.0;

    template <typename Score>
    [[nodiscard]] constexpr bool operator()(const ConstrainedScore<Score> &cand,
                                            const ConstrainedScore<Score> &incumbent) const {
        const bool cand_feas = cand.is_feasible(tolerance);
        const bool inc_feas = incumbent.is_feasible(tolerance);
        if (cand_feas && !inc_feas) {
            return true;
        }
        if (!cand_feas && inc_feas) {
            return false;
        }
        if (!cand_feas && !inc_feas) {
            return cand.violation < incumbent.violation;
        }
        return base_better(cand.objective, incumbent.objective);
    }
};

/**
 * @brief Aggregates inequality (`g_i(x) <= 0`) and equality (`|h_j(x)| <= eq_tol`) violations.
 */
[[nodiscard]] inline double total_violation(std::span<const double> ineq_g,
                                            std::span<const double> eq_h = {},
                                            double eq_tol = 1e-6) {
    double v = 0.0;
    for (double g : ineq_g) {
        if (!std::isfinite(g)) {
            return std::numeric_limits<double>::infinity();
        }
        if (g > 0.0) {
            v += g;
        }
    }
    for (double h : eq_h) {
        if (!std::isfinite(h)) {
            return std::numeric_limits<double>::infinity();
        }
        const double abs_h = std::abs(h);
        if (abs_h > eq_tol) {
            v += (abs_h - eq_tol);
        }
    }
    return v;
}

/**
 * @brief Combines an objective evaluator and a violation evaluator into a single constrained evaluator.
 */
template <typename ObjFn, typename ViolationFn>
[[nodiscard]] inline auto make_constrained_evaluator(ObjFn &&obj_fn, ViolationFn &&violation_fn) {
    return [obj = std::forward<ObjFn>(obj_fn),
            viol = std::forward<ViolationFn>(violation_fn)]<typename Genome>(const Genome &x)
               requires std::invocable<const ObjFn &, const Genome &> &&
                        std::invocable<const ViolationFn &, const Genome &>
    {
        using Score = std::decay_t<std::invoke_result_t<const ObjFn &, const Genome &>>;
        return ConstrainedScore<Score>{obj(x), static_cast<double>(viol(x))};
    };
}

/**
 * @brief Multi-objective evaluation record with constraint violation for Deb's constrained dominance.
 */
struct ConstrainedObjectives {
    pareto::CostVector objectives;
    double violation = 0.0;

    [[nodiscard]] constexpr bool is_feasible(double tol = 0.0) const noexcept {
        return violation <= tol;
    }
};

/**
 * @brief Deb's constrained Pareto dominance (minimization):
 *        feasible dominates infeasible; infeasible compares violation; feasible uses strict dominance.
 */
[[nodiscard]] inline bool constrained_strictly_dominates(const ConstrainedObjectives &a,
                                                         const ConstrainedObjectives &b,
                                                         double tol = 0.0,
                                                         double eps = 0.0) {
    const bool a_feas = a.is_feasible(tol);
    const bool b_feas = b.is_feasible(tol);
    if (a_feas && !b_feas) {
        return true;
    }
    if (!a_feas && b_feas) {
        return false;
    }
    if (!a_feas && !b_feas) {
        return a.violation < b.violation - eps;
    }
    return pareto::strictly_dominates(a.objectives, b.objectives, eps);
}

/**
 * @brief Combines a vector objective evaluator and violation evaluator into `ConstrainedObjectives`.
 */
template <typename ObjFn, typename ViolationFn>
[[nodiscard]] inline auto make_constrained_mo_evaluator(ObjFn &&obj_fn, ViolationFn &&violation_fn) {
    return [obj = std::forward<ObjFn>(obj_fn),
            viol = std::forward<ViolationFn>(violation_fn)]<typename Genome>(const Genome &x)
               requires std::invocable<const ObjFn &, const Genome &> &&
                        std::invocable<const ViolationFn &, const Genome &>
    {
        return ConstrainedObjectives{pareto::CostVector(obj(x)), static_cast<double>(viol(x))};
    };
}

namespace concepts {

template <typename EvalFn, typename Genome>
concept ConstrainedMultiObjectiveEvaluator =
    std::invocable<EvalFn &, const Genome &> &&
    std::convertible_to<std::invoke_result_t<EvalFn &, const Genome &>, ConstrainedObjectives>;

template <typename EvalFn, typename Genome>
concept AnyMultiObjectiveEvaluator =
    MultiObjectiveEvaluator<EvalFn, Genome> || ConstrainedMultiObjectiveEvaluator<EvalFn, Genome>;

} // namespace concepts

namespace detail {

template <typename EvalFn, typename Genome>
[[nodiscard]] inline ConstrainedObjectives eval_mo_unified(EvalFn &fn,
                                                           const Genome &g,
                                                           StopTracker &tracker) {
    if constexpr (concepts::ConstrainedMultiObjectiveEvaluator<EvalFn, Genome>) {
        return tracker.evaluate(fn, g);
    } else {
        return ConstrainedObjectives{tracker.evaluate(fn, g), 0.0};
    }
}

} // namespace detail

} // namespace gacha
