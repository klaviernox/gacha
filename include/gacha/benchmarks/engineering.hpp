#pragma once

#include "../core/bounds.hpp"
#include "../core/constraints.hpp"
#include "../core/validation.hpp"
#include "../encoding/mixed.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <span>
#include <vector>

namespace gacha::benchmarks::engineering {

/**
 * @brief Three-Bar Truss Design Problem (2 continuous vars in [0, 1]^2, 3 inequality constraints).
 *        Known optimal objective: ~263.8958434.
 */
[[nodiscard]] inline ContinuousBounds three_bar_truss_bounds() {
    return ContinuousBounds::clamp(0.0, 1.0);
}

[[nodiscard]] inline ConstrainedScore<double> three_bar_truss(std::span<const double> x) {
    gacha::detail::require(x.size() == 2, "benchmarks::engineering::three_bar_truss: dim must be 2");
    const double x1 = std::max(1e-6, x[0]);
    const double x2 = std::max(1e-6, x[1]);
    constexpr double l = 100.0;
    constexpr double p = 2.0;
    constexpr double sigma = 2.0;
    const double sq2 = std::numbers::sqrt2;

    const double obj = (2.0 * sq2 * x1 + x2) * l;
    const double denom = sq2 * x1 * x1 + 2.0 * x1 * x2;
    const double g1 = ((sq2 * x1 + x2) / denom) * p - sigma;
    const double g2 = (x2 / denom) * p - sigma;
    const double g3 = (1.0 / (sq2 * x2 + x1)) * p - sigma;

    const double viol = total_violation(std::array{g1, g2, g3});
    return {obj, viol};
}

/**
 * @brief Welded Beam Design Problem (4 continuous vars [h, l, t, b], 7 constraints).
 *        Known optimal objective: ~1.724852.
 */
[[nodiscard]] inline ContinuousBounds welded_beam_bounds() {
    return ContinuousBounds::clamp({0.1, 0.1, 0.1, 0.1}, {2.0, 10.0, 10.0, 2.0});
}

[[nodiscard]] inline ConstrainedScore<double> welded_beam(std::span<const double> x) {
    gacha::detail::require(x.size() == 4, "benchmarks::engineering::welded_beam: dim must be 4");
    const double h = std::max(1e-6, x[0]);
    const double l = std::max(1e-6, x[1]);
    const double t = std::max(1e-6, x[2]);
    const double b = std::max(1e-6, x[3]);

    constexpr double P = 6000.0;
    constexpr double L = 14.0;
    constexpr double E = 30e6;
    constexpr double G = 12e6;
    constexpr double tau_max = 13600.0;
    constexpr double sigma_max = 30000.0;
    constexpr double delta_max = 0.25;

    const double obj = 1.10471 * h * h * l + 0.04811 * t * b * (14.0 + l);

    const double tau_p = P / (std::numbers::sqrt2 * h * l);
    const double M = P * (L + l * 0.5);
    const double R = std::sqrt(0.25 * l * l + 0.25 * (h + t) * (h + t));
    const double J = 2.0 * (std::numbers::sqrt2 * h * l * (l * l / 12.0 + 0.25 * (h + t) * (h + t)));
    const double tau_pp = M * R / J;
    const double tau = std::sqrt(tau_p * tau_p + 2.0 * tau_p * tau_pp * (l / (2.0 * R)) + tau_pp * tau_pp);
    const double sigma = (6.0 * P * L) / (b * t * t);
    const double delta = (4.0 * P * L * L * L) / (E * t * t * t * b);
    const double Pc =
        (4.013 * E * std::sqrt((t * t * b * b * b * b * b * b) / 36.0) / (L * L)) *
        (1.0 - (t / (2.0 * L)) * std::sqrt(E / (4.0 * G)));

    const double g1 = (tau - tau_max) / tau_max;
    const double g2 = (sigma - sigma_max) / sigma_max;
    const double g3 = h - b;
    const double g4 = 0.10471 * h * h + 0.04811 * t * b * (14.0 + l) - 5.0;
    const double g5 = 0.125 - h;
    const double g6 = (delta - delta_max) / delta_max;
    const double g7 = (P - Pc) / P;

    return {obj, total_violation(std::array{g1, g2, g3, g4, g5, g6, g7})};
}

/**
 * @brief Mixed-Integer Pressure Vessel Design Problem:
 *        discrete: [Ts_mult, Th_mult] in [1, 99] (multiples of 0.0625 in),
 *        continuous: [R in [10, 200], L in [10, 200]]. Known optimum ~6059.7143.
 */
[[nodiscard]] inline encoding::MixedSpace pressure_vessel_space() {
    return encoding::MixedSpace{
        encoding::ContinuousSpace::from_bounds(
            2, ContinuousBounds::clamp({10.0, 10.0}, {200.0, 200.0})),
        {{1, 99}, {1, 99}},
    };
}

[[nodiscard]] inline ConstrainedScore<double> pressure_vessel(const encoding::MixedGenome &g) {
    gacha::detail::require(g.continuous.size() == 2 && g.discrete.size() == 2,
                           "benchmarks::engineering::pressure_vessel: invalid MixedGenome dims");
    const double Ts = 0.0625 * static_cast<double>(g.discrete[0]);
    const double Th = 0.0625 * static_cast<double>(g.discrete[1]);
    const double R = g.continuous[0];
    const double L = g.continuous[1];

    const double obj = 0.6224 * Ts * R * L + 1.7781 * Th * R * R +
                       3.1661 * Ts * Ts * L + 19.84 * Ts * Ts * R;
    const double g1 = -Ts + 0.0193 * R;
    const double g2 = -Th + 0.00954 * R;
    const double g3 = -std::numbers::pi * R * R * L - (4.0 / 3.0) * std::numbers::pi * R * R * R + 1296000.0;
    const double g4 = L - 240.0;

    return {obj, total_violation(std::array{g1, g2, g3 / 1e5, g4})};
}

/**
 * @brief Binh and Korn Constrained Bi-Objective Problem (x in [0, 5], y in [0, 3]).
 */
[[nodiscard]] inline ContinuousBounds binh_korn_bounds() {
    return ContinuousBounds::clamp({0.0, 0.0}, {5.0, 3.0});
}

[[nodiscard]] inline ConstrainedObjectives binh_korn(std::span<const double> x) {
    gacha::detail::require(x.size() == 2, "benchmarks::engineering::binh_korn: dim must be 2");
    const double x1 = x[0];
    const double x2 = x[1];
    const double f1 = 4.0 * x1 * x1 + 4.0 * x2 * x2;
    const double f2 = (x1 - 5.0) * (x1 - 5.0) + (x2 - 5.0) * (x2 - 5.0);
    const double g1 = (x1 - 5.0) * (x1 - 5.0) + x2 * x2 - 25.0;
    const double g2 = 7.7 - (x1 - 8.0) * (x1 - 8.0) - (x2 + 3.0) * (x2 + 3.0);
    return {{f1, f2}, total_violation(std::array{g1, g2})};
}

/**
 * @brief Srinivas & Deb (SRN) Constrained Bi-Objective Problem (x, y in [-20, 20]).
 */
[[nodiscard]] inline ContinuousBounds srn_bounds() {
    return ContinuousBounds::clamp(-20.0, 20.0);
}

[[nodiscard]] inline ConstrainedObjectives srn(std::span<const double> x) {
    gacha::detail::require(x.size() == 2, "benchmarks::engineering::srn: dim must be 2");
    const double x1 = x[0];
    const double x2 = x[1];
    const double f1 = 2.0 + (x1 - 2.0) * (x1 - 2.0) + (x2 - 1.0) * (x2 - 1.0);
    const double f2 = 9.0 * x1 - (x2 - 1.0) * (x2 - 1.0);
    const double g1 = x1 * x1 + x2 * x2 - 225.0;
    const double g2 = x1 - 3.0 * x2 + 10.0;
    return {{f1, f2}, total_violation(std::array{g1, g2})};
}

} // namespace gacha::benchmarks::engineering
