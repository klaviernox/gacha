#pragma once

#include <cmath>
#include <numbers>

namespace gacha::sampling {

namespace detail {
inline constexpr double kInvSqrt2Pi = 0.39894228040143267793994605993438;
inline constexpr double kHalfLog2Pi = 0.91893853320467274178032973640562;
inline constexpr double kInvSqrt2 = std::numbers::sqrt2 * 0.5;
} // namespace detail

/**
 * @brief Standard normal probability density function phi(z).
 */
[[nodiscard]] inline double normal_pdf(double z) noexcept {
    return detail::kInvSqrt2Pi * std::exp(-0.5 * z * z);
}

/**
 * @brief Log of standard normal probability density function log(phi(z)).
 */
[[nodiscard]] inline double normal_log_pdf(double z) noexcept {
    return -detail::kHalfLog2Pi - 0.5 * z * z;
}

/**
 * @brief Standard normal cumulative distribution function Phi(z).
 */
[[nodiscard]] inline double normal_cdf(double z) noexcept {
    return 0.5 * std::erfc(-z * detail::kInvSqrt2);
}

/**
 * @brief Evaluates the standardized Expected Improvement factor z * Phi(z) + phi(z) >= 0.
 */
[[nodiscard]] inline double standard_ei_factor(double z) noexcept {
    if (z < -30.0) {
        return 0.0;
    }
    const double val = z * normal_cdf(z) + normal_pdf(z);
    return val > 0.0 ? val : 0.0;
}

} // namespace gacha::sampling
