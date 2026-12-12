#pragma once

#include "validation.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <ranges>
#include <span>
#include <vector>

namespace gene_gym::benchmarks {

/**
 * @brief Sphere function: f(x) = sum(x_i^2), global min 0 at x = 0. Domain: [-5.12, 5.12].
 */
[[nodiscard]] inline double sphere(std::span<const double> x) {
    return std::ranges::fold_left(x, 0.0, [](double acc, double v) { return acc + v * v; });
}

/**
 * @brief Rastrigin multimodal function: global min 0 at x = 0. Domain: [-5.12, 5.12].
 */
[[nodiscard]] inline double rastrigin(std::span<const double> x) {
    constexpr double kTwoPi = 2.0 * std::numbers::pi;
    return std::ranges::fold_left(
        x,
        10.0 * static_cast<double>(x.size()),
        [=](double acc, double v) { return acc + v * v - 10.0 * std::cos(kTwoPi * v); });
}

/**
 * @brief Rosenbrock valley function: global min 0 at x = (1, ..., 1). Domain: [-5.0, 10.0].
 */
[[nodiscard]] inline double rosenbrock(std::span<const double> x) {
    detail::require(x.size() >= 2, "benchmarks::rosenbrock: dimension must be >= 2");
    double sum = 0.0;
    for (auto [xi, xnext] : x | std::views::adjacent<2>) {
        const double d1 = xnext - xi * xi;
        const double d0 = 1.0 - xi;
        sum += 100.0 * d1 * d1 + d0 * d0;
    }
    return sum;
}

/**
 * @brief Ackley multimodal function: global min 0 at x = 0. Domain: [-32.768, 32.768].
 */
[[nodiscard]] inline double ackley(std::span<const double> x) {
    detail::require(!x.empty(), "benchmarks::ackley: dimension must be >= 1");
    constexpr double kTwoPi = 2.0 * std::numbers::pi;
    const double n = static_cast<double>(x.size());
    double sum_sq = 0.0;
    double sum_cos = 0.0;
    for (double v : x) {
        sum_sq += v * v;
        sum_cos += std::cos(kTwoPi * v);
    }
    const double term1 = -20.0 * std::exp(-0.2 * std::sqrt(sum_sq / n));
    const double term2 = -std::exp(sum_cos / n);
    return term1 + term2 + 20.0 + std::numbers::e;
}

/**
 * @brief ZDT1 bi-objective continuous benchmark (convex front f2 = 1 - sqrt(f1)).
 *        Domain: [0, 1]^n (n >= 2).
 */
[[nodiscard]] inline std::vector<double> zdt1(std::span<const double> x) {
    detail::require(x.size() >= 2, "benchmarks::zdt1: dimension must be >= 2");
    const double f1 = x[0];
    const double tail_sum = std::ranges::fold_left(x | std::views::drop(1), 0.0, std::plus{});
    const double g = 1.0 + 9.0 * tail_sum / static_cast<double>(x.size() - 1);
    const double ratio = (g > 0.0) ? std::max(0.0, f1 / g) : 0.0;
    const double f2 = g * (1.0 - std::sqrt(ratio));
    return {f1, f2};
}

/**
 * @brief ZDT3 bi-objective continuous benchmark (disconnected front).
 *        Domain: [0, 1]^n (n >= 2).
 */
[[nodiscard]] inline std::vector<double> zdt3(std::span<const double> x) {
    detail::require(x.size() >= 2, "benchmarks::zdt3: dimension must be >= 2");
    constexpr double kTenPi = 10.0 * std::numbers::pi;
    const double f1 = x[0];
    const double tail_sum = std::ranges::fold_left(x | std::views::drop(1), 0.0, std::plus{});
    const double g = 1.0 + 9.0 * tail_sum / static_cast<double>(x.size() - 1);
    const double ratio = (g > 0.0) ? std::max(0.0, f1 / g) : 0.0;
    const double f2 = g * (1.0 - std::sqrt(ratio) - ratio * std::sin(kTenPi * f1));
    return {f1, f2};
}

} // namespace gene_gym::benchmarks
