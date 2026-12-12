#pragma once

#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>

namespace gene_gym::benchmarks {

/**
 * @brief Sphere function: f(x) = sum(x_i^2), global min 0 at x = 0. Domain: [-5.12, 5.12].
 */
inline double sphere(const std::vector<double> &x) {
    double sum = 0.0;
    for (double v : x) {
        sum += v * v;
    }
    return sum;
}

/**
 * @brief Rastrigin multimodal function: global min 0 at x = 0. Domain: [-5.12, 5.12].
 */
inline double rastrigin(const std::vector<double> &x) {
    constexpr double kTwoPi = 6.28318530717958647692;
    double sum = 10.0 * static_cast<double>(x.size());
    for (double v : x) {
        sum += v * v - 10.0 * std::cos(kTwoPi * v);
    }
    return sum;
}

/**
 * @brief Rosenbrock valley function: global min 0 at x = (1, ..., 1). Domain: [-5.0, 10.0].
 */
inline double rosenbrock(const std::vector<double> &x) {
    assert(x.size() >= 2);
    double sum = 0.0;
    for (std::size_t i = 0; i + 1 < x.size(); ++i) {
        const double d1 = x[i + 1] - x[i] * x[i];
        const double d0 = 1.0 - x[i];
        sum += 100.0 * d1 * d1 + d0 * d0;
    }
    return sum;
}

/**
 * @brief Ackley multimodal function: global min 0 at x = 0. Domain: [-32.768, 32.768].
 */
inline double ackley(const std::vector<double> &x) {
    assert(!x.empty());
    constexpr double kTwoPi = 6.28318530717958647692;
    const double n = static_cast<double>(x.size());
    double sum_sq = 0.0;
    double sum_cos = 0.0;
    for (double v : x) {
        sum_sq += v * v;
        sum_cos += std::cos(kTwoPi * v);
    }
    const double term1 = -20.0 * std::exp(-0.2 * std::sqrt(sum_sq / n));
    const double term2 = -std::exp(sum_cos / n);
    return term1 + term2 + 20.0 + std::exp(1.0);
}

} // namespace gene_gym::benchmarks
