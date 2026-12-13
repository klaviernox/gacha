#pragma once

#include "../core/pareto.hpp"
#include "../core/validation.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <ranges>
#include <span>
#include <vector>

namespace gacha::benchmarks {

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
 * @brief Griewank multimodal function: global min 0 at x = 0. Domain: [-600, 600].
 */
[[nodiscard]] inline double griewank(std::span<const double> x) {
    detail::require(!x.empty(), "benchmarks::griewank: dimension must be >= 1");
    double sum_sq = 0.0;
    double prod_cos = 1.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        sum_sq += (x[i] * x[i]) / 4000.0;
        prod_cos *= std::cos(x[i] / std::sqrt(static_cast<double>(i + 1)));
    }
    return sum_sq - prod_cos + 1.0;
}

/**
 * @brief Schwefel deceptive multimodal function: global min 0 near (420.9687, ..., 420.9687).
 *        Domain: [-500, 500].
 */
[[nodiscard]] inline double schwefel(std::span<const double> x) {
    detail::require(!x.empty(), "benchmarks::schwefel: dimension must be >= 1");
    constexpr double kBias = 418.9828872724337998;
    double sum = 0.0;
    for (double v : x) {
        sum += v * std::sin(std::sqrt(std::abs(v)));
    }
    return kBias * static_cast<double>(x.size()) - sum;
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

/**
 * @brief Generates @p num_points uniformly sampled points on ZDT1's analytical Pareto front.
 */
[[nodiscard]] inline std::vector<pareto::CostVector> zdt1_reference_front(int num_points = 200) {
    detail::require(num_points >= 2, "benchmarks::zdt1_reference_front: num_points must be >= 2");
    std::vector<pareto::CostVector> front;
    front.reserve(static_cast<std::size_t>(num_points));
    for (int i = 0; i < num_points; ++i) {
        const double f1 = static_cast<double>(i) / static_cast<double>(num_points - 1);
        front.push_back({f1, 1.0 - std::sqrt(f1)});
    }
    return front;
}

/**
 * @brief Generates filtered non-dominated points on ZDT3's disconnected analytical Pareto front.
 */
[[nodiscard]] inline std::vector<pareto::CostVector> zdt3_reference_front(int num_samples = 500) {
    detail::require(num_samples >= 10, "benchmarks::zdt3_reference_front: num_samples must be >= 10");
    constexpr double kTenPi = 10.0 * std::numbers::pi;
    std::vector<pareto::CostVector> raw;
    raw.reserve(static_cast<std::size_t>(num_samples));
    for (int i = 0; i < num_samples; ++i) {
        const double f1 = static_cast<double>(i) / static_cast<double>(num_samples - 1);
        const double f2 = 1.0 - std::sqrt(f1) - f1 * std::sin(kTenPi * f1);
        raw.push_back({f1, f2});
    }
    return pareto::filter_nondominated(raw);
}

namespace detail {

inline void generate_simplex_lattice_rec(int m,
                                         int divisions,
                                         int remaining,
                                         int idx,
                                         std::vector<double> &cur,
                                         std::vector<pareto::CostVector> &out) {
    if (idx == m - 1) {
        cur[static_cast<std::size_t>(idx)] =
            static_cast<double>(remaining) / static_cast<double>(divisions);
        out.push_back(cur);
        return;
    }
    for (int v = 0; v <= remaining; ++v) {
        cur[static_cast<std::size_t>(idx)] =
            static_cast<double>(v) / static_cast<double>(divisions);
        generate_simplex_lattice_rec(m, divisions, remaining - v, idx + 1, cur, out);
    }
}

} // namespace detail

/**
 * @brief Generates Das-Dennis uniform simplex lattice vectors in `[0, 1]^m` summing to 1.
 */
[[nodiscard]] inline std::vector<pareto::CostVector> simplex_lattice(int num_objectives,
                                                                     int divisions) {
    gacha::detail::require(num_objectives >= 2,
                           "benchmarks::simplex_lattice: num_objectives must be >= 2");
    gacha::detail::require(divisions >= 1, "benchmarks::simplex_lattice: divisions must be >= 1");
    std::vector<pareto::CostVector> weights;
    std::vector<double> cur(static_cast<std::size_t>(num_objectives), 0.0);
    detail::generate_simplex_lattice_rec(num_objectives, divisions, divisions, 0, cur, weights);
    return weights;
}

/**
 * @brief DTLZ1 scalable multi-objective benchmark (linear hyperplane Pareto front sum(f_i) = 0.5).
 *        Domain: [0, 1]^n with n >= num_objectives.
 */
[[nodiscard]] inline std::vector<double> dtlz1(std::span<const double> x, int num_objectives = 3) {
    gacha::detail::require(num_objectives >= 2, "benchmarks::dtlz1: num_objectives must be >= 2");
    gacha::detail::require(static_cast<int>(x.size()) >= num_objectives,
                           "benchmarks::dtlz1: dimension must be >= num_objectives");
    constexpr double kTwentyPi = 20.0 * std::numbers::pi;
    const int k = static_cast<int>(x.size()) - num_objectives + 1;
    double g = 0.0;
    for (int i = num_objectives - 1; i < static_cast<int>(x.size()); ++i) {
        const double d = x[static_cast<std::size_t>(i)] - 0.5;
        g += d * d - std::cos(kTwentyPi * d);
    }
    g = 100.0 * (static_cast<double>(k) + g);

    std::vector<double> f(static_cast<std::size_t>(num_objectives), 0.5 * (1.0 + g));
    for (int m = 0; m < num_objectives; ++m) {
        const int prod_len = num_objectives - 1 - m;
        for (int j = 0; j < prod_len; ++j) {
            f[static_cast<std::size_t>(m)] *= x[static_cast<std::size_t>(j)];
        }
        if (m > 0) {
            f[static_cast<std::size_t>(m)] *= (1.0 - x[static_cast<std::size_t>(prod_len)]);
        }
    }
    return f;
}

/**
 * @brief DTLZ2 scalable multi-objective benchmark (spherical Pareto front sum(f_i^2) = 1).
 *        Domain: [0, 1]^n with n >= num_objectives.
 */
[[nodiscard]] inline std::vector<double> dtlz2(std::span<const double> x, int num_objectives = 3) {
    gacha::detail::require(num_objectives >= 2, "benchmarks::dtlz2: num_objectives must be >= 2");
    gacha::detail::require(static_cast<int>(x.size()) >= num_objectives,
                           "benchmarks::dtlz2: dimension must be >= num_objectives");
    constexpr double kHalfPi = 0.5 * std::numbers::pi;
    double g = 0.0;
    for (int i = num_objectives - 1; i < static_cast<int>(x.size()); ++i) {
        const double d = x[static_cast<std::size_t>(i)] - 0.5;
        g += d * d;
    }

    std::vector<double> f(static_cast<std::size_t>(num_objectives), 1.0 + g);
    for (int m = 0; m < num_objectives; ++m) {
        const int cos_len = num_objectives - 1 - m;
        for (int j = 0; j < cos_len; ++j) {
            f[static_cast<std::size_t>(m)] *= std::cos(x[static_cast<std::size_t>(j)] * kHalfPi);
        }
        if (m > 0) {
            f[static_cast<std::size_t>(m)] *=
                std::sin(x[static_cast<std::size_t>(cos_len)] * kHalfPi);
        }
    }
    return f;
}

[[nodiscard]] inline std::vector<double> dtlz1_3d(std::span<const double> x) {
    return dtlz1(x, 3);
}

[[nodiscard]] inline std::vector<double> dtlz2_3d(std::span<const double> x) {
    return dtlz2(x, 3);
}

[[nodiscard]] inline std::vector<pareto::CostVector> dtlz1_reference_front(int num_objectives = 3,
                                                                           int divisions = 12) {
    auto front = simplex_lattice(num_objectives, divisions);
    for (auto &pt : front) {
        for (double &v : pt) {
            v *= 0.5;
        }
    }
    return front;
}

[[nodiscard]] inline std::vector<pareto::CostVector> dtlz2_reference_front(int num_objectives = 3,
                                                                           int divisions = 12) {
    auto front = simplex_lattice(num_objectives, divisions);
    for (auto &pt : front) {
        double norm2 = 0.0;
        for (double v : pt) {
            norm2 += v * v;
        }
        const double inv_norm = (norm2 > 0.0) ? (1.0 / std::sqrt(norm2)) : 0.0;
        for (double &v : pt) {
            v *= inv_norm;
        }
    }
    return front;
}

} // namespace gacha::benchmarks
