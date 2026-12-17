#pragma once

#include "../core/pareto.hpp"
#include "../core/result.hpp"
#include "../core/validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <ranges>
#include <span>
#include <vector>

namespace gacha::metrics {

template <std::ranges::sized_range Range>
    requires requires(const std::ranges::range_value_t<Range> &s) {
        { s.objectives } -> std::convertible_to<pareto::CostVector>;
    }
[[nodiscard]] inline std::vector<pareto::CostVector> extract_objectives(const Range &front) {
    std::vector<pareto::CostVector> pts;
    pts.reserve(std::ranges::size(front));
    for (const auto &sol : front) {
        pts.push_back(sol.objectives);
    }
    return pts;
}

namespace detail {

[[nodiscard]] inline double euclidean_distance(std::span<const double> a,
                                               std::span<const double> b) {
    gacha::detail::require(a.size() == b.size() && !a.empty(),
                           "metrics: objective vector dimension mismatch");
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        sum += d * d;
    }
    return std::sqrt(sum);
}

[[nodiscard]] inline double igd_plus_distance(std::span<const double> approx,
                                              std::span<const double> ref) {
    gacha::detail::require(approx.size() == ref.size() && !ref.empty(),
                           "metrics::igd_plus: objective vector dimension mismatch");
    double sum = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = std::max(0.0, approx[i] - ref[i]);
        sum += d * d;
    }
    return std::sqrt(sum);
}

} // namespace detail

/**
 * @brief Exact 2D Hypervolume indicator (minimization) via O(N log N) sweep line.
 *        Points not strictly dominated by @p ref_point are excluded.
 */
[[nodiscard]] inline double hypervolume_2d(std::span<const pareto::CostVector> front,
                                           std::span<const double> ref_point) {
    gacha::detail::require(ref_point.size() == 2,
                           "metrics::hypervolume_2d: ref_point must have size 2");
    std::vector<pareto::CostVector> bounded;
    bounded.reserve(front.size());
    for (const auto &p : front) {
        gacha::detail::require(p.size() == 2, "metrics::hypervolume_2d: front points must have size 2");
        if (p[0] < ref_point[0] && p[1] < ref_point[1]) {
            bounded.push_back(p);
        }
    }
    if (bounded.empty()) {
        return 0.0;
    }

    auto nd = pareto::filter_nondominated(bounded);
    // Filter already sorted ascending in f1 (and descending in f2 for non-dominated 2D points).
    double hv = 0.0;
    double cur_y = ref_point[1];
    for (std::size_t i = 0; i < nd.size(); ++i) {
        const double width = ref_point[0] - nd[i][0];
        const double height = std::max(0.0, cur_y - nd[i][1]);
        hv += width * height;
        cur_y = std::min(cur_y, nd[i][1]);
    }
    return hv;
}

/**
 * @brief Hypervolume indicator for arbitrary objective dimension M >= 2 (minimization).
 *        Uses exact 2D sweep for M == 2 and deterministic Monte Carlo integration for M >= 3.
 */
[[nodiscard]] inline double hypervolume(std::span<const pareto::CostVector> front,
                                        std::span<const double> ref_point,
                                        std::size_t mc_samples = 100000,
                                        std::uint32_t seed = 42) {
    const std::size_t m = ref_point.size();
    gacha::detail::require(m >= 2, "metrics::hypervolume: ref_point dimension must be >= 2");
    if (m == 2) {
        return hypervolume_2d(front, ref_point);
    }
    gacha::detail::require(mc_samples > 0, "metrics::hypervolume: mc_samples must be > 0");

    std::vector<pareto::CostVector> bounded;
    bounded.reserve(front.size());
    std::vector<double> ideal(m, std::numeric_limits<double>::infinity());

    for (const auto &p : front) {
        gacha::detail::require(p.size() == m, "metrics::hypervolume: objective dimension mismatch");
        bool strictly_better = true;
        for (std::size_t k = 0; k < m; ++k) {
            if (p[k] >= ref_point[k]) {
                strictly_better = false;
                break;
            }
        }
        if (strictly_better) {
            for (std::size_t k = 0; k < m; ++k) {
                ideal[k] = std::min(ideal[k], p[k]);
            }
            bounded.push_back(p);
        }
    }
    if (bounded.empty()) {
        return 0.0;
    }

    double box_vol = 1.0;
    for (std::size_t k = 0; k < m; ++k) {
        box_vol *= (ref_point[k] - ideal[k]);
    }
    if (box_vol <= 0.0) {
        return 0.0;
    }

    auto nd = pareto::filter_nondominated(bounded);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
    std::vector<double> sample(m);
    std::size_t hits = 0;

    for (std::size_t s = 0; s < mc_samples; ++s) {
        for (std::size_t k = 0; k < m; ++k) {
            sample[k] = ideal[k] + unit_dist(rng) * (ref_point[k] - ideal[k]);
        }
        for (const auto &p : nd) {
            bool dominated = true;
            for (std::size_t k = 0; k < m; ++k) {
                if (p[k] > sample[k]) {
                    dominated = false;
                    break;
                }
            }
            if (dominated) {
                ++hits;
                break;
            }
        }
    }
    return box_vol * static_cast<double>(hits) / static_cast<double>(mc_samples);
}

/**
 * @brief Generational Distance (GD, p=2): RMS Euclidean distance from approximation to reference front.
 */
[[nodiscard]] inline double gd(std::span<const pareto::CostVector> front,
                               std::span<const pareto::CostVector> reference_front) {
    gacha::detail::require(!front.empty() && !reference_front.empty(),
                           "metrics::gd: fronts must not be empty");
    double sum_sq = 0.0;
    for (const auto &a : front) {
        double min_d = std::numeric_limits<double>::infinity();
        for (const auto &r : reference_front) {
            min_d = std::min(min_d, detail::euclidean_distance(a, r));
        }
        sum_sq += min_d * min_d;
    }
    return std::sqrt(sum_sq / static_cast<double>(front.size()));
}

/**
 * @brief Inverted Generational Distance (IGD, p=2): mean distance from reference points to front.
 */
[[nodiscard]] inline double igd(std::span<const pareto::CostVector> front,
                                std::span<const pareto::CostVector> reference_front) {
    gacha::detail::require(!front.empty() && !reference_front.empty(),
                           "metrics::igd: fronts must not be empty");
    double sum = 0.0;
    for (const auto &r : reference_front) {
        double min_d = std::numeric_limits<double>::infinity();
        for (const auto &a : front) {
            min_d = std::min(min_d, detail::euclidean_distance(a, r));
        }
        sum += min_d;
    }
    return sum / static_cast<double>(reference_front.size());
}

/**
 * @brief Modified Inverted Generational Distance (IGD+, weakly Pareto-compliant).
 */
[[nodiscard]] inline double igd_plus(std::span<const pareto::CostVector> front,
                                     std::span<const pareto::CostVector> reference_front) {
    gacha::detail::require(!front.empty() && !reference_front.empty(),
                           "metrics::igd_plus: fronts must not be empty");
    double sum = 0.0;
    for (const auto &r : reference_front) {
        double min_d = std::numeric_limits<double>::infinity();
        for (const auto &a : front) {
            min_d = std::min(min_d, detail::igd_plus_distance(a, r));
        }
        sum += min_d;
    }
    return sum / static_cast<double>(reference_front.size());
}

/**
 * @brief Schott's Spacing metric measuring uniformity of distribution along the Pareto front.
 */
[[nodiscard]] inline double spacing(std::span<const pareto::CostVector> front) {
    if (front.size() <= 2) {
        return 0.0;
    }
    const std::size_t n = front.size();
    const std::size_t m = front.front().size();
    std::vector<double> d_min(n, std::numeric_limits<double>::infinity());

    for (std::size_t i = 0; i < n; ++i) {
        gacha::detail::require(front[i].size() == m, "metrics::spacing: objective dimension mismatch");
        for (std::size_t j = 0; j < n; ++j) {
            if (i == j) {
                continue;
            }
            double l1 = 0.0;
            for (std::size_t k = 0; k < m; ++k) {
                l1 += std::abs(front[i][k] - front[j][k]);
            }
            d_min[i] = std::min(d_min[i], l1);
        }
    }

    const double mean_d = std::accumulate(d_min.begin(), d_min.end(), 0.0) / static_cast<double>(n);
    double var_sum = 0.0;
    for (double d : d_min) {
        const double diff = d - mean_d;
        var_sum += diff * diff;
    }
    return std::sqrt(var_sum / static_cast<double>(n - 1));
}

/**
 * @brief Deb's Spread (Delta) metric for 2D Pareto fronts (smaller is more uniform/wider).
 */
[[nodiscard]] inline double spread(std::span<const pareto::CostVector> front,
                                   std::span<const pareto::CostVector> reference_front) {
    gacha::detail::require(front.size() >= 2 && reference_front.size() >= 2,
                           "metrics::spread: fronts must contain at least 2 points");
    for (const auto &p : front) {
        gacha::detail::require(p.size() == 2, "metrics::spread: only 2D fronts are supported");
    }
    for (const auto &p : reference_front) {
        gacha::detail::require(p.size() == 2, "metrics::spread: only 2D reference fronts are supported");
    }
    auto nd = pareto::filter_nondominated(front);
    auto ref = pareto::filter_nondominated(reference_front);
    if (nd.size() < 2) {
        return 1.0;
    }

    const double d_f = detail::euclidean_distance(nd.front(), ref.front());
    const double d_l = detail::euclidean_distance(nd.back(), ref.back());

    std::vector<double> adj_dist;
    adj_dist.reserve(nd.size() - 1);
    for (std::size_t i = 0; i + 1 < nd.size(); ++i) {
        adj_dist.push_back(detail::euclidean_distance(nd[i], nd[i + 1]));
    }
    const double d_bar =
        std::accumulate(adj_dist.begin(), adj_dist.end(), 0.0) / static_cast<double>(adj_dist.size());
    double dev_sum = 0.0;
    for (double d : adj_dist) {
        dev_sum += std::abs(d - d_bar);
    }

    const double denom = d_f + d_l + static_cast<double>(adj_dist.size()) * d_bar;
    if (denom <= 1e-12) {
        return 0.0;
    }
    return (d_f + d_l + dev_sum) / denom;
}

} // namespace gacha::metrics
