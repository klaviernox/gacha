#pragma once

#include "../core/bounds.hpp"
#include "../core/validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <span>
#include <vector>

namespace gacha::encoding {

/**
 * @brief Continuous decision space descriptor supporting uniform and per-dimension bounds.
 */
struct ContinuousSpace {
    int dimension = 0;
    double init_low = -5.0;
    double init_high = 5.0;
    ContinuousBounds bounds{};

    [[nodiscard]] static ContinuousSpace from_bounds(int dim, const ContinuousBounds &b) {
        detail::require(dim > 0, "ContinuousSpace: dimension must be > 0");
        b.validate(static_cast<std::size_t>(dim));
        return ContinuousSpace{dim, b.low, b.high, b};
    }

    void validate() const {
        detail::require(dimension > 0, "ContinuousSpace: dimension must be > 0");
        if (bounds.is_per_dimension()) {
            bounds.validate(static_cast<std::size_t>(dimension));
        } else {
            detail::require(init_low < init_high,
                            "ContinuousSpace: init_low must be < init_high");
            bounds.validate(static_cast<std::size_t>(dimension));
        }
    }

    [[nodiscard]] double low_at(std::size_t d) const noexcept {
        return bounds.is_per_dimension() ? bounds.low_at(d) : init_low;
    }

    [[nodiscard]] double high_at(std::size_t d) const noexcept {
        return bounds.is_per_dimension() ? bounds.high_at(d) : init_high;
    }

    [[nodiscard]] double bound_low_at(std::size_t d) const noexcept {
        return (bounds.mode != BoundaryMode::Unconstrained || bounds.is_per_dimension())
                   ? bounds.low_at(d)
                   : init_low;
    }

    [[nodiscard]] double bound_high_at(std::size_t d) const noexcept {
        return (bounds.mode != BoundaryMode::Unconstrained || bounds.is_per_dimension())
                   ? bounds.high_at(d)
                   : init_high;
    }
};

/**
 * @brief Samples a random continuous vector inside @p space and applies @p space.bounds.
 */
inline void sample_continuous(std::span<double> out,
                              const ContinuousSpace &space,
                              std::mt19937 &rng) {
    for (std::size_t d = 0; d < out.size(); ++d) {
        const double lo = space.low_at(d);
        const double hi = space.high_at(d);
        std::uniform_real_distribution<double> dist(lo, hi);
        out[d] = dist(rng);
    }
    apply_bounds(out, space.bounds);
}

[[nodiscard]] inline std::vector<double> random_continuous(const ContinuousSpace &space,
                                                           std::mt19937 &rng) {
    std::vector<double> x(static_cast<std::size_t>(space.dimension));
    sample_continuous(x, space, rng);
    return x;
}

/**
 * @brief Simulated Binary Crossover (SBX) supporting heterogeneous bounds per dimension.
 */
[[nodiscard]] inline std::vector<double> sbx_crossover(std::span<const double> p1,
                                                       std::span<const double> p2,
                                                       const ContinuousSpace &space,
                                                       double eta_c,
                                                       std::mt19937 &rng) {
    const std::size_t dim = p1.size();
    std::vector<double> child(dim);
    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

    for (std::size_t i = 0; i < dim; ++i) {
        if (unit_dist(rng) > 0.5 || std::fabs(p1[i] - p2[i]) <= 1e-14) {
            child[i] = (unit_dist(rng) < 0.5) ? p1[i] : p2[i];
            continue;
        }

        const double lo = space.bound_low_at(i);
        const double hi = space.bound_high_at(i);
        const double y1 = std::min(p1[i], p2[i]);
        const double y2 = std::max(p1[i], p2[i]);
        const double delta = y2 - y1;
        const double u = std::clamp(unit_dist(rng), 1e-12, 1.0 - 1e-12);
        const double inv_exp = 1.0 / (eta_c + 1.0);

        auto sample_beta_q = [&](double beta) {
            const double alpha = 2.0 - std::pow(std::max(1.0, beta), -(eta_c + 1.0));
            const double thresh = 1.0 / alpha;
            if (u <= thresh) {
                return std::pow(u * alpha, inv_exp);
            }
            return std::pow(1.0 / std::max(1e-12, 2.0 - u * alpha), inv_exp);
        };

        const double beta1 = 1.0 + (2.0 * (y1 - lo) / delta);
        const double beta2 = 1.0 + (2.0 * (hi - y2) / delta);
        const double c1 = std::clamp(0.5 * ((y1 + y2) - sample_beta_q(beta1) * delta), lo, hi);
        const double c2 = std::clamp(0.5 * ((y1 + y2) + sample_beta_q(beta2) * delta), lo, hi);
        child[i] = (unit_dist(rng) < 0.5) ? c1 : c2;
    }
    apply_bounds(child, space.bounds);
    return child;
}

/**
 * @brief Bounded Polynomial Mutation supporting heterogeneous bounds per dimension.
 */
[[nodiscard]] inline std::vector<double> polynomial_mutation(std::span<const double> parent,
                                                             const ContinuousSpace &space,
                                                             double prob_per_var,
                                                             double eta_m,
                                                             std::mt19937 &rng) {
    const std::size_t dim = parent.size();
    std::vector<double> child(parent.begin(), parent.end());
    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
    const double mut_pow = 1.0 / (eta_m + 1.0);

    for (std::size_t i = 0; i < dim; ++i) {
        const double lo = space.bound_low_at(i);
        const double hi = space.bound_high_at(i);
        const double span = hi - lo;
        if (span <= 0.0 || unit_dist(rng) >= prob_per_var) {
            continue;
        }
        const double y = std::clamp(child[i], lo, hi);
        const double delta1 = (y - lo) / span;
        const double delta2 = (hi - y) / span;
        const double u = unit_dist(rng);

        double delta_q = 0.0;
        if (u <= 0.5) {
            const double xy = 1.0 - delta1;
            const double val = 2.0 * u + (1.0 - 2.0 * u) * std::pow(xy, eta_m + 1.0);
            delta_q = std::pow(std::max(0.0, val), mut_pow) - 1.0;
        } else {
            const double xy = 1.0 - delta2;
            const double val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * std::pow(xy, eta_m + 1.0);
            delta_q = 1.0 - std::pow(std::max(0.0, val), mut_pow);
        }
        child[i] = std::clamp(y + delta_q * span, lo, hi);
    }
    apply_bounds(child, space.bounds);
    return child;
}

/**
 * @brief Scalar-range convenience overload for SBX crossover.
 */
[[nodiscard]] inline std::vector<double> sbx_crossover(std::span<const double> p1,
                                                       std::span<const double> p2,
                                                       double low,
                                                       double high,
                                                       double eta_c,
                                                       std::mt19937 &rng) {
    ContinuousSpace space{static_cast<int>(p1.size()), low, high,
                          ContinuousBounds::clamp(low, high)};
    return sbx_crossover(p1, p2, space, eta_c, rng);
}

/**
 * @brief Scalar-range convenience overload for Polynomial Mutation.
 */
[[nodiscard]] inline std::vector<double> polynomial_mutation(std::span<const double> parent,
                                                             double low,
                                                             double high,
                                                             double prob_per_var,
                                                             double eta_m,
                                                             std::mt19937 &rng) {
    ContinuousSpace space{static_cast<int>(parent.size()), low, high,
                          ContinuousBounds::clamp(low, high)};
    return polynomial_mutation(parent, space, prob_per_var, eta_m, rng);
}

} // namespace gacha::encoding
