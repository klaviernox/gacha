#pragma once

#include "validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace gacha {

enum class BoundaryMode {
    Unconstrained,
    Clamp,
    Reflect,
};

/**
 * @brief Box boundary configuration for continuous optimization variables.
 *
 * Supports both uniform scalar bounds `[low, high]^dim` (zero heap allocation)
 * and per-dimension heterogeneous bounds `[low_vec[d], high_vec[d]]`.
 */
struct ContinuousBounds {
    double low = 0.0;
    double high = 0.0;
    BoundaryMode mode = BoundaryMode::Unconstrained;
    std::vector<double> low_vec{};
    std::vector<double> high_vec{};

    [[nodiscard]] static ContinuousBounds unconstrained() noexcept { return {}; }

    [[nodiscard]] static ContinuousBounds clamp(double lo, double hi) noexcept {
        return {lo, hi, BoundaryMode::Clamp, {}, {}};
    }

    [[nodiscard]] static ContinuousBounds reflect(double lo, double hi) noexcept {
        return {lo, hi, BoundaryMode::Reflect, {}, {}};
    }

    [[nodiscard]] static ContinuousBounds clamp(std::vector<double> lows,
                                                std::vector<double> highs) {
        return {0.0, 0.0, BoundaryMode::Clamp, std::move(lows), std::move(highs)};
    }

    [[nodiscard]] static ContinuousBounds reflect(std::vector<double> lows,
                                                  std::vector<double> highs) {
        return {0.0, 0.0, BoundaryMode::Reflect, std::move(lows), std::move(highs)};
    }

    [[nodiscard]] bool is_per_dimension() const noexcept {
        return !low_vec.empty() || !high_vec.empty();
    }

    [[nodiscard]] double low_at(std::size_t d) const noexcept {
        return low_vec.empty() ? low : low_vec[d];
    }

    [[nodiscard]] double high_at(std::size_t d) const noexcept {
        return high_vec.empty() ? high : high_vec[d];
    }

    void validate(std::size_t dimension) const {
        if (mode == BoundaryMode::Unconstrained && !is_per_dimension()) {
            return;
        }
        if (is_per_dimension()) {
            detail::require(low_vec.size() == dimension && high_vec.size() == dimension,
                            "ContinuousBounds: per-dimension bound vector size mismatch");
            for (std::size_t d = 0; d < dimension; ++d) {
                detail::require(low_vec[d] <= high_vec[d],
                                "ContinuousBounds: low_vec[d] must be <= high_vec[d]");
            }
        } else {
            detail::require(low <= high, "ContinuousBounds: low must be <= high");
        }
    }
};

namespace detail {

/**
 * @brief Fast-path boundary enforcement assuming @p bounds and @p velocity were already validated.
 */
inline void apply_bounds_unchecked(std::span<double> position,
                                   const ContinuousBounds &bounds,
                                   std::span<double> velocity = {}) noexcept {
    if (bounds.mode == BoundaryMode::Unconstrained) {
        return;
    }
    const std::size_t dim = position.size();
    const bool has_velocity = !velocity.empty();

    if (bounds.mode == BoundaryMode::Clamp) {
        for (std::size_t d = 0; d < dim; ++d) {
            const double lo = bounds.low_at(d);
            const double hi = bounds.high_at(d);
            if (!std::isfinite(position[d])) {
                position[d] = lo + 0.5 * (hi - lo);
                if (has_velocity) {
                    velocity[d] = 0.0;
                }
            } else if (position[d] < lo) {
                position[d] = lo;
                if (has_velocity && velocity[d] < 0.0) {
                    velocity[d] = 0.0;
                }
            } else if (position[d] > hi) {
                position[d] = hi;
                if (has_velocity && velocity[d] > 0.0) {
                    velocity[d] = 0.0;
                }
            }
        }
        return;
    }

    // Reflect mode
    for (std::size_t d = 0; d < dim; ++d) {
        const double lo = bounds.low_at(d);
        const double hi = bounds.high_at(d);
        const double span = hi - lo;
        if (span <= 0.0) {
            position[d] = lo;
            if (has_velocity) {
                velocity[d] = 0.0;
            }
            continue;
        }
        double x = position[d];
        if (!std::isfinite(x)) {
            position[d] = lo + 0.5 * span;
            if (has_velocity) {
                velocity[d] = 0.0;
            }
            continue;
        }
        if (x >= lo && x <= hi) {
            continue;
        }
        const double two_span = 2.0 * span;
        double offset = std::fmod(x - lo, two_span);
        if (offset < 0.0) {
            offset += two_span;
        }
        position[d] = (offset <= span) ? (lo + offset) : (hi - (offset - span));
        if (has_velocity) {
            velocity[d] = -velocity[d];
        }
    }
}

} // namespace detail

/**
 * @brief Enforces @p bounds on a continuous position span, optionally adjusting @p velocity.
 */
inline void apply_bounds(std::span<double> position,
                         const ContinuousBounds &bounds,
                         std::span<double> velocity = {}) {
    if (bounds.mode == BoundaryMode::Unconstrained) {
        return;
    }
    const std::size_t dim = position.size();
    bounds.validate(dim);

    if (!velocity.empty()) {
        detail::require(velocity.size() == dim,
                        "apply_bounds: velocity dimension must match position");
    }
    detail::apply_bounds_unchecked(position, bounds, velocity);
}

/**
 * @brief Pointer-velocity overload retained for convenient optional velocity adjustment.
 */
inline void apply_bounds(std::span<double> position,
                         const ContinuousBounds &bounds,
                         std::vector<double> *velocity) {
    apply_bounds(position, bounds,
                 velocity != nullptr ? std::span<double>{*velocity} : std::span<double>{});
}

} // namespace gacha
