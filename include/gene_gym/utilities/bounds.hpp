#pragma once

#include "validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace gene_gym {

enum class BoundaryMode {
    Unconstrained,
    Clamp,
    Reflect,
};

/**
 * @brief Box boundary configuration for continuous optimization variables.
 */
struct ContinuousBounds {
    double low = 0.0;
    double high = 0.0;
    BoundaryMode mode = BoundaryMode::Unconstrained;

    [[nodiscard]] static constexpr ContinuousBounds unconstrained() noexcept { return {}; }

    [[nodiscard]] static constexpr ContinuousBounds clamp(double lo, double hi) noexcept {
        return {lo, hi, BoundaryMode::Clamp};
    }

    [[nodiscard]] static constexpr ContinuousBounds reflect(double lo, double hi) noexcept {
        return {lo, hi, BoundaryMode::Reflect};
    }
};

/**
 * @brief Enforces @p bounds on a continuous position span, optionally adjusting @p velocity.
 */
inline void apply_bounds(std::span<double> position,
                         const ContinuousBounds &bounds,
                         std::span<double> velocity = {}) {
    if (bounds.mode == BoundaryMode::Unconstrained) {
        return;
    }
    detail::require(bounds.low <= bounds.high, "apply_bounds: bounds.low must be <= bounds.high");
    const bool has_velocity = !velocity.empty();
    if (has_velocity) {
        detail::require(velocity.size() == position.size(),
                        "apply_bounds: velocity dimension must match position");
    }

    const std::size_t dim = position.size();
    const double lo = bounds.low;
    const double hi = bounds.high;

    if (bounds.mode == BoundaryMode::Clamp) {
        for (std::size_t d = 0; d < dim; ++d) {
            if (position[d] < lo) {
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
    const double span = hi - lo;
    if (span <= 0.0) {
        std::ranges::fill(position, lo);
        if (has_velocity) {
            std::ranges::fill(velocity, 0.0);
        }
        return;
    }

    const double two_span = 2.0 * span;
    for (std::size_t d = 0; d < dim; ++d) {
        double x = position[d];
        if (x >= lo && x <= hi) {
            continue;
        }
        double offset = std::fmod(x - lo, two_span);
        if (offset < 0.0) {
            offset += two_span;
        }
        if (offset <= span) {
            position[d] = lo + offset;
        } else {
            position[d] = hi - (offset - span);
        }
        if (has_velocity) {
            velocity[d] = -velocity[d];
        }
    }
}

/**
 * @brief Pointer-velocity overload retained for convenient optional velocity adjustment.
 */
inline void apply_bounds(std::span<double> position,
                         const ContinuousBounds &bounds,
                         std::vector<double> *velocity) {
    apply_bounds(position, bounds, velocity != nullptr ? std::span<double>{*velocity} : std::span<double>{});
}

} // namespace gene_gym
