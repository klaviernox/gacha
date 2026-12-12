#pragma once

#include "validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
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

    static ContinuousBounds unconstrained() noexcept { return {}; }

    static ContinuousBounds clamp(double lo, double hi) noexcept {
        return {lo, hi, BoundaryMode::Clamp};
    }

    static ContinuousBounds reflect(double lo, double hi) noexcept {
        return {lo, hi, BoundaryMode::Reflect};
    }
};

/**
 * @brief Enforces @p bounds on a continuous position vector, optionally adjusting @p velocity.
 */
inline void apply_bounds(std::vector<double> &position,
                         const ContinuousBounds &bounds,
                         std::vector<double> *velocity = nullptr) {
    if (bounds.mode == BoundaryMode::Unconstrained) {
        return;
    }
    detail::require(bounds.low <= bounds.high, "apply_bounds: bounds.low must be <= bounds.high");

    const std::size_t dim = position.size();
    const double lo = bounds.low;
    const double hi = bounds.high;

    if (bounds.mode == BoundaryMode::Clamp) {
        for (std::size_t d = 0; d < dim; ++d) {
            if (position[d] < lo) {
                position[d] = lo;
                if (velocity != nullptr && (*velocity)[d] < 0.0) {
                    (*velocity)[d] = 0.0;
                }
            } else if (position[d] > hi) {
                position[d] = hi;
                if (velocity != nullptr && (*velocity)[d] > 0.0) {
                    (*velocity)[d] = 0.0;
                }
            }
        }
        return;
    }

    // Reflect mode
    const double span = hi - lo;
    if (span <= 0.0) {
        for (std::size_t d = 0; d < dim; ++d) {
            position[d] = lo;
            if (velocity != nullptr) {
                (*velocity)[d] = 0.0;
            }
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
        if (velocity != nullptr) {
            (*velocity)[d] = -(*velocity)[d];
        }
    }
}

} // namespace gene_gym
