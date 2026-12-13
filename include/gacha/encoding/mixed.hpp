#pragma once

#include "../core/bounds.hpp"
#include "../core/validation.hpp"
#include "continuous.hpp"
#include "discrete.hpp"

#include <algorithm>
#include <cstddef>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace gacha::encoding {

/**
 * @brief Hybrid decision vector combining continuous real variables and integer variables.
 */
struct MixedGenome {
    std::vector<double> continuous;
    std::vector<int> discrete;

    bool operator==(const MixedGenome &) const = default;
};

/**
 * @brief Mixed-integer decision space combining heterogeneous continuous bounds and
 *        per-variable integer bounds `[min_i, max_i]`.
 */
struct MixedSpace {
    ContinuousSpace continuous{};
    std::vector<std::pair<int, int>> discrete_bounds{};

    [[nodiscard]] int continuous_dim() const noexcept { return continuous.dimension; }
    [[nodiscard]] int discrete_dim() const noexcept {
        return static_cast<int>(discrete_bounds.size());
    }

    void validate() const {
        detail::require(continuous.dimension > 0 || !discrete_bounds.empty(),
                        "MixedSpace: at least one continuous or discrete variable is required");
        if (continuous.dimension > 0) {
            continuous.validate();
        }
        for (const auto &[lo, hi] : discrete_bounds) {
            detail::require(lo <= hi, "MixedSpace: discrete lower bound must be <= upper bound");
        }
    }
};

[[nodiscard]] inline MixedGenome random_mixed(const MixedSpace &space, std::mt19937 &rng) {
    MixedGenome g;
    if (space.continuous.dimension > 0) {
        g.continuous = random_continuous(space.continuous, rng);
    }
    g.discrete.reserve(space.discrete_bounds.size());
    for (const auto &[lo, hi] : space.discrete_bounds) {
        std::uniform_int_distribution<int> dist(lo, hi);
        g.discrete.push_back(dist(rng));
    }
    return g;
}

[[nodiscard]] inline MixedGenome mixed_crossover(const MixedGenome &a,
                                                 const MixedGenome &b,
                                                 const MixedSpace &space,
                                                 double eta_c,
                                                 std::mt19937 &rng) {
    MixedGenome child;
    if (space.continuous.dimension > 0) {
        child.continuous = sbx_crossover(a.continuous, b.continuous, space.continuous, eta_c, rng);
    }
    if (!space.discrete_bounds.empty()) {
        child.discrete = discrete_uniform_crossover(a.discrete, b.discrete, rng);
    }
    return child;
}

[[nodiscard]] inline MixedGenome mixed_mutate(const MixedGenome &parent,
                                              const MixedSpace &space,
                                              double cont_prob_per_var,
                                              double disc_prob_per_var,
                                              double eta_m,
                                              std::mt19937 &rng) {
    MixedGenome child = parent;
    if (space.continuous.dimension > 0) {
        child.continuous =
            polynomial_mutation(parent.continuous, space.continuous, cont_prob_per_var, eta_m, rng);
    }
    if (!space.discrete_bounds.empty()) {
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
        bool mutated_any = false;
        for (std::size_t i = 0; i < space.discrete_bounds.size(); ++i) {
            const auto [lo, hi] = space.discrete_bounds[i];
            if (lo < hi && unit_dist(rng) < disc_prob_per_var) {
                if (hi - lo == 1) {
                    child.discrete[i] = (child.discrete[i] == lo) ? hi : lo;
                } else {
                    std::uniform_int_distribution<int> val_dist(lo, hi);
                    child.discrete[i] = val_dist(rng);
                }
                mutated_any = true;
            }
        }
        if (!mutated_any && space.continuous.dimension == 0) {
            std::uniform_int_distribution<std::size_t> idx_dist(0, space.discrete_bounds.size() - 1);
            const std::size_t idx = idx_dist(rng);
            const auto [lo, hi] = space.discrete_bounds[idx];
            if (lo < hi) {
                std::uniform_int_distribution<int> val_dist(lo, hi);
                child.discrete[idx] = val_dist(rng);
            }
        }
    }
    return child;
}

[[nodiscard]] inline MixedGenome mixed_perturb(const MixedGenome &cur,
                                               const MixedSpace &space,
                                               double temp_ratio,
                                               double step_scale,
                                               std::mt19937 &rng) {
    MixedGenome next = cur;
    const std::size_t cdim = space.continuous.dimension > 0
                                 ? static_cast<std::size_t>(space.continuous.dimension)
                                 : 0;
    const std::size_t ddim = space.discrete_bounds.size();
    const std::size_t total = cdim + ddim;
    std::uniform_int_distribution<std::size_t> pick_dist(0, total - 1);
    const std::size_t idx = pick_dist(rng);

    if (idx < cdim) {
        const double span = space.continuous.high_at(idx) - space.continuous.low_at(idx);
        const double sigma = std::max(1e-12, step_scale * span * std::sqrt(std::clamp(temp_ratio, 1e-8, 1.0)));
        std::normal_distribution<double> step_dist(0.0, sigma);
        next.continuous[idx] += step_dist(rng);
        apply_bounds(next.continuous, space.continuous.bounds);
    } else {
        const std::size_t di = idx - cdim;
        const auto [lo, hi] = space.discrete_bounds[di];
        if (lo < hi) {
            if (hi - lo == 1) {
                next.discrete[di] = (next.discrete[di] == lo) ? hi : lo;
            } else {
                std::uniform_int_distribution<int> val_dist(lo, hi);
                next.discrete[di] = val_dist(rng);
            }
        }
    }
    return next;
}

} // namespace gacha::encoding
