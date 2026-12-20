#pragma once

#include "../../core/bounds.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/continuous.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <vector>

namespace gacha::sampling {

namespace detail {

[[nodiscard]] inline std::vector<std::size_t> first_n_primes(std::size_t count) {
    std::vector<std::size_t> primes;
    primes.reserve(count);
    std::size_t candidate = 2;
    while (primes.size() < count) {
        bool is_prime = true;
        for (std::size_t p : primes) {
            if (p * p > candidate) {
                break;
            }
            if (candidate % p == 0) {
                is_prime = false;
                break;
            }
        }
        if (is_prime) {
            primes.push_back(candidate);
        }
        ++candidate;
    }
    return primes;
}

inline void scale_unit_samples_to_space(std::vector<std::vector<double>> &samples,
                                        const encoding::ContinuousSpace &space) {
    const std::size_t dim = static_cast<std::size_t>(space.dimension);
    for (auto &pt : samples) {
        for (std::size_t d = 0; d < dim; ++d) {
            const double lo = space.low_at(d);
            const double hi = space.high_at(d);
            pt[d] = lo + pt[d] * (hi - lo);
        }
        apply_bounds(pt, space.bounds);
    }
}

} // namespace detail

/**
 * @brief Computes the Van der Corput radical inverse of @p index in integer base @p base >= 2.
 */
[[nodiscard]] inline double radical_inverse(std::size_t index, std::size_t base) {
    gacha::detail::require(base >= 2, "radical_inverse: base must be >= 2");
    double result = 0.0;
    double inv_base = 1.0 / static_cast<double>(base);
    double factor = inv_base;
    while (index > 0) {
        result += static_cast<double>(index % base) * factor;
        index /= base;
        factor *= inv_base;
    }
    return result;
}

/**
 * @brief Generates @p n_samples points in [0, 1]^@p dim via Latin Hypercube Sampling (LHS).
 */
[[nodiscard]] inline std::vector<std::vector<double>> latin_hypercube(std::size_t n_samples,
                                                                      std::size_t dim,
                                                                      std::mt19937 &rng) {
    gacha::detail::require(dim > 0, "latin_hypercube: dimension must be > 0");
    std::vector<std::vector<double>> samples(n_samples, std::vector<double>(dim, 0.0));
    if (n_samples == 0) {
        return samples;
    }

    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<std::size_t> perm(n_samples);
    std::iota(perm.begin(), perm.end(), std::size_t{0});
    const double inv_n = 1.0 / static_cast<double>(n_samples);

    for (std::size_t d = 0; d < dim; ++d) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (std::size_t i = 0; i < n_samples; ++i) {
            samples[i][d] = (static_cast<double>(perm[i]) + unit(rng)) * inv_n;
        }
    }
    return samples;
}

/**
 * @brief Generates @p n_samples LHS points scaled to @p space with bounds enforced.
 */
[[nodiscard]] inline std::vector<std::vector<double>> latin_hypercube(
    std::size_t n_samples,
    const encoding::ContinuousSpace &space,
    std::mt19937 &rng) {
    space.validate();
    auto samples = latin_hypercube(n_samples, static_cast<std::size_t>(space.dimension), rng);
    detail::scale_unit_samples_to_space(samples, space);
    return samples;
}

/**
 * @brief Generates @p n_samples deterministic Halton low-discrepancy points in [0, 1]^@p dim.
 */
[[nodiscard]] inline std::vector<std::vector<double>> halton_sequence(std::size_t n_samples,
                                                                      std::size_t dim,
                                                                      std::size_t offset = 1) {
    gacha::detail::require(dim > 0, "halton_sequence: dimension must be > 0");
    std::vector<std::vector<double>> samples(n_samples, std::vector<double>(dim, 0.0));
    if (n_samples == 0) {
        return samples;
    }

    const auto primes = detail::first_n_primes(dim);
    for (std::size_t i = 0; i < n_samples; ++i) {
        const std::size_t idx = offset + i;
        for (std::size_t d = 0; d < dim; ++d) {
            samples[i][d] = radical_inverse(idx, primes[d]);
        }
    }
    return samples;
}

/**
 * @brief Generates @p n_samples Halton points scaled to @p space with bounds enforced.
 */
[[nodiscard]] inline std::vector<std::vector<double>> halton_sequence(
    std::size_t n_samples,
    const encoding::ContinuousSpace &space,
    std::size_t offset = 1) {
    space.validate();
    auto samples = halton_sequence(n_samples, static_cast<std::size_t>(space.dimension), offset);
    detail::scale_unit_samples_to_space(samples, space);
    return samples;
}

/**
 * @brief Generates @p n_samples Cranley-Patterson randomly shifted Halton points in [0, 1]^@p dim.
 *
 * Preserves low-discrepancy coverage while enabling multi-seed randomization.
 */
[[nodiscard]] inline std::vector<std::vector<double>> randomized_halton_sequence(
    std::size_t n_samples,
    std::size_t dim,
    std::mt19937 &rng,
    std::size_t offset = 1) {
    gacha::detail::require(dim > 0, "randomized_halton_sequence: dimension must be > 0");
    auto samples = halton_sequence(n_samples, dim, offset);
    if (n_samples == 0) {
        return samples;
    }

    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<double> shift(dim);
    for (std::size_t d = 0; d < dim; ++d) {
        shift[d] = unit(rng);
    }

    for (auto &pt : samples) {
        for (std::size_t d = 0; d < dim; ++d) {
            double v = pt[d] + shift[d];
            if (v >= 1.0) {
                v -= 1.0;
            }
            pt[d] = v;
        }
    }
    return samples;
}

/**
 * @brief Generates @p n_samples randomly shifted Halton points scaled to @p space.
 */
[[nodiscard]] inline std::vector<std::vector<double>> randomized_halton_sequence(
    std::size_t n_samples,
    const encoding::ContinuousSpace &space,
    std::mt19937 &rng,
    std::size_t offset = 1) {
    space.validate();
    auto samples =
        randomized_halton_sequence(n_samples, static_cast<std::size_t>(space.dimension), rng, offset);
    detail::scale_unit_samples_to_space(samples, space);
    return samples;
}

} // namespace gacha::sampling
