#pragma once

#include "../core/validation.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <random>
#include <ranges>
#include <span>
#include <vector>

namespace gacha::encoding {

/**
 * @brief Integer vector decision space over `[min_val, max_val]^dimension`.
 */
struct DiscreteSpace {
    int dimension = 0;
    int min_val = 0;
    int max_val = 1;

    void validate() const {
        detail::require(dimension > 0, "DiscreteSpace: dimension must be > 0");
        detail::require(min_val <= max_val, "DiscreteSpace: min_val must be <= max_val");
    }
};

/**
 * @brief Generates a random integer vector with entries in `[min_val, max_val]`.
 */
[[nodiscard]] inline std::vector<int> random_discrete(int dimension,
                                                      int min_val,
                                                      int max_val,
                                                      std::mt19937 &rng) {
    assert(dimension > 0 && min_val <= max_val);
    std::uniform_int_distribution<int> val_dist(min_val, max_val);
    std::vector<int> genome(static_cast<std::size_t>(dimension));
    for (int &x : genome) {
        x = val_dist(rng);
    }
    return genome;
}

/**
 * @brief Single-point crossover for integer vectors of equal length.
 */
[[nodiscard]] inline std::vector<int> discrete_single_point_crossover(std::span<const int> a,
                                                                      std::span<const int> b,
                                                                      std::mt19937 &rng) {
    const int dim = static_cast<int>(a.size());
    assert(dim > 0 && static_cast<int>(b.size()) == dim);
    std::vector<int> child(a.begin(), a.end());
    std::uniform_int_distribution<int> cut_dist(0, dim - 1);
    const int cut = cut_dist(rng);
    for (int i = cut; i < dim; ++i) {
        child[i] = b[i];
    }
    return child;
}

/**
 * @brief Uniform crossover for integer vectors of equal length.
 */
[[nodiscard]] inline std::vector<int> discrete_uniform_crossover(std::span<const int> a,
                                                                 std::span<const int> b,
                                                                 std::mt19937 &rng) {
    const std::size_t dim = a.size();
    assert(dim > 0 && b.size() == dim);
    std::vector<int> child(a.begin(), a.end());
    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
    for (std::size_t i = 0; i < dim; ++i) {
        if (unit_dist(rng) < 0.5) {
            child[i] = b[i];
        }
    }
    return child;
}

/**
 * @brief Mutates one coordinate of an integer vector within `[min_val, max_val]`.
 */
[[nodiscard]] inline std::vector<int> mutate_discrete(std::span<const int> genome,
                                                      int min_val,
                                                      int max_val,
                                                      std::mt19937 &rng) {
    const int dim = static_cast<int>(genome.size());
    assert(dim > 0 && min_val <= max_val);
    std::vector<int> next(genome.begin(), genome.end());
    if (min_val == max_val) {
        return next;
    }
    std::uniform_int_distribution<int> idx_dist(0, dim - 1);
    const int idx = idx_dist(rng);
    if (max_val - min_val == 1) {
        next[idx] = (next[idx] == min_val) ? max_val : min_val;
    } else {
        std::uniform_int_distribution<int> val_dist(min_val, max_val);
        next[idx] = val_dist(rng);
    }
    return next;
}

/**
 * @brief Normalized Hamming distance in `[0, 1]` between equal-length integer vectors.
 */
[[nodiscard]] inline double normalized_hamming_distance(std::span<const int> a,
                                                        std::span<const int> b) {
    assert(a.size() == b.size() && !a.empty());
    const auto diff = std::ranges::count_if(std::views::zip(a, b), [](const auto &pair) {
        return std::get<0>(pair) != std::get<1>(pair);
    });
    return static_cast<double>(diff) / static_cast<double>(a.size());
}

} // namespace gacha::encoding
