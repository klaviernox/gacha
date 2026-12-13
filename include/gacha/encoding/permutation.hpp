#pragma once

#include "../core/validation.hpp"

#include <algorithm>
#include <cassert>
#include <numeric>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace gacha::encoding {

/**
 * @brief Permutation decision space over `{0, ..., n - 1}`.
 */
struct PermutationSpace {
    int n = 0;

    void validate() const {
        detail::require(n > 1, "PermutationSpace: n must be > 1");
    }
};

/**
 * @brief Generates a random permutation over `{0, ..., n - 1}`.
 */
[[nodiscard]] inline std::vector<int> random_permutation(int n, std::mt19937 &rng) {
    assert(n > 0);
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::ranges::shuffle(perm, rng);
    return perm;
}

/**
 * @brief In-place 2-opt subsegment reversal on indices `[i, j]` (inclusive).
 */
inline void apply_2opt_inplace(std::span<int> perm, int i, int j) {
    if (i > j) {
        std::swap(i, j);
    }
    std::reverse(perm.begin() + i, perm.begin() + j + 1);
}

/**
 * @brief Applies a 2-opt subsegment reversal on indices `[i, j]` (inclusive).
 */
[[nodiscard]] inline std::vector<int> apply_2opt(std::span<const int> perm, int i, int j) {
    std::vector<int> next(perm.begin(), perm.end());
    apply_2opt_inplace(next, i, j);
    return next;
}

/**
 * @brief Order Crossover (OX1) for permutation genomes over `{0, ..., n - 1}`.
 */
[[nodiscard]] inline std::vector<int> order_crossover(std::span<const int> a,
                                                      std::span<const int> b,
                                                      std::mt19937 &rng) {
    const int n = static_cast<int>(a.size());
    if (n <= 2) {
        return std::vector<int>(a.begin(), a.end());
    }
    std::uniform_int_distribution<int> pos_dist(0, n - 1);
    int l = pos_dist(rng);
    int r = pos_dist(rng);
    if (l > r) {
        std::swap(l, r);
    }

    std::vector<int> child(n, -1);
    std::vector<bool> used(n, false);
    for (int i = l; i <= r; ++i) {
        child[i] = a[i];
        used[a[i]] = true;
    }

    int write_pos = (r + 1) % n;
    for (int k = 0; k < n; ++k) {
        const int gene = b[(r + 1 + k) % n];
        if (!used[gene]) {
            child[write_pos] = gene;
            used[gene] = true;
            write_pos = (write_pos + 1) % n;
        }
    }
    return child;
}

/**
 * @brief Permutation mutation: randomly applies swap or subsegment reversal (2-opt).
 */
[[nodiscard]] inline std::vector<int> mutate_permutation(std::span<const int> perm,
                                                         std::mt19937 &rng) {
    const int n = static_cast<int>(perm.size());
    std::vector<int> next(perm.begin(), perm.end());
    if (n < 2) {
        return next;
    }
    std::uniform_int_distribution<int> pos_dist(0, n - 1);
    int i = pos_dist(rng);
    int j = pos_dist(rng);
    if (i == j) {
        j = (i + 1) % n;
    }
    if (i > j) {
        std::swap(i, j);
    }
    std::uniform_int_distribution<int> mode_dist(0, 1);
    if (mode_dist(rng) == 0) {
        std::swap(next[i], next[j]);
    } else {
        std::reverse(next.begin() + i, next.begin() + j + 1);
    }
    return next;
}

} // namespace gacha::encoding
