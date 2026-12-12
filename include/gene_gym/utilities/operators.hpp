#pragma once

#include <algorithm>
#include <cassert>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace gene_gym::detail {

/**
 * @brief Generates a random integer vector with entries in [min_val, max_val].
 */
inline std::vector<int> random_discrete(int dimension, int min_val, int max_val, std::mt19937 &rng) {
    assert(dimension > 0 && min_val <= max_val);
    std::uniform_int_distribution<int> val_dist(min_val, max_val);
    std::vector<int> genome(dimension);
    for (int &x : genome) {
        x = val_dist(rng);
    }
    return genome;
}

/**
 * @brief Single-point crossover for integer vectors of equal length.
 */
inline std::vector<int> discrete_single_point_crossover(const std::vector<int> &a,
                                                        const std::vector<int> &b,
                                                        std::mt19937 &rng) {
    const int dim = static_cast<int>(a.size());
    assert(dim > 0 && static_cast<int>(b.size()) == dim);
    std::vector<int> child = a;
    std::uniform_int_distribution<int> cut_dist(0, dim - 1);
    const int cut = cut_dist(rng);
    for (int i = cut; i < dim; ++i) {
        child[i] = b[i];
    }
    return child;
}

/**
 * @brief Mutates one coordinate of an integer vector within [min_val, max_val].
 */
inline std::vector<int> mutate_discrete(const std::vector<int> &genome,
                                        int min_val,
                                        int max_val,
                                        std::mt19937 &rng) {
    const int dim = static_cast<int>(genome.size());
    assert(dim > 0 && min_val <= max_val);
    std::vector<int> next = genome;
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
 * @brief Generates a random permutation over {0, ..., n - 1}.
 */
inline std::vector<int> random_permutation(int n, std::mt19937 &rng) {
    assert(n > 0);
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    return perm;
}

/**
 * @brief Applies a 2-opt subsegment reversal on indices [i, j] (inclusive).
 */
inline std::vector<int> apply_2opt(const std::vector<int> &perm, int i, int j) {
    if (i > j) {
        std::swap(i, j);
    }
    std::vector<int> next = perm;
    std::reverse(next.begin() + i, next.begin() + j + 1);
    return next;
}

/**
 * @brief Order Crossover (OX1) for permutation genomes over {0, ..., n - 1}.
 */
inline std::vector<int> order_crossover(const std::vector<int> &a,
                                        const std::vector<int> &b,
                                        std::mt19937 &rng) {
    const int n = static_cast<int>(a.size());
    if (n <= 2) {
        return a;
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
inline std::vector<int> mutate_permutation(const std::vector<int> &perm, std::mt19937 &rng) {
    const int n = static_cast<int>(perm.size());
    std::vector<int> next = perm;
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

} // namespace gene_gym::detail
