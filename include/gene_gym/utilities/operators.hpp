#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <ranges>
#include <span>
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
 * @brief Mutates one coordinate of an integer vector within [min_val, max_val].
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
 * @brief Normalized Hamming distance in [0, 1] between equal-length integer vectors.
 */
[[nodiscard]] inline double normalized_hamming_distance(std::span<const int> a, std::span<const int> b) {
    assert(a.size() == b.size() && !a.empty());
    const auto diff = std::ranges::count_if(std::views::zip(a, b), [](const auto &pair) {
        return std::get<0>(pair) != std::get<1>(pair);
    });
    return static_cast<double>(diff) / static_cast<double>(a.size());
}

/**
 * @brief Generates a random permutation over {0, ..., n - 1}.
 */
[[nodiscard]] inline std::vector<int> random_permutation(int n, std::mt19937 &rng) {
    assert(n > 0);
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::ranges::shuffle(perm, rng);
    return perm;
}

/**
 * @brief Applies a 2-opt subsegment reversal on indices [i, j] (inclusive).
 */
[[nodiscard]] inline std::vector<int> apply_2opt(std::span<const int> perm, int i, int j) {
    if (i > j) {
        std::swap(i, j);
    }
    std::vector<int> next(perm.begin(), perm.end());
    std::reverse(next.begin() + i, next.begin() + j + 1);
    return next;
}

/**
 * @brief Order Crossover (OX1) for permutation genomes over {0, ..., n - 1}.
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
[[nodiscard]] inline std::vector<int> mutate_permutation(std::span<const int> perm, std::mt19937 &rng) {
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

/**
 * @brief Simulated Binary Crossover (SBX) for real-coded vectors in [low, high].
 */
[[nodiscard]] inline std::vector<double> sbx_crossover(std::span<const double> p1,
                                                       std::span<const double> p2,
                                                       double low,
                                                       double high,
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

        const double y1 = std::min(p1[i], p2[i]);
        const double y2 = std::max(p1[i], p2[i]);
        const double delta = y2 - y1;
        const double u = std::clamp(unit_dist(rng), 1e-12, 1.0 - 1e-12);
        const double inv_exp = 1.0 / (eta_c + 1.0);

        auto sample_beta_q = [&](double beta) {
            const double alpha = 2.0 - std::pow(beta, -(eta_c + 1.0));
            const double thresh = 1.0 / alpha;
            if (u <= thresh) {
                return std::pow(u * alpha, inv_exp);
            }
            return std::pow(1.0 / std::max(1e-12, 2.0 - u * alpha), inv_exp);
        };

        const double beta1 = 1.0 + (2.0 * (y1 - low) / delta);
        const double beta2 = 1.0 + (2.0 * (high - y2) / delta);
        const double c1 = std::clamp(0.5 * ((y1 + y2) - sample_beta_q(beta1) * delta), low, high);
        const double c2 = std::clamp(0.5 * ((y1 + y2) + sample_beta_q(beta2) * delta), low, high);
        child[i] = (unit_dist(rng) < 0.5) ? c1 : c2;
    }
    return child;
}

/**
 * @brief Bounded Polynomial Mutation for real-coded vectors in [low, high].
 */
[[nodiscard]] inline std::vector<double> polynomial_mutation(std::span<const double> parent,
                                                             double low,
                                                             double high,
                                                             double prob_per_var,
                                                             double eta_m,
                                                             std::mt19937 &rng) {
    const std::size_t dim = parent.size();
    std::vector<double> child(parent.begin(), parent.end());
    const double span = high - low;
    if (span <= 0.0) {
        return child;
    }

    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
    const double mut_pow = 1.0 / (eta_m + 1.0);

    for (std::size_t i = 0; i < dim; ++i) {
        if (unit_dist(rng) >= prob_per_var) {
            continue;
        }
        const double y = std::clamp(child[i], low, high);
        const double delta1 = (y - low) / span;
        const double delta2 = (high - y) / span;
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
        child[i] = std::clamp(y + delta_q * span, low, high);
    }
    return child;
}

} // namespace gene_gym::detail
