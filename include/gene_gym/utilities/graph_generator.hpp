#pragma once

#include "dsu.hpp"
#include "validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace gene_gym {
namespace graph {

using AdjacencyList = std::vector<std::vector<int>>;
using AdjacencyMatrix = std::vector<std::vector<int>>;

namespace detail {
inline void deduplicate_adj(AdjacencyList &g) {
    for (auto &neighbors : g) {
        std::sort(neighbors.begin(), neighbors.end());
        neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
    }
}
} // namespace detail

/**
 * @brief Generate a random labeled tree on @p size vertices.
 */
template <typename RNG = std::mt19937>
AdjacencyList random_tree(int size, RNG &rng) {
    gene_gym::detail::require(size > 1, "graph::random_tree: size must be > 1");
    AdjacencyList g(size);
    std::vector<int> ord(size);
    std::iota(ord.begin(), ord.end(), 0);
    std::shuffle(ord.begin(), ord.end(), rng);

    for (int i = 1; i < size; ++i) {
        std::uniform_int_distribution<int> dist(0, i - 1);
        int parent = dist(rng);
        g[ord[i]].push_back(ord[parent]);
        g[ord[parent]].push_back(ord[i]);
    }
    return g;
}

inline AdjacencyList random_tree(int size, std::uint32_t seed = std::random_device{}()) {
    std::mt19937 rng(seed);
    return random_tree(size, rng);
}

/**
 * @brief Generate a connected random undirected graph on @p size vertices.
 */
template <typename RNG = std::mt19937>
AdjacencyList random_graph(int size, int extra_edges, RNG &rng) {
    gene_gym::detail::require(size > 1, "graph::random_graph: size must be > 1");
    AdjacencyList g = random_tree(size, rng);
    if (size <= 3) {
        return g;
    }

    if (extra_edges <= 0) {
        std::uniform_int_distribution<int> edge_dist(1, size * size);
        extra_edges = edge_dist(rng);
    }

    DisjointSetUnion aux(size);
    std::uniform_int_distribution<int> node_dist(0, size - 1);
    std::uniform_int_distribution<int> skip_dist(0, size - 1);

    for (int i = 0; i < extra_edges; ++i) {
        int u = node_dist(rng);
        int v = node_dist(rng);
        if (u == v) {
            v = (v + 1) % size;
        }
        while (aux.same(u, v)) {
            if (skip_dist(rng) != 0) {
                break;
            }
            u = node_dist(rng);
            v = node_dist(rng);
            if (u == v) {
                v = (v + 1) % size;
            }
        }
        aux.merge(u, v);
        g[u].push_back(v);
        g[v].push_back(u);
    }

    detail::deduplicate_adj(g);
    return g;
}

inline AdjacencyList random_graph(int size, int extra_edges = 0,
                                  std::uint32_t seed = std::random_device{}()) {
    std::mt19937 rng(seed);
    return random_graph(size, extra_edges, rng);
}

/**
 * @brief Generate a complete undirected graph on @p size vertices.
 */
inline AdjacencyList complete_graph(int size) {
    gene_gym::detail::require(size > 1, "graph::complete_graph: size must be > 1");
    AdjacencyList g(size);
    for (int i = 0; i < size; ++i) {
        g[i].reserve(size - 1);
        for (int j = 0; j < size; ++j) {
            if (i != j) {
                g[i].push_back(j);
            }
        }
    }
    return g;
}

/**
 * @brief Generate a connected random sparse undirected graph (O(n log n) to O(n sqrt(n)) edges).
 */
template <typename RNG = std::mt19937>
AdjacencyList sparse_graph(int size, RNG &rng) {
    gene_gym::detail::require(size > 1, "graph::sparse_graph: size must be > 1");
    if (size <= 4) {
        return random_tree(size, rng);
    }
    const int sqrt_bound = size * static_cast<int>(std::sqrt(size)) - size;
    const int log_bound = size * static_cast<int>(std::log2(size)) - size;
    const int lo = std::min(sqrt_bound, log_bound);
    const int hi = std::max(sqrt_bound, log_bound);
    std::uniform_int_distribution<int> dist(lo + 1, hi + 1);
    return random_graph(size, dist(rng), rng);
}

inline AdjacencyList sparse_graph(int size, std::uint32_t seed = std::random_device{}()) {
    std::mt19937 rng(seed);
    return sparse_graph(size, rng);
}

/**
 * @brief Generate a connected random bipartite graph on @p size vertices.
 */
template <typename RNG = std::mt19937>
AdjacencyList bipartite_graph(int size, RNG &rng) {
    gene_gym::detail::require(size > 1, "graph::bipartite_graph: size must be > 1");
    AdjacencyList g = random_tree(size, rng);
    std::vector<int> left, right;

    std::vector<int> color(size, -1);
    std::vector<int> stack = {0};
    color[0] = 0;
    while (!stack.empty()) {
        int u = stack.back();
        stack.pop_back();
        if (color[u] == 0) {
            left.push_back(u);
        } else {
            right.push_back(u);
        }
        for (int v : g[u]) {
            if (color[v] == -1) {
                color[v] = 1 - color[u];
                stack.push_back(v);
            }
        }
    }

    if (!left.empty() && !right.empty()) {
        const int max_extra = static_cast<int>(left.size() * right.size());
        std::uniform_int_distribution<int> edge_dist(1, max_extra);
        std::uniform_int_distribution<int> l_dist(0, static_cast<int>(left.size()) - 1);
        std::uniform_int_distribution<int> r_dist(0, static_cast<int>(right.size()) - 1);
        int extra_edges = edge_dist(rng);
        for (int i = 0; i < extra_edges; ++i) {
            int u = left[l_dist(rng)];
            int v = right[r_dist(rng)];
            g[u].push_back(v);
            g[v].push_back(u);
        }
    }

    detail::deduplicate_adj(g);
    return g;
}

inline AdjacencyList bipartite_graph(int size, std::uint32_t seed = std::random_device{}()) {
    std::mt19937 rng(seed);
    return bipartite_graph(size, rng);
}

/**
 * @brief Convert an unweighted adjacency list to an adjacency matrix.
 */
inline AdjacencyMatrix to_adjacency_matrix(const AdjacencyList &graph) {
    const int n = static_cast<int>(graph.size());
    AdjacencyMatrix matrix(n, std::vector<int>(n, 0));
    for (int u = 0; u < n; ++u) {
        for (int v : graph[u]) {
            matrix[u][v] = 1;
        }
    }
    return matrix;
}

/**
 * @brief Generate a symmetric complete weighted distance matrix for TSP.
 */
template <typename RNG = std::mt19937>
AdjacencyMatrix weighted_complete_graph(int size, int min_weight, int max_weight, RNG &rng) {
    gene_gym::detail::require(size > 1, "graph::weighted_complete_graph: size must be > 1");
    gene_gym::detail::require(min_weight <= max_weight,
                              "graph::weighted_complete_graph: min_weight must be <= max_weight");
    AdjacencyMatrix dist(size, std::vector<int>(size, 0));
    std::uniform_int_distribution<int> w_dist(min_weight, max_weight);
    for (int i = 0; i < size; ++i) {
        for (int j = i + 1; j < size; ++j) {
            int w = w_dist(rng);
            dist[i][j] = w;
            dist[j][i] = w;
        }
    }
    return dist;
}

inline AdjacencyMatrix weighted_complete_graph(int size, int min_weight = 10, int max_weight = 1000,
                                               std::uint32_t seed = std::random_device{}()) {
    std::mt19937 rng(seed);
    return weighted_complete_graph(size, min_weight, max_weight, rng);
}

} // namespace graph
} // namespace gene_gym
