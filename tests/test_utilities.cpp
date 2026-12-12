#include "gene_gym/utilities/benchmarks.hpp"
#include "gene_gym/utilities/bounds.hpp"
#include "gene_gym/utilities/dsu.hpp"
#include "gene_gym/utilities/graph_generator.hpp"
#include "gene_gym/utilities/operators.hpp"
#include "gene_gym/utilities/pareto.hpp"
#include "test_common.hpp"

#include <cmath>
#include <random>
#include <vector>

namespace {

bool is_connected(const gene_gym::graph::AdjacencyList &g) {
    const int n = static_cast<int>(g.size());
    std::vector<bool> vis(n, false);
    std::vector<int> stack = {0};
    vis[0] = true;
    int seen = 0;
    while (!stack.empty()) {
        int u = stack.back();
        stack.pop_back();
        ++seen;
        for (int v : g[u]) {
            if (!vis[v]) {
                vis[v] = true;
                stack.push_back(v);
            }
        }
    }
    return seen == n;
}

int count_edges(const gene_gym::graph::AdjacencyList &g) {
    int sum = 0;
    for (const auto &adj : g) {
        sum += static_cast<int>(adj.size());
    }
    GGYM_CHECK(sum % 2 == 0);
    return sum / 2;
}

void test_dsu() {
    gene_gym::DisjointSetUnion dsu(5);
    GGYM_CHECK(dsu.size() == 5);
    GGYM_CHECK(dsu.component_count() == 5);
    GGYM_CHECK(!dsu.is_connected());

    dsu.merge(0, 1);
    dsu.merge(2, 3);
    GGYM_CHECK(dsu.same(0, 1));
    GGYM_CHECK(!dsu.same(0, 2));
    GGYM_CHECK(dsu.component_count() == 3);

    dsu.merge(1, 2);
    dsu.merge(3, 4);
    GGYM_CHECK(dsu.is_connected());
    GGYM_CHECK(dsu.component_count() == 1);
    GGYM_CHECK(dsu.same(0, 4));
}

void test_graph_generators() {
    std::mt19937 rng(123);

    auto tree = gene_gym::graph::random_tree(10, rng);
    GGYM_CHECK(is_connected(tree));
    GGYM_CHECK(count_edges(tree) == 9);

    auto complete = gene_gym::graph::complete_graph(6);
    GGYM_CHECK(count_edges(complete) == 15);
    auto mat = gene_gym::graph::to_adjacency_matrix(complete);
    GGYM_CHECK(mat[0][1] == 1 && mat[0][0] == 0);

    auto sparse = gene_gym::graph::sparse_graph(12, rng);
    GGYM_CHECK(is_connected(sparse));

    auto bip = gene_gym::graph::bipartite_graph(10, rng);
    GGYM_CHECK(is_connected(bip));
    std::vector<int> color(10, -1);
    std::vector<int> stack = {0};
    color[0] = 0;
    while (!stack.empty()) {
        int u = stack.back();
        stack.pop_back();
        for (int v : bip[u]) {
            if (color[v] == -1) {
                color[v] = 1 - color[u];
                stack.push_back(v);
            } else {
                GGYM_CHECK(color[v] != color[u]);
            }
        }
    }

    // Default seed = 42 produces deterministic graphs across calls.
    GGYM_CHECK(gene_gym::graph::sparse_graph(10) == gene_gym::graph::sparse_graph(10));
}

void test_bounds_benchmarks_and_pareto() {
    GGYM_CHECK(std::abs(gene_gym::benchmarks::sphere({0.0, 0.0, 0.0})) < 1e-12);
    GGYM_CHECK(std::abs(gene_gym::benchmarks::rastrigin({0.0, 0.0, 0.0})) < 1e-12);
    GGYM_CHECK(std::abs(gene_gym::benchmarks::rosenbrock({1.0, 1.0, 1.0})) < 1e-12);
    GGYM_CHECK(std::abs(gene_gym::benchmarks::ackley({0.0, 0.0, 0.0})) < 1e-12);
    const auto z0 = gene_gym::benchmarks::zdt1({0.0, 0.0, 0.0});
    const auto z1 = gene_gym::benchmarks::zdt1({1.0, 0.0, 0.0});
    GGYM_CHECK(std::abs(z0[0]) < 1e-12 && std::abs(z0[1] - 1.0) < 1e-12);
    GGYM_CHECK(std::abs(z1[0] - 1.0) < 1e-12 && std::abs(z1[1]) < 1e-12);

    std::vector<double> pos{-2.5, 5.5, 0.3};
    std::vector<double> vel{-1.0, 2.0, 0.5};
    gene_gym::apply_bounds(pos, gene_gym::ContinuousBounds::clamp(-1.0, 3.0), &vel);
    GGYM_CHECK(pos[0] == -1.0 && vel[0] == 0.0);
    GGYM_CHECK(pos[1] == 3.0 && vel[1] == 0.0);
    GGYM_CHECK(pos[2] == 0.3 && vel[2] == 0.5);

    std::vector<double> rpos{-1.5, 3.5};
    std::vector<double> rvel{-1.0, 2.0};
    gene_gym::apply_bounds(rpos, gene_gym::ContinuousBounds::reflect(-1.0, 3.0), &rvel);
    GGYM_CHECK(std::abs(rpos[0] - (-0.5)) < 1e-9 && rvel[0] == 1.0);
    GGYM_CHECK(std::abs(rpos[1] - 2.5) < 1e-9 && rvel[1] == -2.0);

    const gene_gym::pareto::CostVector a{2.0, 3.0};
    const gene_gym::pareto::CostVector b{2.0, 4.0};
    const gene_gym::pareto::CostVector c{3.0, 2.0};
    GGYM_CHECK(gene_gym::pareto::strictly_dominates(a, b));
    GGYM_CHECK(!gene_gym::pareto::strictly_dominates(a, a));
    GGYM_CHECK(gene_gym::pareto::weakly_dominates(a, a));
    GGYM_CHECK(!gene_gym::pareto::strictly_dominates(a, c));
    auto front = gene_gym::pareto::filter_nondominated({a, b, c, a});
    GGYM_CHECK(front.size() == 2 && front[0] == a && front[1] == c);

    GGYM_CHECK(gene_gym::detail::normalized_hamming_distance({1, 0, 1, 0}, {1, 1, 1, 0}) == 0.25);
}

} // namespace

int main() {
    test_dsu();
    test_graph_generators();
    test_bounds_benchmarks_and_pareto();
    std::cout << "test_utilities passed!\n";
    return 0;
}
