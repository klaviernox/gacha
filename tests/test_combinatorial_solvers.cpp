#include "gene_gym/metaheuristics/aco.hpp"
#include "gene_gym/metaheuristics/coeas.hpp"
#include "gene_gym/metaheuristics/ga.hpp"
#include "gene_gym/metaheuristics/hlns.hpp"
#include "gene_gym/metaheuristics/pso.hpp"
#include "gene_gym/metaheuristics/sa.hpp"
#include "gene_gym/metaheuristics/tabu.hpp"
#include "gene_gym/metaheuristics/woa.hpp"
#include "gene_gym/utilities/graph_generator.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

int evaluate_cut(const gene_gym::graph::AdjacencyList &adj, const std::vector<int> &partition) {
    const int n = static_cast<int>(adj.size());
    bool has_zero = false;
    bool has_one = false;
    for (int side : partition) {
        if (side == 0) {
            has_zero = true;
        } else {
            has_one = true;
        }
    }
    if (!has_zero || !has_one) {
        return -1;
    }
    int cut = 0;
    for (int u = 0; u < n; ++u) {
        for (int v : adj[u]) {
            if (u < v && partition[u] != partition[v]) {
                ++cut;
            }
        }
    }
    return cut;
}

void test_discrete_solvers() {
    // Max-Cut on bipartite random graph (optimal cut = edge count)
    std::mt19937 rng(7);
    auto bip = gene_gym::graph::bipartite_graph(8, rng);
    int bip_edges = 0;
    for (const auto &adj : bip) {
        bip_edges += static_cast<int>(adj.size());
    }
    bip_edges /= 2;
    auto eval_cut = [&](const std::vector<int> &p) { return evaluate_cut(bip, p); };

    gene_gym::PSOConfig pso_cfg;
    pso_cfg.num_particles = 30;
    pso_cfg.max_epochs = 120;
    GGYM_CHECK(gene_gym::ParticleSwarm::solve_discrete(8, 0, 1, eval_cut, std::greater<>{}, pso_cfg)
                   .best_score == bip_edges);

    gene_gym::HybridPSOSAConfig hybrid_cfg;
    hybrid_cfg.pso = pso_cfg;
    hybrid_cfg.sa.initial_temp = 200.0;
    hybrid_cfg.sa.min_temp = 1e-3;
    GGYM_CHECK(gene_gym::HybridPSOSA::solve_discrete(8, 0, 1, eval_cut, std::greater<>{}, hybrid_cfg)
                   .best_score == bip_edges);

    gene_gym::TabuConfig tabu_cfg;
    tabu_cfg.max_iterations = 100;
    tabu_cfg.patience = 25;
    tabu_cfg.tabu_tenure = 3;
    tabu_cfg.record_history = true;
    auto tabu_res =
        gene_gym::TabuSearch::solve_discrete(8, 0, 1, eval_cut, std::greater<>{}, tabu_cfg);
    GGYM_CHECK(tabu_res.best_score == bip_edges);
    GGYM_CHECK(!tabu_res.history.empty());
    for (std::size_t i = 1; i < tabu_res.history.size(); ++i) {
        GGYM_CHECK(tabu_res.history[i] >= tabu_res.history[i - 1]);
    }

    // Sampled discrete Tabu Search (high dimension with neighbor_sample_size > 0)
    gene_gym::TabuConfig tabu_sampled_cfg;
    tabu_sampled_cfg.max_iterations = 80;
    tabu_sampled_cfg.neighbor_sample_size = 12;
    auto tabu_sampled = gene_gym::TabuSearch::solve_discrete(
        20,
        0,
        1,
        [](const std::vector<int> &v) { return std::accumulate(v.begin(), v.end(), 0); },
        std::greater<>{},
        tabu_sampled_cfg);
    GGYM_CHECK(tabu_sampled.best_score == 20);

    // Multi-valued discrete minimization across GA, WOA, HGWA, SA, Tabu, PSO
    auto sum_zero = [](const std::vector<int> &v) { return std::accumulate(v.begin(), v.end(), 0); };
    GGYM_CHECK(gene_gym::GeneticAlgorithm::solve_discrete(4, 0, 3, sum_zero).best_score == 0);
    GGYM_CHECK(gene_gym::WhaleOptimization::solve_discrete(4, 0, 3, sum_zero).best_score == 0);
    GGYM_CHECK(gene_gym::HybridGAWOA::solve_discrete(4, 0, 3, sum_zero).best_score == 0);
    GGYM_CHECK(gene_gym::ParticleSwarm::solve_discrete(4, 0, 3, sum_zero).best_score == 0);
    GGYM_CHECK(gene_gym::TabuSearch::solve_discrete(4, 0, 3, sum_zero, tabu_cfg).best_score == 0);

    gene_gym::SAConfig sa_cfg;
    sa_cfg.initial_temp = 50.0;
    sa_cfg.min_temp = 1e-5;
    sa_cfg.max_iterations = 2000;
    GGYM_CHECK(gene_gym::SimulatedAnnealing::solve_discrete(4, 0, 3, sum_zero, sa_cfg).best_score == 0);

    // COEAS constrained 0/1 Knapsack (optimal = 27)
    const std::vector<int> weights = {4, 5, 6, 8, 7, 3};
    const std::vector<int> values = {8, 9, 10, 11, 9, 4};
    constexpr int capacity = 15;
    gene_gym::COEASConfig coeas_cfg;
    coeas_cfg.population_size = 40;
    coeas_cfg.max_epochs = 120;
    coeas_cfg.patience = 25;
    auto coeas_res = gene_gym::COEAS::solve_discrete(
        static_cast<int>(weights.size()),
        0,
        1,
        [&](const std::vector<int> &pick) {
            int w = 0, v = 0;
            for (std::size_t i = 0; i < weights.size(); ++i) {
                if (pick[i]) {
                    w += weights[i];
                    v += values[i];
                }
            }
            return (w <= capacity) ? static_cast<double>(v) : 0.01;
        },
        [&](const std::vector<int> &pick) {
            int w = 0, v = 0;
            for (std::size_t i = 0; i < weights.size(); ++i) {
                if (pick[i]) {
                    w += weights[i];
                    v += values[i];
                }
            }
            const int excess = std::max(0, w - capacity);
            return std::max(0.1, static_cast<double>(v) - 1.5 * static_cast<double>(excess));
        },
        coeas_cfg);
    GGYM_CHECK(coeas_res.best_score == 27.0);
}

void test_permutation_solvers() {
    const int n = 6;
    std::vector<std::vector<int>> dist(n, std::vector<int>(n, 100));
    for (int i = 0; i < n; ++i) {
        dist[i][i] = 0;
        dist[i][(i + 1) % n] = 1;
        dist[(i + 1) % n][i] = 1;
    }
    auto eval_tour = [&](const std::vector<int> &tour) {
        int len = 0;
        for (int i = 0; i < n; ++i) {
            len += dist[tour[i]][tour[(i + 1) % n]];
        }
        return len;
    };

    GGYM_CHECK(gene_gym::GeneticAlgorithm::solve_permutation(n, eval_tour).best_score == 6);
    GGYM_CHECK(gene_gym::TraceGuidedHLNS::solve_permutation(n, eval_tour).best_score == 6);

    gene_gym::SAConfig sa_cfg;
    sa_cfg.initial_temp = 200.0;
    sa_cfg.min_temp = 1e-6;
    sa_cfg.max_iterations = 4000;
    GGYM_CHECK(gene_gym::SimulatedAnnealing::solve_permutation(n, eval_tour, sa_cfg).best_score == 6);
    GGYM_CHECK(gene_gym::TabuSearch::solve_permutation(n, eval_tour).best_score == 6);

    gene_gym::ACOConfig aco_cfg;
    aco_cfg.ant_count = 20;
    aco_cfg.max_epochs = 25;
    aco_cfg.patience = 8;
    aco_cfg.record_history = true;
    auto aco_h = gene_gym::AntColony::solve_permutation(
        n, eval_tour, aco_cfg, gene_gym::AntColony::heuristic_from_costs(dist));
    GGYM_CHECK(aco_h.best_score == 6 && !aco_h.history.empty());
    GGYM_CHECK(gene_gym::AntColony::solve_permutation(n, eval_tour, aco_cfg).best_score == 6);

    gene_gym::COEASConfig coeas_cfg;
    coeas_cfg.population_size = 40;
    coeas_cfg.max_epochs = 150;
    coeas_cfg.patience = 30;
    auto inv_eval = [&](const std::vector<int> &t) { return 1.0 / static_cast<double>(eval_tour(t)); };
    GGYM_CHECK(std::abs(gene_gym::COEAS::solve_permutation(n, inv_eval, inv_eval, coeas_cfg)
                            .best_score -
                        1.0 / 6.0) < 1e-9);

    // Sampled 2-opt neighborhood for n > 24
    gene_gym::TabuConfig large_tabu;
    large_tabu.max_iterations = 20;
    large_tabu.neighbor_sample_size = 16;
    GGYM_CHECK(gene_gym::TabuSearch::solve_permutation(
                   28, [](const std::vector<int> &p) { return p.front(); }, large_tabu)
                   .best_score == 0);

    // Generic LargeNeighborhoodSearch
    auto lns_res = gene_gym::LargeNeighborhoodSearch::solve<int, int>(
        25,
        [](int x) { return (x - 5) * (x - 5); },
        [](int a, int b) { return a < b; },
        [](int cur, int, std::mt19937 &lns_rng) {
            std::uniform_int_distribution<int> step(-3, 3);
            return cur + step(lns_rng);
        });
    GGYM_CHECK(lns_res.best_score == 0);
}

void test_combinatorial_validation() {
    auto dummy_disc = [](const std::vector<int> &) { return 0; };
    GGYM_EXPECT_INVALID(gene_gym::GeneticAlgorithm::solve_discrete(3, 5, 1, dummy_disc));
    GGYM_EXPECT_INVALID(gene_gym::WhaleOptimization::solve_discrete(3, 5, 1, dummy_disc));
    GGYM_EXPECT_INVALID(gene_gym::AntColony::solve_permutation(1, dummy_disc));
    GGYM_EXPECT_INVALID(gene_gym::SimulatedAnnealing::solve_permutation(1, dummy_disc));
    GGYM_EXPECT_INVALID(gene_gym::TabuSearch::solve_permutation(1, dummy_disc));
    GGYM_EXPECT_INVALID(gene_gym::TraceGuidedHLNS::solve_permutation(1, dummy_disc));
}

} // namespace

int main() {
    test_discrete_solvers();
    test_permutation_solvers();
    test_combinatorial_validation();
    std::cout << "test_combinatorial_solvers passed!\n";
    return 0;
}
