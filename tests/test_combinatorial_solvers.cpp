#include "gacha/algorithms/evolutionary/coeas.hpp"
#include "gacha/algorithms/evolutionary/ga.hpp"
#include "gacha/algorithms/hybrids/ga_woa.hpp"
#include "gacha/algorithms/hybrids/pso_sa.hpp"
#include "gacha/algorithms/hybrids/trace_hlns.hpp"
#include "gacha/algorithms/swarm/aco.hpp"
#include "gacha/algorithms/swarm/pso.hpp"
#include "gacha/algorithms/swarm/woa.hpp"
#include "gacha/algorithms/trajectory/alns.hpp"
#include "gacha/algorithms/trajectory/ils.hpp"
#include "gacha/algorithms/trajectory/lns.hpp"
#include "gacha/algorithms/trajectory/sa.hpp"
#include "gacha/algorithms/trajectory/tabu.hpp"
#include "gacha/benchmarks/graph_generator.hpp"
#include "gacha/core/constraints.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

int evaluate_cut(const gacha::graph::AdjacencyList &adj, const std::vector<int> &partition) {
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
    auto bip = gacha::graph::bipartite_graph(8, rng);
    int bip_edges = 0;
    for (const auto &adj : bip) {
        bip_edges += static_cast<int>(adj.size());
    }
    bip_edges /= 2;
    auto eval_cut = [&](const std::vector<int> &p) { return evaluate_cut(bip, p); };

    gacha::PSOConfig pso_cfg;
    pso_cfg.population_size = 30;
    pso_cfg.max_epochs = 120;
    GACHA_CHECK(gacha::ParticleSwarm::solve_discrete(8, 0, 1, eval_cut, std::greater<>{}, pso_cfg)
                   .best_score == bip_edges);

    gacha::HybridPSOSAConfig hybrid_cfg;
    hybrid_cfg.pso = pso_cfg;
    hybrid_cfg.sa.initial_temp = 200.0;
    hybrid_cfg.sa.min_temp = 1e-3;
    GACHA_CHECK(gacha::HybridPSOSA::solve_discrete(8, 0, 1, eval_cut, std::greater<>{}, hybrid_cfg)
                   .best_score == bip_edges);

    gacha::TabuConfig tabu_cfg;
    tabu_cfg.max_epochs = 100;
    tabu_cfg.patience = 25;
    tabu_cfg.tabu_tenure = 3;
    tabu_cfg.record_history = true;
    auto tabu_res =
        gacha::TabuSearch::solve_discrete(8, 0, 1, eval_cut, std::greater<>{}, tabu_cfg);
    GACHA_CHECK(tabu_res.best_score == bip_edges);
    GACHA_CHECK(!tabu_res.history.empty());
    for (std::size_t i = 1; i < tabu_res.history.size(); ++i) {
        GACHA_CHECK(tabu_res.history[i] >= tabu_res.history[i - 1]);
    }

    // Sampled discrete Tabu Search (high dimension with neighbor_sample_size > 0)
    gacha::TabuConfig tabu_sampled_cfg;
    tabu_sampled_cfg.max_epochs = 80;
    tabu_sampled_cfg.neighbor_sample_size = 12;
    auto tabu_sampled = gacha::TabuSearch::solve_discrete(
        20,
        0,
        1,
        [](const std::vector<int> &v) { return std::accumulate(v.begin(), v.end(), 0); },
        std::greater<>{},
        tabu_sampled_cfg);
    GACHA_CHECK(tabu_sampled.best_score == 20);

    // Multi-valued discrete minimization across GA, WOA, HGWA, SA, Tabu, PSO
    auto sum_zero = [](const std::vector<int> &v) { return std::accumulate(v.begin(), v.end(), 0); };
    GACHA_CHECK(gacha::GeneticAlgorithm::solve_discrete(4, 0, 3, sum_zero).best_score == 0);
    GACHA_CHECK(gacha::WhaleOptimization::solve_discrete(4, 0, 3, sum_zero).best_score == 0);
    GACHA_CHECK(gacha::HybridGAWOA::solve_discrete(4, 0, 3, sum_zero).best_score == 0);
    GACHA_CHECK(gacha::ParticleSwarm::solve_discrete(4, 0, 3, sum_zero).best_score == 0);
    GACHA_CHECK(gacha::TabuSearch::solve_discrete(4, 0, 3, sum_zero, tabu_cfg).best_score == 0);

    gacha::SAConfig sa_cfg;
    sa_cfg.initial_temp = 50.0;
    sa_cfg.min_temp = 1e-5;
    sa_cfg.max_epochs = 2000;
    GACHA_CHECK(gacha::SimulatedAnnealing::solve_discrete(4, 0, 3, sum_zero, sa_cfg).best_score == 0);

    // COEAS constrained 0/1 Knapsack (optimal = 27)
    const std::vector<int> weights = {4, 5, 6, 8, 7, 3};
    const std::vector<int> values = {8, 9, 10, 11, 9, 4};
    constexpr int capacity = 15;
    gacha::COEASConfig coeas_cfg;
    coeas_cfg.population_size = 40;
    coeas_cfg.max_epochs = 120;
    coeas_cfg.patience = 25;
    auto coeas_res = gacha::COEAS::solve_discrete(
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
    GACHA_CHECK(coeas_res.best_score == 27.0);

    // Constrained GA using Deb's FeasibilityComparator on the same 0/1 Knapsack (optimal = 27)
    auto knapsack_eval = gacha::make_constrained_evaluator(
        [&](const std::vector<int> &pick) {
            int v = 0;
            for (std::size_t i = 0; i < weights.size(); ++i) {
                if (pick[i]) v += values[i];
            }
            return v;
        },
        [&](const std::vector<int> &pick) {
            int w = 0;
            for (std::size_t i = 0; i < weights.size(); ++i) {
                if (pick[i]) w += weights[i];
            }
            return static_cast<double>(std::max(0, w - capacity));
        });
    const auto ga_knap = gacha::GeneticAlgorithm::solve_discrete(
        static_cast<int>(weights.size()),
        0,
        1,
        knapsack_eval,
        gacha::FeasibilityComparator<gacha::concepts::GreaterComparator>{});
    GACHA_CHECK(ga_knap.best_score.is_feasible());
    GACHA_CHECK(ga_knap.best_score.objective == 27);

    // ALNS discrete
    GACHA_CHECK(gacha::ALNS::solve_discrete(4, 0, 3, sum_zero).best_score == 0);

    // ILS discrete
    GACHA_CHECK(gacha::IteratedLocalSearch::solve_discrete(4, 0, 3, sum_zero).best_score == 0);

    // Mixed-integer SA on simple convex + discrete problem
    const gacha::encoding::MixedSpace mix_space{
        gacha::encoding::ContinuousSpace::from_bounds(2, gacha::ContinuousBounds::clamp(-2.0, 2.0)),
        {{0, 3}, {1, 4}}};
    gacha::SAConfig mix_sa_cfg;
    mix_sa_cfg.initial_temp = 20.0;
    mix_sa_cfg.min_temp = 1e-5;
    mix_sa_cfg.max_epochs = 2500;
    const auto mix_sa = gacha::SimulatedAnnealing::solve_mixed(
        mix_space,
        [](const gacha::encoding::MixedGenome &g) {
            return g.continuous[0] * g.continuous[0] + g.continuous[1] * g.continuous[1] +
                   static_cast<double>(g.discrete[0] + (g.discrete[1] - 1));
        },
        mix_sa_cfg);
    GACHA_CHECK(mix_sa.best_score < 0.05);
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

    GACHA_CHECK(gacha::GeneticAlgorithm::solve_permutation(n, eval_tour).best_score == 6);
    GACHA_CHECK(gacha::TraceGuidedHLNS::solve_permutation(n, eval_tour).best_score == 6);

    gacha::SAConfig sa_cfg;
    sa_cfg.initial_temp = 200.0;
    sa_cfg.min_temp = 1e-6;
    sa_cfg.max_epochs = 4000;
    GACHA_CHECK(gacha::SimulatedAnnealing::solve_permutation(n, eval_tour, sa_cfg).best_score == 6);
    GACHA_CHECK(gacha::TabuSearch::solve_permutation(n, eval_tour).best_score == 6);
    GACHA_CHECK(gacha::LargeNeighborhoodSearch::solve_permutation(n, eval_tour).best_score == 6);
    GACHA_CHECK(gacha::ALNS::solve_permutation(n, eval_tour).best_score == 6);
    GACHA_CHECK(gacha::IteratedLocalSearch::solve_permutation(n, eval_tour).best_score == 6);

    // 10-city ring TSP via ILS (exercises Double-Bridge 4-opt kick + 2-opt + Or-opt)
    const int n10 = 10;
    std::vector<std::vector<int>> d10(n10, std::vector<int>(n10, 50));
    for (int i = 0; i < n10; ++i) {
        d10[i][i] = 0;
        d10[i][(i + 1) % n10] = 1;
        d10[(i + 1) % n10][i] = 1;
    }
    auto eval_10 = [&](const std::vector<int> &tour) {
        int len = 0;
        for (int i = 0; i < n10; ++i) {
            len += d10[tour[i]][tour[(i + 1) % n10]];
        }
        return len;
    };
    gacha::ILSConfig ils10_cfg;
    ils10_cfg.max_epochs = 40;
    ils10_cfg.patience = 15;
    GACHA_CHECK(gacha::IteratedLocalSearch::solve_permutation(n10, eval_10, ils10_cfg).best_score == 10);
    GACHA_CHECK(gacha::LargeNeighborhoodSearch::solve_discrete(
                    4, 0, 3, [](const std::vector<int> &v) {
                        return std::accumulate(v.begin(), v.end(), 0);
                    })
                    .best_score == 0);

    gacha::ACOConfig aco_cfg;
    aco_cfg.population_size = 20;
    aco_cfg.max_epochs = 25;
    aco_cfg.patience = 8;
    aco_cfg.record_history = true;
    auto aco_h = gacha::AntColony::solve_permutation(
        n, eval_tour, aco_cfg, gacha::AntColony::heuristic_from_costs(dist));
    GACHA_CHECK(aco_h.best_score == 6 && !aco_h.history.empty());
    GACHA_CHECK(gacha::AntColony::solve_permutation(n, eval_tour, aco_cfg).best_score == 6);

    gacha::COEASConfig coeas_cfg;
    coeas_cfg.population_size = 40;
    coeas_cfg.max_epochs = 150;
    coeas_cfg.patience = 30;
    auto inv_eval = [&](const std::vector<int> &t) { return 1.0 / static_cast<double>(eval_tour(t)); };
    GACHA_CHECK(std::abs(gacha::COEAS::solve_permutation(n, inv_eval, inv_eval, coeas_cfg)
                            .best_score -
                        1.0 / 6.0) < 1e-9);

    // Sampled 2-opt neighborhood for n > 24
    gacha::TabuConfig large_tabu;
    large_tabu.max_epochs = 20;
    large_tabu.neighbor_sample_size = 16;
    GACHA_CHECK(gacha::TabuSearch::solve_permutation(
                   28, [](const std::vector<int> &p) { return p.front(); }, large_tabu)
                   .best_score == 0);

    // Generic LargeNeighborhoodSearch (Score auto-deduced!)
    auto lns_res = gacha::LargeNeighborhoodSearch::solve(
        25,
        [](int x) { return (x - 5) * (x - 5); },
        [](int a, int b) { return a < b; },
        [](int cur, int, std::mt19937 &lns_rng) {
            std::uniform_int_distribution<int> step(-3, 3);
            return cur + step(lns_rng);
        });
    GACHA_CHECK(lns_res.best_score == 0);
}

void test_combinatorial_validation() {
    auto dummy_disc = [](const std::vector<int> &) { return 0; };
    GACHA_EXPECT_INVALID(gacha::GeneticAlgorithm::solve_discrete(3, 5, 1, dummy_disc));
    GACHA_EXPECT_INVALID(gacha::WhaleOptimization::solve_discrete(3, 5, 1, dummy_disc));
    GACHA_EXPECT_INVALID(gacha::AntColony::solve_permutation(1, dummy_disc));
    GACHA_EXPECT_INVALID(gacha::SimulatedAnnealing::solve_permutation(1, dummy_disc));
    GACHA_EXPECT_INVALID(gacha::TabuSearch::solve_permutation(1, dummy_disc));
    GACHA_EXPECT_INVALID(gacha::TraceGuidedHLNS::solve_permutation(1, dummy_disc));
}

} // namespace

int main() {
    test_discrete_solvers();
    test_permutation_solvers();
    test_combinatorial_validation();
    std::cout << "test_combinatorial_solvers passed!\n";
    return 0;
}
