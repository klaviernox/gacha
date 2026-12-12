#include "gene_gym/gene_gym.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#define GGYM_CHECK(cond)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "Test failed: " #cond " at " << __FILE__ << ":" << __LINE__ << "\n";      \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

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
}

void test_simulated_annealing() {
    gene_gym::SAConfig cfg;
    cfg.initial_temp = 500.0;
    cfg.min_temp = 1e-6;
    cfg.seed = 7;

    auto res = gene_gym::SimulatedAnnealing::solve<std::vector<double>, double>(
        {20.0, -20.0},
        [](const std::vector<double> &s) {
            const double dx = s[0] - 3.0;
            const double dy = s[1] + 2.0;
            return dx * dx + dy * dy;
        },
        [](double a, double b) { return a < b; },
        [](const std::vector<double> &s, double temp, std::mt19937 &rng) {
            const double step = std::min(5.0, std::max(0.01, temp * 0.05));
            std::uniform_real_distribution<double> dist(-step, step);
            return std::vector<double>{s[0] + dist(rng), s[1] + dist(rng)};
        },
        gene_gym::cooling::exponential(0.995),
        cfg);

    GGYM_CHECK(res.best_score < 0.05);
    GGYM_CHECK(std::abs(res.best_solution[0] - 3.0) < 0.3);
    GGYM_CHECK(std::abs(res.best_solution[1] + 2.0) < 0.3);
}

void test_aco_tsp() {
    std::vector<std::vector<int>> dist = {
        {0, 1, 100, 100, 1},
        {1, 0, 1, 100, 100},
        {100, 1, 0, 1, 100},
        {100, 100, 1, 0, 1},
        {1, 100, 100, 1, 0},
    };
    auto eval_tour = [&](const std::vector<int> &tour) {
        int total = 0;
        for (std::size_t i = 0; i < tour.size(); ++i) {
            total += dist[tour[i]][tour[(i + 1) % tour.size()]];
        }
        return total;
    };

    gene_gym::ACOConfig cfg;
    cfg.ant_count = 20;
    cfg.max_epochs = 25;
    cfg.patience = 8;
    cfg.record_history = true;
    cfg.seed = 42;

    auto res = gene_gym::AntColony::solve_permutation(
        5, eval_tour, cfg, gene_gym::AntColony::heuristic_from_costs(dist));
    GGYM_CHECK(res.best_score == 5);
    GGYM_CHECK(res.best_solution.size() == 5);
    GGYM_CHECK(!res.history.empty());
    std::vector<int> sorted = res.best_solution;
    std::sort(sorted.begin(), sorted.end());
    for (int i = 0; i < 5; ++i) {
        GGYM_CHECK(sorted[i] == i);
    }

    // Also works as domain-agnostic permutation optimizer without any heuristic matrix
    auto blind_res = gene_gym::AntColony::solve_permutation(5, eval_tour, cfg);
    GGYM_CHECK(blind_res.best_score == 5);
}

void test_continuous_pso() {
    gene_gym::PSOConfig cfg;
    cfg.num_particles = 50;
    cfg.max_epochs = 250;
    cfg.patience = 25;
    cfg.seed = 99;

    auto res = gene_gym::ParticleSwarm::solve_continuous(
        3,
        -20.0,
        20.0,
        [](const std::vector<double> &x) {
            const double dx = x[0] - 10.0;
            const double dy = x[1] + 5.0;
            const double dz = x[2] - 2.0;
            return dx * dx + dy * dy + dz * dz;
        },
        cfg);

    GGYM_CHECK(res.best_score < 1e-2);
}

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

void test_max_cut_pso() {
    auto k4 = gene_gym::graph::complete_graph(4);
    auto eval_cut = [&](const std::vector<int> &part) { return evaluate_cut(k4, part); };

    gene_gym::PSOConfig pso_cfg;
    pso_cfg.num_particles = 20;
    pso_cfg.max_epochs = 100;
    pso_cfg.seed = 11;

    auto naive_res = gene_gym::ParticleSwarm::solve_discrete(
        4, 0, 1, eval_cut, std::greater<>{}, pso_cfg);
    GGYM_CHECK(naive_res.best_score == 4);

    gene_gym::HybridPSOSAConfig hybrid_cfg;
    hybrid_cfg.pso = pso_cfg;
    hybrid_cfg.sa.initial_temp = 200.0;
    hybrid_cfg.sa.min_temp = 1e-3;
    auto hybrid_res = gene_gym::HybridPSOSA::solve_discrete(
        4, 0, 1, eval_cut, std::greater<>{}, hybrid_cfg);
    GGYM_CHECK(hybrid_res.best_score == 4);

    // Multi-valued discrete minimization over [0, 3]^4
    auto disc_min = gene_gym::ParticleSwarm::solve_discrete(
        4,
        0,
        3,
        [](const std::vector<int> &v) {
            int s = 0;
            for (int x : v) {
                s += (x - 2) * (x - 2);
            }
            return s;
        },
        pso_cfg);
    GGYM_CHECK(disc_min.best_score == 0);
}

void test_ga_and_woa() {
    // Discrete GA: maximize sum of bits in {0, 1}^12
    gene_gym::GAConfig ga_cfg;
    ga_cfg.population_size = 30;
    ga_cfg.max_epochs = 150;
    ga_cfg.patience = 25;
    ga_cfg.seed = 42;

    auto ga_res = gene_gym::GeneticAlgorithm::solve_discrete<int>(
        12,
        0,
        1,
        [](const std::vector<int> &bits) { return std::accumulate(bits.begin(), bits.end(), 0); },
        [](int a, int b) { return a > b; },
        ga_cfg);
    GGYM_CHECK(ga_res.best_score == 12);

    // Continuous WOA: minimize ||x - (4, -3, 1)||^2
    gene_gym::WOAConfig woa_cfg;
    woa_cfg.population_size = 40;
    woa_cfg.max_epochs = 250;
    woa_cfg.patience = 40;
    woa_cfg.seed = 42;

    auto woa_res = gene_gym::WhaleOptimization::solve_continuous(
        3,
        -15.0,
        15.0,
        [](const std::vector<double> &x) {
            const double dx = x[0] - 4.0;
            const double dy = x[1] + 3.0;
            const double dz = x[2] - 1.0;
            return dx * dx + dy * dy + dz * dz;
        },
        woa_cfg);
    GGYM_CHECK(woa_res.best_score < 0.1);

    // Discrete WOA: minimize sum of squared distances from target vector
    const std::vector<int> discrete_target = {1, 4, 2, 6};
    gene_gym::WOAConfig dwoa_cfg;
    dwoa_cfg.population_size = 40;
    dwoa_cfg.max_epochs = 200;
    dwoa_cfg.patience = 30;
    dwoa_cfg.seed = 42;

    auto dwoa_res = gene_gym::WhaleOptimization::solve_discrete<int>(
        static_cast<int>(discrete_target.size()),
        0,
        8,
        [&](const std::vector<int> &g) {
            int err = 0;
            for (std::size_t i = 0; i < discrete_target.size(); ++i) {
                const int d = g[i] - discrete_target[i];
                err += d * d;
            }
            return err;
        },
        [](int a, int b) { return a < b; },
        dwoa_cfg);
    GGYM_CHECK(dwoa_res.best_score == 0);

    // Hybrid GA+WOA (HGWA): minimize sum of squared distances from target vector
    const std::vector<int> target = {2, 5, 1, 7, 3, 6};
    gene_gym::HybridGAWOAConfig hgwa_cfg;
    hgwa_cfg.population_size = 40;
    hgwa_cfg.max_epochs = 200;
    hgwa_cfg.switch_patience = 15;
    hgwa_cfg.stop_patience = 30;
    hgwa_cfg.seed = 42;

    auto hgwa_res = gene_gym::HybridGAWOA::solve_discrete<int>(
        static_cast<int>(target.size()),
        0,
        8,
        [&](const std::vector<int> &g) {
            int err = 0;
            for (std::size_t i = 0; i < target.size(); ++i) {
                const int d = g[i] - target[i];
                err += d * d;
            }
            return err;
        },
        [](int a, int b) { return a < b; },
        hgwa_cfg);
    GGYM_CHECK(hgwa_res.best_score == 0);
}

void test_coeas() {
    // Constrained 0/1 Knapsack: capacity = 15, optimal subset {0, 1, 2} => value 27, weight 15
    const std::vector<int> weights = {4, 5, 6, 8, 7, 3};
    const std::vector<int> values = {8, 9, 10, 11, 9, 4};
    constexpr int capacity = 15;

    gene_gym::COEASConfig cfg;
    cfg.population_size = 40;
    cfg.max_epochs = 120;
    cfg.patience = 25;
    cfg.seed = 42;

    auto res = gene_gym::COEAS::solve_discrete(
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
        cfg);

    GGYM_CHECK(res.best_score == 27.0);
    int used_w = 0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        if (res.best_solution[i]) {
            used_w += weights[i];
        }
    }
    GGYM_CHECK(used_w <= capacity);
}

void test_permutation_ga_and_hlns() {
    // 6-city cycle graph: optimal tour length = 6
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

    gene_gym::GAConfig ga_cfg;
    ga_cfg.population_size = 40;
    ga_cfg.max_epochs = 150;
    ga_cfg.patience = 25;
    ga_cfg.seed = 42;
    auto ga_res = gene_gym::GeneticAlgorithm::solve_permutation<int>(
        n, eval_tour, [](int a, int b) { return a < b; }, ga_cfg);
    GGYM_CHECK(ga_res.best_score == 6);

    std::vector<int> sorted_ga = ga_res.best_solution;
    std::sort(sorted_ga.begin(), sorted_ga.end());
    for (int i = 0; i < n; ++i) {
        GGYM_CHECK(sorted_ga[i] == i);
    }

    gene_gym::HLNSConfig hlns_cfg;
    hlns_cfg.population_size = 40;
    hlns_cfg.max_epochs = 150;
    hlns_cfg.patience = 25;
    hlns_cfg.seed = 42;
    auto hlns_res = gene_gym::TraceGuidedHLNS::solve_permutation<int>(
        n, eval_tour, [](int a, int b) { return a < b; }, hlns_cfg);
    GGYM_CHECK(hlns_res.best_score == 6);

    std::vector<int> sorted_hlns = hlns_res.best_solution;
    std::sort(sorted_hlns.begin(), sorted_hlns.end());
    for (int i = 0; i < n; ++i) {
        GGYM_CHECK(sorted_hlns[i] == i);
    }

    // Generic LargeNeighborhoodSearch: minimize (x - 5)^2
    gene_gym::LNSConfig lns_cfg;
    lns_cfg.max_iterations = 200;
    lns_cfg.patience = 40;
    lns_cfg.seed = 7;
    auto lns_res = gene_gym::LargeNeighborhoodSearch::solve<int, int>(
        25,
        [](int x) { return (x - 5) * (x - 5); },
        [](int a, int b) { return a < b; },
        [](int cur, int, std::mt19937 &rng) {
            std::uniform_int_distribution<int> step(-3, 3);
            return cur + step(rng);
        },
        lns_cfg);
    GGYM_CHECK(lns_res.best_score == 0);
}

void test_pareto_and_moastar() {
    // 1. Pareto utilities
    const gene_gym::pareto::CostVector a{2.0, 3.0};
    const gene_gym::pareto::CostVector b{2.0, 4.0};
    const gene_gym::pareto::CostVector c{3.0, 2.0};
    GGYM_CHECK(gene_gym::pareto::strictly_dominates(a, b));
    GGYM_CHECK(!gene_gym::pareto::strictly_dominates(a, a));
    GGYM_CHECK(gene_gym::pareto::weakly_dominates(a, a));
    GGYM_CHECK(!gene_gym::pareto::strictly_dominates(a, c));

    auto front = gene_gym::pareto::filter_nondominated({a, b, c, a});
    GGYM_CHECK(front.size() == 2);
    GGYM_CHECK(front[0] == a && front[1] == c);

    // 2. Unreachable grid
    gene_gym::GridMOAProblem blocked;
    blocked.rows = 3;
    blocked.cols = 3;
    blocked.start = {0, 0};
    blocked.goal = {2, 2};
    blocked.passable = {
        {true, true, false},
        {true, false, true},
        {false, true, true},
    };
    auto blocked_res = gene_gym::GridMOAStar::solve(blocked);
    GGYM_CHECK(!blocked_res.solvable);
    GGYM_CHECK(blocked_res.solutions.empty());

    // 3. Multi-objective grid with shortcut vs safe detour vs strictly dominated corridor + dead-end
    // Row 0: S(1,0)  .(1,0)  .(1,0)  G(1,0)
    // Row 1: .(1,0)  #       #       .(1,0)
    // Row 2: .(1,0)  H(1,1)  .(1,0)  .(1,0)  -> dead-end at (3,0) should be trimmed
    // Row 3: .(1,0)  #       #       #
    gene_gym::GridMOAProblem mo;
    mo.rows = 4;
    mo.cols = 4;
    mo.start = {0, 0};
    mo.goal = {0, 3};
    mo.passable = {
        {true, true, true, true},
        {true, false, false, true},
        {true, true, true, true},
        {true, false, false, false},
    };
    mo.cell_costs.assign(4, std::vector<std::vector<double>>(4, {1.0, 0.0}));
    mo.cell_costs[2][1] = {1.0, 1.0}; // Hazard on lower route
    mo.keypoints = {{2, 2}};          // Mandatory keypoint forces going via lower route or detour:
    //Wait: top direct is len 4, safe; via keypoint (2,2) routes:
    // Route A: (0,0)->(1,0)->(2,0)->(2,1)[H]->(2,2)[K]->(2,3)->(1,3)->(0,3) : len 8, hazard 1
    // Wait: let's add a safe longer loop? Even better, compare WITHOUT keypoint first, or add upper loop:
    // Actually with keypoint at (2,2), Route B goes via top corridor down right side to (2,2) and back!
    // (0,0)->(0,1)->(0,2)->(0,3)->(1,3)->(2,3)->(2,2)[K]->(2,3)->(1,3)->(0,3): len 10, hazard 0!
    // Look! Route A = {8, 1}, Route B = {10, 0} -> genuine 2-point Pareto front!
    auto mo_res = gene_gym::GridMOAStar::solve(mo);
    GGYM_CHECK(mo_res.solvable);
    GGYM_CHECK(mo_res.completed);
    GGYM_CHECK(mo_res.solutions.size() == 2);
    GGYM_CHECK((mo_res.solutions[0].objectives == std::vector<double>{8.0, 1.0}));
    GGYM_CHECK((mo_res.solutions[1].objectives == std::vector<double>{10.0, 0.0}));

    // Validate reconstructed paths are 4-connected, passable, visit keypoint, and match objective cost.
    for (const auto &group : mo_res.solutions) {
        GGYM_CHECK(!group.paths.empty());
        for (const auto &path : group.paths) {
            GGYM_CHECK(path.front() == mo.start);
            GGYM_CHECK(path.back() == mo.goal);
            bool saw_key = false;
            std::vector<double> sum_cost(2, 0.0);
            for (std::size_t idx = 0; idx < path.size(); ++idx) {
                const auto pt = path[idx];
                GGYM_CHECK(mo.passable[pt.row][pt.col]);
                if (pt == mo.keypoints[0]) {
                    saw_key = true;
                }
                sum_cost[0] += mo.cell_costs[pt.row][pt.col][0];
                sum_cost[1] += mo.cell_costs[pt.row][pt.col][1];
                if (idx > 0) {
                    const int dr = std::abs(pt.row - path[idx - 1].row);
                    const int dc = std::abs(pt.col - path[idx - 1].col);
                    GGYM_CHECK(dr + dc == 1);
                }
            }
            GGYM_CHECK(saw_key);
            GGYM_CHECK(sum_cost == group.objectives);
        }
    }

    // 4. >=3 keypoints triggers Kruskal MST branch in heuristic
    gene_gym::GridMOAProblem multi_kp;
    multi_kp.rows = 5;
    multi_kp.cols = 5;
    multi_kp.start = {0, 0};
    multi_kp.goal = {4, 4};
    multi_kp.passable.assign(5, std::vector<bool>(5, true));
    multi_kp.passable[2][2] = false;
    multi_kp.keypoints = {{0, 4}, {4, 0}, {1, 3}, {3, 1}};
    auto kp_res = gene_gym::GridMOAStar::solve(multi_kp, {1, 0});
    GGYM_CHECK(kp_res.solvable);
    GGYM_CHECK(kp_res.solutions.size() == 1);
    GGYM_CHECK(kp_res.solutions[0].paths.size() == 1);
    const auto &kp_path = kp_res.solutions[0].paths[0];
    GGYM_CHECK(static_cast<double>(kp_path.size()) == kp_res.solutions[0].objectives[0]);
    for (const auto &kp : multi_kp.keypoints) {
        GGYM_CHECK(std::find(kp_path.begin(), kp_path.end(), kp) != kp_path.end());
    }
}

void test_bounds_benchmarks_de_tabu_and_history() {
    // 1. Standard benchmark functions
    GGYM_CHECK(std::abs(gene_gym::benchmarks::sphere({0.0, 0.0, 0.0})) < 1e-12);
    GGYM_CHECK(std::abs(gene_gym::benchmarks::rastrigin({0.0, 0.0, 0.0})) < 1e-12);
    GGYM_CHECK(std::abs(gene_gym::benchmarks::rosenbrock({1.0, 1.0, 1.0})) < 1e-12);
    GGYM_CHECK(std::abs(gene_gym::benchmarks::ackley({0.0, 0.0, 0.0})) < 1e-12);

    // 2. Bounds clamping & reflection
    {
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
    }

    // 3. Bounded PSO / WOA / DE with convergence history on Sphere & Rastrigin
    const auto bounds = gene_gym::ContinuousBounds::clamp(-5.12, 5.12);
    auto check_nonincreasing = [](const std::vector<double> &hist) {
        GGYM_CHECK(!hist.empty());
        for (std::size_t i = 1; i < hist.size(); ++i) {
            GGYM_CHECK(hist[i] <= hist[i - 1] + 1e-12);
        }
    };

    gene_gym::PSOConfig pso_cfg;
    pso_cfg.num_particles = 40;
    pso_cfg.max_epochs = 250;
    pso_cfg.patience = 0;
    pso_cfg.bounds = bounds;
    pso_cfg.record_history = true;
    pso_cfg.seed = 42;
    auto pso_res = gene_gym::ParticleSwarm::solve_continuous(
        4, bounds, gene_gym::benchmarks::sphere, pso_cfg);
    GGYM_CHECK(pso_res.best_score < 1e-2);
    for (double x : pso_res.best_solution) {
        GGYM_CHECK(x >= -5.12 && x <= 5.12);
    }
    check_nonincreasing(pso_res.history);

    gene_gym::WOAConfig woa_cfg;
    woa_cfg.population_size = 40;
    woa_cfg.max_epochs = 250;
    woa_cfg.patience = 0;
    woa_cfg.record_history = true;
    woa_cfg.seed = 42;
    auto woa_res = gene_gym::WhaleOptimization::solve_continuous(
        4, gene_gym::ContinuousBounds::reflect(-5.12, 5.12), gene_gym::benchmarks::sphere, woa_cfg);
    GGYM_CHECK(woa_res.best_score < 1e-2);
    for (double x : woa_res.best_solution) {
        GGYM_CHECK(x >= -5.12 && x <= 5.12);
    }
    check_nonincreasing(woa_res.history);

    gene_gym::DEConfig de_cfg;
    de_cfg.population_size = 50;
    de_cfg.max_epochs = 400;
    de_cfg.patience = 0;
    de_cfg.crossover_rate = 0.3;
    de_cfg.record_history = true;
    de_cfg.seed = 42;
    auto de_res = gene_gym::DifferentialEvolution::solve_continuous(
        5, bounds, gene_gym::benchmarks::rastrigin, de_cfg);
    GGYM_CHECK(de_res.best_score < 1e-2);
    for (double x : de_res.best_solution) {
        GGYM_CHECK(x >= -5.12 && x <= 5.12);
    }
    check_nonincreasing(de_res.history);

    gene_gym::DEConfig deb_cfg;
    deb_cfg.population_size = 50;
    deb_cfg.max_epochs = 400;
    deb_cfg.patience = 0;
    deb_cfg.strategy = gene_gym::DEStrategy::Best1Bin;
    deb_cfg.seed = 42;
    auto deb_res = gene_gym::DifferentialEvolution::solve_continuous(
        5,
        gene_gym::ContinuousBounds::clamp(-32.768, 32.768),
        gene_gym::benchmarks::ackley,
        deb_cfg);
    GGYM_CHECK(deb_res.best_score < 1e-6);

    // 4. Tabu Search on bipartite K_{4,4} Max-Cut (optimal cut = 16) + history monotonicity
    std::mt19937 rng(7);
    auto k44 = gene_gym::graph::bipartite_graph(8, rng);
    int max_possible = 0;
    for (const auto &adj : k44) {
        max_possible += static_cast<int>(adj.size());
    }
    max_possible /= 2;

    gene_gym::TabuConfig tabu_cfg;
    tabu_cfg.max_iterations = 100;
    tabu_cfg.patience = 25;
    tabu_cfg.tabu_tenure = 3;
    tabu_cfg.record_history = true;
    tabu_cfg.seed = 7;

    auto tabu_res = gene_gym::TabuSearch::solve(
        std::vector<int>{0, 1, 0, 1, 0, 1, 0, 1},
        [&](const std::vector<int> &p) { return evaluate_cut(k44, p); },
        [](int a, int b) { return a > b; },
        [](const std::vector<int> &p, int, std::mt19937 &) {
            std::vector<gene_gym::TabuNeighbor<std::vector<int>, int>> nb;
            for (int u = 0; u < static_cast<int>(p.size()); ++u) {
                auto cand = p;
                cand[u] = 1 - cand[u];
                nb.push_back({std::move(cand), u});
            }
            return nb;
        },
        tabu_cfg);
    GGYM_CHECK(tabu_res.best_score == max_possible);
    GGYM_CHECK(!tabu_res.history.empty());
    for (std::size_t i = 1; i < tabu_res.history.size(); ++i) {
        GGYM_CHECK(tabu_res.history[i] >= tabu_res.history[i - 1]);
    }
}

void test_nsga2() {
    // 1. Analytical ZDT1 / ZDT3 checks at endpoints
    {
        const auto p0 = gene_gym::benchmarks::zdt1({0.0, 0.0, 0.0});
        const auto p1 = gene_gym::benchmarks::zdt1({1.0, 0.0, 0.0});
        GGYM_CHECK(std::abs(p0[0] - 0.0) < 1e-12 && std::abs(p0[1] - 1.0) < 1e-12);
        GGYM_CHECK(std::abs(p1[0] - 1.0) < 1e-12 && std::abs(p1[1] - 0.0) < 1e-12);
    }

    // 2. Continuous NSGA-II on 10D ZDT1
    gene_gym::NSGA2Config cfg;
    cfg.population_size = 80;
    cfg.max_epochs = 220;
    cfg.record_history = true;
    cfg.seed = 42;

    const auto zdt1_res =
        gene_gym::NSGA2::solve_continuous(10, 0.0, 1.0, gene_gym::benchmarks::zdt1, cfg);
    GGYM_CHECK(zdt1_res.pareto_front.size() >= 30);
    GGYM_CHECK(static_cast<int>(zdt1_res.history.size()) == cfg.max_epochs);
    GGYM_CHECK(zdt1_res.pareto_front.front().objectives[0] < 0.05);
    GGYM_CHECK(zdt1_res.pareto_front.back().objectives[0] > 0.90);

    double max_err = 0.0;
    for (std::size_t i = 0; i < zdt1_res.pareto_front.size(); ++i) {
        const auto &a = zdt1_res.pareto_front[i];
        GGYM_CHECK(a.genome.size() == 10);
        for (double v : a.genome) {
            GGYM_CHECK(v >= 0.0 && v <= 1.0);
        }
        const double err =
            std::abs(a.objectives[1] - (1.0 - std::sqrt(std::max(0.0, a.objectives[0]))));
        max_err = std::max(max_err, err);
        for (std::size_t j = 0; j < zdt1_res.pareto_front.size(); ++j) {
            GGYM_CHECK(!gene_gym::pareto::strictly_dominates(
                zdt1_res.pareto_front[j].objectives, a.objectives));
        }
    }
    GGYM_CHECK(max_err < 0.06);

    // 3. Disconnected Pareto front on 10D ZDT3
    const auto zdt3_res =
        gene_gym::NSGA2::solve_continuous(10, 0.0, 1.0, gene_gym::benchmarks::zdt3, cfg);
    GGYM_CHECK(zdt3_res.pareto_front.size() >= 30);
    GGYM_CHECK(zdt3_res.pareto_front.front().objectives[0] < 0.05);
    GGYM_CHECK(zdt3_res.pareto_front.back().objectives[0] > 0.75);

    // 4. Bi-objective permutation NSGA-II on a 6-city dual-cycle instance
    // Forward cycle i -> (i+1)%6 has obj0 = 6, obj1 = 60.
    // Even/odd skip-like alternative or constructed trade-off:
    // Let's construct obj0 cheap along cycle 0-1-2-3-4-5-0 (cost 6, obj1 30),
    // and obj1 cheap along cycle 0-2-4-1-3-5-0 (cost 6, obj0 30).
    const int n = 6;
    std::vector<std::vector<int>> c0(n, std::vector<int>(n, 10));
    std::vector<std::vector<int>> c1(n, std::vector<int>(n, 10));
    const std::vector<int> tour_a = {0, 1, 2, 3, 4, 5};
    const std::vector<int> tour_b = {0, 2, 4, 1, 3, 5};
    for (int i = 0; i < n; ++i) {
        c0[tour_a[i]][tour_a[(i + 1) % n]] = 1;
        c0[tour_a[(i + 1) % n]][tour_a[i]] = 1;
        c1[tour_b[i]][tour_b[(i + 1) % n]] = 1;
        c1[tour_b[(i + 1) % n]][tour_b[i]] = 1;
    }

    gene_gym::NSGA2Config pcfg;
    pcfg.population_size = 60;
    pcfg.max_epochs = 120;
    pcfg.crossover_rate = 0.85;
    pcfg.mutation_rate = 0.3;
    pcfg.seed = 42;

    const auto p_res = gene_gym::NSGA2::solve_permutation(
        n,
        [&](const std::vector<int> &perm) -> gene_gym::pareto::CostVector {
            int s0 = 0;
            int s1 = 0;
            for (int i = 0; i < n; ++i) {
                const int u = perm[i];
                const int v = perm[(i + 1) % n];
                s0 += c0[u][v];
                s1 += c1[u][v];
            }
            return {static_cast<double>(s0), static_cast<double>(s1)};
        },
        pcfg);
    GGYM_CHECK(!p_res.pareto_front.empty());
    bool found_a = false;
    bool found_b = false;
    for (const auto &sol : p_res.pareto_front) {
        if (sol.objectives[0] == 6.0) {
            found_a = true;
        }
        if (sol.objectives[1] == 6.0) {
            found_b = true;
        }
    }
    GGYM_CHECK(found_a && found_b);
}

void test_convenience_wrappers() {
    // 1. SimulatedAnnealing::solve_continuous with bounds
    gene_gym::SAConfig sa_cont_cfg;
    sa_cont_cfg.initial_temp = 50.0;
    sa_cont_cfg.min_temp = 1e-8;
    sa_cont_cfg.max_iterations = 8000;
    sa_cont_cfg.bounds = gene_gym::ContinuousBounds::clamp(-5.12, 5.12);
    sa_cont_cfg.seed = 42;
    auto sa_cont_res = gene_gym::SimulatedAnnealing::solve_continuous(
        4,
        gene_gym::ContinuousBounds::clamp(-5.12, 5.12),
        gene_gym::benchmarks::sphere,
        sa_cont_cfg,
        gene_gym::cooling::exponential(0.998));
    GGYM_CHECK(sa_cont_res.best_score < 1e-2);
    for (double x : sa_cont_res.best_solution) {
        GGYM_CHECK(x >= -5.12 && x <= 5.12);
    }

    // 2. SimulatedAnnealing::solve_discrete (default minimize vs maximize)
    gene_gym::SAConfig sa_disc_cfg;
    sa_disc_cfg.initial_temp = 50.0;
    sa_disc_cfg.min_temp = 1e-5;
    sa_disc_cfg.max_iterations = 2000;
    sa_disc_cfg.seed = 7;
    auto sa_min_res = gene_gym::SimulatedAnnealing::solve_discrete(
        5,
        0,
        3,
        [](const std::vector<int> &v) {
            int sum = 0;
            for (int x : v) {
                sum += (x - 2) * (x - 2);
            }
            return sum;
        },
        sa_disc_cfg);
    GGYM_CHECK(sa_min_res.best_score == 0);

    auto sa_max_res = gene_gym::SimulatedAnnealing::solve_discrete(
        5,
        0,
        1,
        [](const std::vector<int> &v) { return std::accumulate(v.begin(), v.end(), 0); },
        std::greater<>{},
        sa_disc_cfg);
    GGYM_CHECK(sa_max_res.best_score == 5);

    // 3. SimulatedAnnealing::solve_permutation & TabuSearch::solve_permutation (6-city cycle = 6)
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

    gene_gym::SAConfig sa_perm_cfg;
    sa_perm_cfg.initial_temp = 200.0;
    sa_perm_cfg.min_temp = 1e-6;
    sa_perm_cfg.max_iterations = 4000;
    sa_perm_cfg.seed = 42;
    auto sa_perm_res = gene_gym::SimulatedAnnealing::solve_permutation(n, eval_tour, sa_perm_cfg);
    GGYM_CHECK(sa_perm_res.best_score == 6);

    gene_gym::TabuConfig tabu_perm_cfg;
    tabu_perm_cfg.max_iterations = 80;
    tabu_perm_cfg.patience = 20;
    tabu_perm_cfg.tabu_tenure = 5;
    tabu_perm_cfg.seed = 42;
    auto tabu_perm_res = gene_gym::TabuSearch::solve_permutation(n, eval_tour, tabu_perm_cfg);
    GGYM_CHECK(tabu_perm_res.best_score == 6);

    // Sampled 2-opt neighborhood path for n > 24
    gene_gym::TabuConfig tabu_large_cfg;
    tabu_large_cfg.max_iterations = 20;
    tabu_large_cfg.neighbor_sample_size = 16;
    tabu_large_cfg.seed = 7;
    auto tabu_large = gene_gym::TabuSearch::solve_permutation(
        28, [](const std::vector<int> &p) { return p.front(); }, tabu_large_cfg);
    GGYM_CHECK(tabu_large.best_score == 0);

    // 4. TabuSearch::solve_discrete on random bipartite Max-Cut (optimal = total edge count) and multi-value integers
    std::mt19937 rng(7);
    auto bip = gene_gym::graph::bipartite_graph(8, rng);
    int bip_edges = 0;
    for (const auto &adj : bip) {
        bip_edges += static_cast<int>(adj.size());
    }
    bip_edges /= 2;
    auto tabu_cut = gene_gym::TabuSearch::solve_discrete(
        8,
        0,
        1,
        [&](const std::vector<int> &p) { return evaluate_cut(bip, p); },
        std::greater<>{},
        tabu_perm_cfg);
    GGYM_CHECK(tabu_cut.best_score == bip_edges);

    auto tabu_int = gene_gym::TabuSearch::solve_discrete(
        4,
        0,
        3,
        [](const std::vector<int> &v) {
            int s = 0;
            for (int x : v) {
                s += (x - 3) * (x - 3);
            }
            return s;
        },
        tabu_perm_cfg);
    GGYM_CHECK(tabu_int.best_score == 0);

    // 5. Default-minimization shorthands on GA, HLNS, WOA, HGWA (no explicit <Score> or comparator)
    gene_gym::GAConfig ga_cfg;
    ga_cfg.population_size = 40;
    ga_cfg.max_epochs = 120;
    ga_cfg.seed = 42;
    GGYM_CHECK(gene_gym::GeneticAlgorithm::solve_permutation(n, eval_tour, ga_cfg).best_score == 6);
    GGYM_CHECK(gene_gym::GeneticAlgorithm::solve_discrete(
                   4, 0, 2, [](const std::vector<int> &v) {
                       return std::accumulate(v.begin(), v.end(), 0);
                   },
                   ga_cfg)
                   .best_score == 0);

    gene_gym::HLNSConfig hlns_cfg;
    hlns_cfg.population_size = 40;
    hlns_cfg.max_epochs = 120;
    hlns_cfg.seed = 42;
    GGYM_CHECK(gene_gym::TraceGuidedHLNS::solve_permutation(n, eval_tour, hlns_cfg).best_score == 6);

    gene_gym::WOAConfig woa_cfg;
    woa_cfg.population_size = 30;
    woa_cfg.max_epochs = 100;
    woa_cfg.seed = 42;
    GGYM_CHECK(gene_gym::WhaleOptimization::solve_discrete(
                   4, 0, 2, [](const std::vector<int> &v) {
                       return std::accumulate(v.begin(), v.end(), 0);
                   },
                   woa_cfg)
                   .best_score == 0);

    gene_gym::HybridGAWOAConfig hgwa_cfg;
    hgwa_cfg.population_size = 30;
    hgwa_cfg.max_epochs = 100;
    hgwa_cfg.seed = 42;
    GGYM_CHECK(gene_gym::HybridGAWOA::solve_discrete(
                   4, 0, 2, [](const std::vector<int> &v) {
                       return std::accumulate(v.begin(), v.end(), 0);
                   },
                   hgwa_cfg)
                   .best_score == 0);

    // 6. NSGA2::solve_discrete on bi-objective binary trade-off (min sum(x), min sum(1 - x))
    gene_gym::NSGA2Config nsga_cfg;
    nsga_cfg.population_size = 40;
    nsga_cfg.max_epochs = 60;
    nsga_cfg.seed = 42;
    auto nsga_disc = gene_gym::NSGA2::solve_discrete(
        5,
        0,
        1,
        [](const std::vector<int> &v) -> gene_gym::pareto::CostVector {
            int ones = std::accumulate(v.begin(), v.end(), 0);
            return {static_cast<double>(ones), static_cast<double>(5 - ones)};
        },
        nsga_cfg);
    GGYM_CHECK(nsga_disc.pareto_front.size() >= 6);
    GGYM_CHECK(nsga_disc.pareto_front.front().objectives[0] == 0.0);
    GGYM_CHECK(nsga_disc.pareto_front.back().objectives[1] == 0.0);

    // 7. GeneticAlgorithm::solve_continuous (bounded SBX + polynomial mutation)
    gene_gym::GAConfig ga_cont_cfg;
    ga_cont_cfg.population_size = 60;
    ga_cont_cfg.max_epochs = 250;
    ga_cont_cfg.patience = 0;
    ga_cont_cfg.seed = 42;
    auto ga_cont_res = gene_gym::GeneticAlgorithm::solve_continuous(
        4, gene_gym::ContinuousBounds::clamp(-5.12, 5.12), gene_gym::benchmarks::sphere, ga_cont_cfg);
    GGYM_CHECK(ga_cont_res.best_score < 1e-2);
    for (double x : ga_cont_res.best_solution) {
        GGYM_CHECK(x >= -5.12 && x <= 5.12);
    }

    // 8. COEAS::solve_permutation on 6-city cycle (maximizing 1.0 / tour_length)
    gene_gym::COEASConfig coeas_p_cfg;
    coeas_p_cfg.population_size = 40;
    coeas_p_cfg.max_epochs = 150;
    coeas_p_cfg.patience = 30;
    coeas_p_cfg.seed = 42;
    auto coeas_p_res = gene_gym::COEAS::solve_permutation(
        n,
        [&](const std::vector<int> &t) { return 1.0 / static_cast<double>(eval_tour(t)); },
        [&](const std::vector<int> &t) { return 1.0 / static_cast<double>(eval_tour(t)); },
        coeas_p_cfg);
    GGYM_CHECK(std::abs(coeas_p_res.best_score - 1.0 / 6.0) < 1e-9);
}

void test_input_validation() {
    auto expects_invalid = [](auto &&fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        GGYM_CHECK(threw);
    };

    expects_invalid([]() { gene_gym::DisjointSetUnion dsu(0); });
    expects_invalid([]() {
        std::vector<double> x{0.0};
        gene_gym::apply_bounds(x, gene_gym::ContinuousBounds::clamp(5.0, -5.0));
    });
    expects_invalid([]() { (void)gene_gym::benchmarks::rosenbrock({1.0}); });
    expects_invalid([]() { (void)gene_gym::benchmarks::ackley({}); });

    auto dummy_cont = [](const std::vector<double> &) { return 0.0; };
    auto dummy_disc = [](const std::vector<int> &) { return 0; };
    auto dummy_mo = [](const std::vector<double> &) { return std::vector<double>{0.0, 0.0}; };

    expects_invalid([&]() {
        gene_gym::ParticleSwarm::solve_continuous(0, -1.0, 1.0, dummy_cont);
    });
    expects_invalid([&]() {
        gene_gym::ParticleSwarm::solve_continuous(2, 5.0, 1.0, dummy_cont);
    });
    expects_invalid([&]() {
        gene_gym::DifferentialEvolution::solve_continuous(0, -1.0, 1.0, dummy_cont);
    });
    expects_invalid([&]() {
        gene_gym::DEConfig bad_de;
        bad_de.population_size = 3;
        gene_gym::DifferentialEvolution::solve_continuous(2, -1.0, 1.0, dummy_cont, bad_de);
    });
    expects_invalid([&]() {
        gene_gym::GeneticAlgorithm::solve_discrete(3, 5, 1, dummy_disc);
    });
    expects_invalid([&]() {
        gene_gym::WhaleOptimization::solve_discrete(3, 5, 1, dummy_disc);
    });
    expects_invalid([&]() {
        gene_gym::AntColony::solve_permutation(1, dummy_disc);
    });
    expects_invalid([&]() {
        gene_gym::SimulatedAnnealing::solve_permutation(1, dummy_disc);
    });
    expects_invalid([&]() {
        gene_gym::TabuSearch::solve_permutation(1, dummy_disc);
    });
    expects_invalid([&]() {
        gene_gym::NSGA2Config bad_nsga;
        bad_nsga.population_size = 2;
        gene_gym::NSGA2::solve_continuous(2, 0.0, 1.0, dummy_mo, bad_nsga);
    });
    expects_invalid([]() {
        gene_gym::GridMOAProblem bad_grid;
        bad_grid.rows = 0;
        bad_grid.cols = 3;
        (void)gene_gym::GridMOAStar::solve(bad_grid);
    });
    expects_invalid([]() {
        gene_gym::GridMOAProblem bad_costs;
        bad_costs.rows = 2;
        bad_costs.cols = 2;
        bad_costs.start = {0, 0};
        bad_costs.goal = {1, 1};
        bad_costs.passable.assign(2, std::vector<bool>(2, true));
        bad_costs.cell_costs.assign(2, std::vector<std::vector<double>>(2, {-1.0}));
        (void)gene_gym::GridMOAStar::solve(bad_costs);
    });
}

} // namespace

int main() {
    test_dsu();
    test_graph_generators();
    test_simulated_annealing();
    test_aco_tsp();
    test_continuous_pso();
    test_max_cut_pso();
    test_ga_and_woa();
    test_coeas();
    test_permutation_ga_and_hlns();
    test_pareto_and_moastar();
    test_bounds_benchmarks_de_tabu_and_history();
    test_nsga2();
    test_convenience_wrappers();
    test_input_validation();
    std::cout << "All gene-gym tests passed!\n";
    return 0;
}
