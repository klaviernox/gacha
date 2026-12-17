#include "gacha/algorithms/evolutionary/moead.hpp"
#include "gacha/algorithms/evolutionary/nsga2.hpp"
#include "gacha/algorithms/evolutionary/nsga3.hpp"
#include "gacha/algorithms/graph/grid_moastar.hpp"
#include "gacha/benchmarks/engineering.hpp"
#include "gacha/benchmarks/functions.hpp"
#include "gacha/core/pareto.hpp"
#include "gacha/metrics/multi_objective.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <vector>

namespace {

void test_nsga2() {
    gacha::NSGA2Config cfg;
    cfg.population_size = 80;
    cfg.max_epochs = 220;
    cfg.record_history = true;

    const auto zdt1_res =
        gacha::NSGA2::solve_continuous(10, 0.0, 1.0, gacha::benchmarks::zdt1, cfg);
    GACHA_CHECK(zdt1_res.pareto_front.size() >= 30);
    GACHA_CHECK(static_cast<int>(zdt1_res.history.size()) == cfg.max_epochs);
    GACHA_CHECK(zdt1_res.eval_count > 0);
    GACHA_CHECK(zdt1_res.pareto_front.front().objectives[0] < 0.05);
    GACHA_CHECK(zdt1_res.pareto_front.back().objectives[0] > 0.90);

    const auto zdt1_obj = gacha::metrics::extract_objectives(zdt1_res.pareto_front);
    const auto zdt1_ref = gacha::benchmarks::zdt1_reference_front(100);
    GACHA_CHECK(gacha::metrics::igd(zdt1_obj, zdt1_ref) < 0.05);
    GACHA_CHECK(gacha::metrics::hypervolume_2d(zdt1_obj, std::array{1.1, 1.1}) > 0.6);

    double max_err = 0.0;
    for (std::size_t i = 0; i < zdt1_res.pareto_front.size(); ++i) {
        const auto &a = zdt1_res.pareto_front[i];
        const double err =
            std::abs(a.objectives[1] - (1.0 - std::sqrt(std::max(0.0, a.objectives[0]))));
        max_err = std::max(max_err, err);
        for (std::size_t j = 0; j < zdt1_res.pareto_front.size(); ++j) {
            GACHA_CHECK(!gacha::pareto::strictly_dominates(
                zdt1_res.pareto_front[j].objectives, a.objectives));
        }
    }
    GACHA_CHECK(max_err < 0.06);

    const auto zdt3_res =
        gacha::NSGA2::solve_continuous(10, 0.0, 1.0, gacha::benchmarks::zdt3, cfg);
    GACHA_CHECK(zdt3_res.pareto_front.size() >= 30);
    GACHA_CHECK(zdt3_res.pareto_front.front().objectives[0] < 0.05);
    GACHA_CHECK(zdt3_res.pareto_front.back().objectives[0] > 0.75);

    // Bi-objective discrete binary trade-off
    gacha::NSGA2Config disc_cfg;
    disc_cfg.population_size = 40;
    disc_cfg.max_epochs = 60;
    auto nsga_disc = gacha::NSGA2::solve_discrete(
        5,
        0,
        1,
        [](const std::vector<int> &v) -> gacha::pareto::CostVector {
            int ones = std::accumulate(v.begin(), v.end(), 0);
            return {static_cast<double>(ones), static_cast<double>(5 - ones)};
        },
        disc_cfg);
    GACHA_CHECK(nsga_disc.pareto_front.size() >= 6);
    GACHA_CHECK(nsga_disc.pareto_front.front().objectives[0] == 0.0);
    GACHA_CHECK(nsga_disc.pareto_front.back().objectives[1] == 0.0);

    // Bi-objective permutation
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
    gacha::NSGA2Config pcfg;
    pcfg.population_size = 60;
    pcfg.max_epochs = 120;
    pcfg.crossover_rate = 0.85;
    pcfg.mutation_rate = 0.3;
    const auto p_res = gacha::NSGA2::solve_permutation(
        n,
        [&](const std::vector<int> &perm) -> gacha::pareto::CostVector {
            int s0 = 0, s1 = 0;
            for (int i = 0; i < n; ++i) {
                const int u = perm[i];
                const int v = perm[(i + 1) % n];
                s0 += c0[u][v];
                s1 += c1[u][v];
            }
            return {static_cast<double>(s0), static_cast<double>(s1)};
        },
        pcfg);
    bool found_a = false, found_b = false;
    for (const auto &sol : p_res.pareto_front) {
        if (sol.objectives[0] == 6.0) found_a = true;
        if (sol.objectives[1] == 6.0) found_b = true;
    }
    GACHA_CHECK(found_a && found_b);

    // MOEA/D on 2D ZDT1 and 3D DTLZ2
    gacha::MOEADConfig moead_cfg;
    moead_cfg.population_size = 80;
    moead_cfg.max_epochs = 200;
    moead_cfg.neighbor_size = 15;
    moead_cfg.record_history = true;
    const auto moead_zdt1 =
        gacha::MOEAD::solve_continuous(10, 0.0, 1.0, gacha::benchmarks::zdt1, moead_cfg);
    GACHA_CHECK(moead_zdt1.pareto_front.size() >= 20);
    const auto moead_z1_obj = gacha::metrics::extract_objectives(moead_zdt1.pareto_front);
    GACHA_CHECK(gacha::metrics::igd(moead_z1_obj, zdt1_ref) < 0.08);
    GACHA_CHECK(gacha::metrics::hypervolume_2d(moead_z1_obj, std::array{1.1, 1.1}) > 0.6);

    gacha::MOEADConfig dtlz_cfg;
    dtlz_cfg.population_size = 91; // C(12 + 2, 2) = 91 for 3D simplex
    dtlz_cfg.max_epochs = 160;
    dtlz_cfg.method = gacha::DecompositionMethod::PBI;
    const auto moead_dtlz2 =
        gacha::MOEAD::solve_continuous(7, 0.0, 1.0, gacha::benchmarks::dtlz2_3d, dtlz_cfg);
    GACHA_CHECK(moead_dtlz2.pareto_front.size() >= 25);
    const auto dtlz2_obj = gacha::metrics::extract_objectives(moead_dtlz2.pareto_front);
    const auto dtlz2_ref = gacha::benchmarks::dtlz2_reference_front(3, 12);
    GACHA_CHECK(gacha::metrics::igd(dtlz2_obj, dtlz2_ref) < 0.15);
    GACHA_CHECK(gacha::metrics::hypervolume(dtlz2_obj, std::array{1.2, 1.2, 1.2}, 25000, 42) > 0.4);

    // NSGA-III on 3D DTLZ2
    gacha::NSGA3Config nsga3_cfg;
    nsga3_cfg.population_size = 91;
    nsga3_cfg.max_epochs = 160;
    nsga3_cfg.record_history = true;
    const auto nsga3_dtlz2 =
        gacha::NSGA3::solve_continuous(7, 0.0, 1.0, gacha::benchmarks::dtlz2_3d, nsga3_cfg);
    GACHA_CHECK(nsga3_dtlz2.pareto_front.size() >= 30);
    const auto nsga3_obj = gacha::metrics::extract_objectives(nsga3_dtlz2.pareto_front);
    GACHA_CHECK(gacha::metrics::igd(nsga3_obj, dtlz2_ref) < 0.12);
    GACHA_CHECK(gacha::metrics::hypervolume(nsga3_obj, std::array{1.2, 1.2, 1.2}, 25000, 42) > 0.45);

    // Constrained Multi-Objective Optimization (Binh & Korn via NSGA-II, MOEA/D, NSGA-III)
    gacha::NSGA2Config cmo_cfg;
    cmo_cfg.population_size = 60;
    cmo_cfg.max_epochs = 120;
    const auto bk_nsga2 = gacha::NSGA2::solve_continuous(
        2, gacha::benchmarks::engineering::binh_korn_bounds(),
        gacha::benchmarks::engineering::binh_korn, cmo_cfg);
    GACHA_CHECK(bk_nsga2.pareto_front.size() >= 20);
    for (const auto &sol : bk_nsga2.pareto_front) {
        GACHA_CHECK(sol.is_feasible());
    }

    gacha::MOEADConfig cmoead_cfg;
    cmoead_cfg.population_size = 60;
    cmoead_cfg.max_epochs = 120;
    cmoead_cfg.neighbor_size = 12;
    const auto bk_moead = gacha::MOEAD::solve_continuous(
        2, gacha::benchmarks::engineering::binh_korn_bounds(),
        gacha::benchmarks::engineering::binh_korn, cmoead_cfg);
    GACHA_CHECK(bk_moead.pareto_front.size() >= 15);
    for (const auto &sol : bk_moead.pareto_front) {
        GACHA_CHECK(sol.is_feasible());
    }

    gacha::NSGA3Config cnsga3_cfg;
    cnsga3_cfg.population_size = 60;
    cnsga3_cfg.max_epochs = 120;
    const auto bk_nsga3 = gacha::NSGA3::solve_continuous(
        2, gacha::benchmarks::engineering::binh_korn_bounds(),
        gacha::benchmarks::engineering::binh_korn, cnsga3_cfg);
    GACHA_CHECK(bk_nsga3.pareto_front.size() >= 15);
    for (const auto &sol : bk_nsga3.pareto_front) {
        GACHA_CHECK(sol.is_feasible());
    }

    // Mixed-integer multi-objective via NSGA2::solve_mixed
    const gacha::encoding::MixedSpace mo_mix_space{
        gacha::encoding::ContinuousSpace::from_bounds(1, gacha::ContinuousBounds::clamp(0.0, 1.0)),
        {{0, 3}}};
    gacha::NSGA2Config mix_mo_cfg;
    mix_mo_cfg.population_size = 40;
    mix_mo_cfg.max_epochs = 80;
    const auto mix_mo_res = gacha::NSGA2::solve_mixed(
        mo_mix_space,
        [](const gacha::encoding::MixedGenome &g) -> gacha::pareto::CostVector {
            const double x = g.continuous[0] + static_cast<double>(g.discrete[0]);
            return {x, 4.0 - x};
        },
        mix_mo_cfg);
    GACHA_CHECK(mix_mo_res.pareto_front.size() >= 10);
}

void test_moastar_and_validation() {
    gacha::GridMOAProblem blocked;
    blocked.rows = 3;
    blocked.cols = 3;
    blocked.start = {0, 0};
    blocked.goal = {2, 2};
    blocked.passable = {
        {true, true, false},
        {true, false, true},
        {false, true, true},
    };
    auto blocked_res = gacha::GridMOAStar::solve(blocked);
    GACHA_CHECK(!blocked_res.solvable && blocked_res.solutions.empty());

    gacha::GridMOAProblem mo;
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
    mo.cell_costs[2][1] = {1.0, 1.0};
    mo.keypoints = {{2, 2}};

    auto mo_res = gacha::GridMOAStar::solve(mo);
    GACHA_CHECK(mo_res.solvable && mo_res.completed);
    GACHA_CHECK(mo_res.solutions.size() == 2);
    GACHA_CHECK((mo_res.solutions[0].objectives == std::vector<double>{8.0, 1.0}));
    GACHA_CHECK((mo_res.solutions[1].objectives == std::vector<double>{10.0, 0.0}));

    for (const auto &group : mo_res.solutions) {
        GACHA_CHECK(!group.paths.empty());
        for (const auto &path : group.paths) {
            GACHA_CHECK(path.front() == mo.start && path.back() == mo.goal);
            bool saw_key = false;
            std::vector<double> sum_cost(2, 0.0);
            for (std::size_t idx = 0; idx < path.size(); ++idx) {
                const auto pt = path[idx];
                GACHA_CHECK(mo.passable[pt.row][pt.col]);
                if (pt == mo.keypoints[0]) saw_key = true;
                sum_cost[0] += mo.cell_costs[pt.row][pt.col][0];
                sum_cost[1] += mo.cell_costs[pt.row][pt.col][1];
                if (idx > 0) {
                    const int dr = std::abs(pt.row - path[idx - 1].row);
                    const int dc = std::abs(pt.col - path[idx - 1].col);
                    GACHA_CHECK(dr + dc == 1);
                }
            }
            GACHA_CHECK(saw_key && sum_cost == group.objectives);
        }
    }

    gacha::GridMOAProblem multi_kp;
    multi_kp.rows = 5;
    multi_kp.cols = 5;
    multi_kp.start = {0, 0};
    multi_kp.goal = {4, 4};
    multi_kp.passable.assign(5, std::vector<bool>(5, true));
    multi_kp.passable[2][2] = false;
    multi_kp.keypoints = {{0, 4}, {4, 0}, {1, 3}, {3, 1}};
    auto kp_res = gacha::GridMOAStar::solve(multi_kp, {1, 0});
    GACHA_CHECK(kp_res.solvable && kp_res.solutions.size() == 1);
    const auto &kp_path = kp_res.solutions[0].paths[0];
    for (const auto &kp : multi_kp.keypoints) {
        GACHA_CHECK(std::find(kp_path.begin(), kp_path.end(), kp) != kp_path.end());
    }

    // Validation
    gacha::NSGA2Config bad_nsga;
    bad_nsga.population_size = 2;
    auto dummy_mo = [](const std::vector<double> &) { return std::vector<double>{0.0, 0.0}; };
    GACHA_EXPECT_INVALID(gacha::NSGA2::solve_continuous(2, 0.0, 1.0, dummy_mo, bad_nsga));

    gacha::GridMOAProblem bad_grid;
    bad_grid.rows = 0;
    bad_grid.cols = 3;
    GACHA_EXPECT_INVALID((void)gacha::GridMOAStar::solve(bad_grid));

    gacha::GridMOAProblem bad_costs;
    bad_costs.rows = 2;
    bad_costs.cols = 2;
    bad_costs.start = {0, 0};
    bad_costs.goal = {1, 1};
    bad_costs.passable.assign(2, std::vector<bool>(2, true));
    bad_costs.cell_costs.assign(2, std::vector<std::vector<double>>(2, {-1.0}));
    GACHA_EXPECT_INVALID((void)gacha::GridMOAStar::solve(bad_costs));

    // Deep corridor (depth 25,000): verifies iterative Tarjan DFS does not stack-overflow
    gacha::GridMOAProblem deep;
    deep.rows = 1;
    deep.cols = 25000;
    deep.start = {0, 0};
    deep.goal = {0, 24999};
    deep.passable.assign(1, std::vector<bool>(25000, true));
    deep.keypoints = {{0, 12500}};
    auto deep_res = gacha::GridMOAStar::solve(deep, {1, 0});
    GACHA_CHECK(deep_res.solvable && deep_res.completed && deep_res.solutions.size() == 1);
    GACHA_CHECK(deep_res.solutions[0].objectives == std::vector<double>{25000.0});
    GACHA_CHECK(deep_res.solutions[0].paths[0].size() == 25000);

    // 15x15 open grid with default GridMOAConfig (max_paths_per_group = 16) must not blow up
    gacha::GridMOAProblem open15;
    open15.rows = 15;
    open15.cols = 15;
    open15.start = {0, 0};
    open15.goal = {14, 14};
    open15.passable.assign(15, std::vector<bool>(15, true));
    auto open15_res = gacha::GridMOAStar::solve(open15);
    GACHA_CHECK(open15_res.solvable && open15_res.completed && open15_res.solutions.size() == 1);
    GACHA_CHECK(open15_res.solutions[0].objectives == std::vector<double>{29.0});
    GACHA_CHECK(open15_res.solutions[0].paths.size() == 16);
}

} // namespace

int main() {
    test_nsga2();
    test_moastar_and_validation();
    std::cout << "test_multiobjective_and_search passed!\n";
    return 0;
}
