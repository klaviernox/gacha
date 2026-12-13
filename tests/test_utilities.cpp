#include "gacha/benchmarks/functions.hpp"
#include "gacha/benchmarks/graph_generator.hpp"
#include "gacha/core/batch_eval.hpp"
#include "gacha/core/bounds.hpp"
#include "gacha/core/constraints.hpp"
#include "gacha/core/pareto.hpp"
#include "gacha/encoding/discrete.hpp"
#include "gacha/metrics/multi_objective.hpp"
#include "gacha/metrics/single_objective.hpp"
#include "gacha/utilities/dsu.hpp"
#include "gacha/utilities/svg.hpp"
#include "test_common.hpp"

#include <array>
#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace {

bool is_connected(const gacha::graph::AdjacencyList &g) {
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

int count_edges(const gacha::graph::AdjacencyList &g) {
    int sum = 0;
    for (const auto &adj : g) {
        sum += static_cast<int>(adj.size());
    }
    GACHA_CHECK(sum % 2 == 0);
    return sum / 2;
}

void test_dsu() {
    gacha::DisjointSetUnion dsu(5);
    GACHA_CHECK(dsu.size() == 5);
    GACHA_CHECK(dsu.component_count() == 5);
    GACHA_CHECK(!dsu.is_connected());

    dsu.merge(0, 1);
    dsu.merge(2, 3);
    GACHA_CHECK(dsu.same(0, 1));
    GACHA_CHECK(!dsu.same(0, 2));
    GACHA_CHECK(dsu.component_count() == 3);

    dsu.merge(1, 2);
    dsu.merge(3, 4);
    GACHA_CHECK(dsu.is_connected());
    GACHA_CHECK(dsu.component_count() == 1);
    GACHA_CHECK(dsu.same(0, 4));
}

void test_graph_generators() {
    std::mt19937 rng(123);

    auto tree = gacha::graph::random_tree(10, rng);
    GACHA_CHECK(is_connected(tree));
    GACHA_CHECK(count_edges(tree) == 9);

    auto complete = gacha::graph::complete_graph(6);
    GACHA_CHECK(count_edges(complete) == 15);
    auto mat = gacha::graph::to_adjacency_matrix(complete);
    GACHA_CHECK(mat[0][1] == 1 && mat[0][0] == 0);

    auto sparse = gacha::graph::sparse_graph(12, rng);
    GACHA_CHECK(is_connected(sparse));

    auto bip = gacha::graph::bipartite_graph(10, rng);
    GACHA_CHECK(is_connected(bip));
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
                GACHA_CHECK(color[v] != color[u]);
            }
        }
    }

    // Default seed = 42 produces deterministic graphs across calls.
    GACHA_CHECK(gacha::graph::sparse_graph(10) == gacha::graph::sparse_graph(10));
}

void test_bounds_benchmarks_and_pareto() {
    GACHA_CHECK(std::abs(gacha::benchmarks::sphere(std::array{0.0, 0.0, 0.0})) < 1e-12);
    GACHA_CHECK(std::abs(gacha::benchmarks::rastrigin(std::array{0.0, 0.0, 0.0})) < 1e-12);
    GACHA_CHECK(std::abs(gacha::benchmarks::rosenbrock(std::array{1.0, 1.0, 1.0})) < 1e-12);
    GACHA_CHECK(std::abs(gacha::benchmarks::ackley(std::array{0.0, 0.0, 0.0})) < 1e-12);
    const auto z0 = gacha::benchmarks::zdt1(std::array{0.0, 0.0, 0.0});
    const auto z1 = gacha::benchmarks::zdt1(std::array{1.0, 0.0, 0.0});
    GACHA_CHECK(std::abs(z0[0]) < 1e-12 && std::abs(z0[1] - 1.0) < 1e-12);
    GACHA_CHECK(std::abs(z1[0] - 1.0) < 1e-12 && std::abs(z1[1]) < 1e-12);

    std::vector<double> pos{-2.5, 5.5, 0.3};
    std::vector<double> vel{-1.0, 2.0, 0.5};
    gacha::apply_bounds(pos, gacha::ContinuousBounds::clamp(-1.0, 3.0), &vel);
    GACHA_CHECK(pos[0] == -1.0 && vel[0] == 0.0);
    GACHA_CHECK(pos[1] == 3.0 && vel[1] == 0.0);
    GACHA_CHECK(pos[2] == 0.3 && vel[2] == 0.5);

    std::vector<double> rpos{-1.5, 3.5};
    std::vector<double> rvel{-1.0, 2.0};
    gacha::apply_bounds(rpos, gacha::ContinuousBounds::reflect(-1.0, 3.0), &rvel);
    GACHA_CHECK(std::abs(rpos[0] - (-0.5)) < 1e-9 && rvel[0] == 1.0);
    GACHA_CHECK(std::abs(rpos[1] - 2.5) < 1e-9 && rvel[1] == -2.0);

    const gacha::pareto::CostVector a{2.0, 3.0};
    const gacha::pareto::CostVector b{2.0, 4.0};
    const gacha::pareto::CostVector c{3.0, 2.0};
    GACHA_CHECK(gacha::pareto::strictly_dominates(a, b));
    GACHA_CHECK(!gacha::pareto::strictly_dominates(a, a));
    GACHA_CHECK(gacha::pareto::weakly_dominates(a, a));
    GACHA_CHECK(!gacha::pareto::strictly_dominates(a, c));
    const std::vector<gacha::pareto::CostVector> pts{a, b, c, a};
    auto front = gacha::pareto::filter_nondominated(pts);
    GACHA_CHECK(front.size() == 2 && front[0] == a && front[1] == c);

    GACHA_CHECK(gacha::encoding::normalized_hamming_distance(
                   std::array{1, 0, 1, 0}, std::array{1, 1, 1, 0}) == 0.25);

    // Heterogeneous per-dimension ContinuousBounds
    std::vector<double> het_pos{-5.0, 20.0};
    std::vector<double> het_vel{-1.0, 2.0};
    const auto het_bounds = gacha::ContinuousBounds::clamp({-1.0, -10.0}, {2.0, 5.0});
    gacha::apply_bounds(het_pos, het_bounds, &het_vel);
    GACHA_CHECK(het_pos[0] == -1.0 && het_vel[0] == 0.0);
    GACHA_CHECK(het_pos[1] == 5.0 && het_vel[1] == 0.0);

    // Benchmarks: Griewank, Schwefel, ZDT reference fronts
    GACHA_CHECK(std::abs(gacha::benchmarks::griewank(std::array{0.0, 0.0, 0.0})) < 1e-12);
    GACHA_CHECK(std::abs(gacha::benchmarks::schwefel(std::array{420.968746, 420.968746})) < 1e-4);
    const auto z1_ref = gacha::benchmarks::zdt1_reference_front(50);
    const auto z3_ref = gacha::benchmarks::zdt3_reference_front(200);
    GACHA_CHECK(z1_ref.size() == 50 && !z3_ref.empty());

    // Multi-objective metrics (exact 2D HV, 3D MC HV, GD, IGD, IGD+, Spacing, Spread)
    const std::vector<gacha::pareto::CostVector> square_front{{1.0, 3.0}, {2.0, 2.0}, {3.0, 1.0}};
    const std::vector<double> ref2d{4.0, 4.0};
    GACHA_CHECK(std::abs(gacha::metrics::hypervolume_2d(square_front, ref2d) - 6.0) < 1e-12);
    GACHA_CHECK(std::abs(gacha::metrics::gd(square_front, square_front)) < 1e-12);
    GACHA_CHECK(std::abs(gacha::metrics::igd(square_front, square_front)) < 1e-12);
    GACHA_CHECK(std::abs(gacha::metrics::igd_plus(square_front, square_front)) < 1e-12);
    GACHA_CHECK(std::abs(gacha::metrics::spacing(square_front)) < 1e-12);
    GACHA_CHECK(std::abs(gacha::metrics::spread(square_front, square_front)) < 1e-12);

    const std::vector<gacha::pareto::CostVector> front3d{{1.0, 1.0, 1.0}};
    const double hv3d = gacha::metrics::hypervolume(front3d, std::array{2.0, 2.0, 2.0}, 10000, 7);
    GACHA_CHECK(std::abs(hv3d - 1.0) < 1e-9);

    // Single-objective metrics
    std::vector<gacha::OptimizationResult<std::vector<int>, double>> mock_runs(3);
    mock_runs[0].best_score = 1.0;
    mock_runs[0].eval_count = 100;
    mock_runs[1].best_score = 3.0;
    mock_runs[1].eval_count = 200;
    mock_runs[2].best_score = 2.0;
    mock_runs[2].eval_count = 150;
    const auto stats = gacha::metrics::summarize_runs(mock_runs, 2.0);
    GACHA_CHECK(stats.runs == 3 && stats.best == 1.0 && stats.worst == 3.0);
    GACHA_CHECK(std::abs(stats.median - 2.0) < 1e-12);
    GACHA_CHECK(std::abs(stats.success_rate - (2.0 / 3.0)) < 1e-12);
    GACHA_CHECK(std::abs(stats.ert - 225.0) < 1e-12);
    GACHA_CHECK(std::abs(gacha::metrics::area_over_convergence(std::array{4.0, 2.0, 0.0}) - 2.0) < 1e-12);
    GACHA_CHECK(std::abs(gacha::metrics::area_over_convergence_nfe(
                             std::array{4.0, 2.0}, std::array<std::size_t, 2>{50, 100}, 100) -
                         3.0) < 1e-12);

    // Deb's FeasibilityComparator & ConstrainedScore
    const gacha::ConstrainedScore<double> feas_good{5.0, 0.0};
    const gacha::ConstrainedScore<double> feas_bad{10.0, 0.0};
    const gacha::ConstrainedScore<double> infeas_near{1.0, 0.2};
    const gacha::ConstrainedScore<double> infeas_far{0.0, 2.0};
    const gacha::FeasibilityComparator<> fcmp{};
    GACHA_CHECK(fcmp(feas_good, feas_bad));
    GACHA_CHECK(fcmp(feas_bad, infeas_near));
    GACHA_CHECK(fcmp(infeas_near, infeas_far));
    GACHA_CHECK(gacha::total_violation(std::array{-1.0, 0.5}, std::array{1.0}, 0.25) > 1.2);

    // ParallelBatchEvaluator
    auto par_eval = gacha::make_parallel_evaluator(
        [](const std::vector<double> &v) { return gacha::benchmarks::sphere(v); }, 2);
    const std::vector<std::vector<double>> pts_batch{{1.0, 2.0}, {3.0, 4.0}};
    const auto batch_scores = par_eval(std::span<const std::vector<double>>(pts_batch));
    GACHA_CHECK(batch_scores.size() == 2 && batch_scores[0] == 5.0 && batch_scores[1] == 25.0);
}

void test_svg_rendering() {
    auto contains = [](const std::string &hay, const std::string &needle) {
        return hay.find(needle) != std::string::npos;
    };

    const std::string conv = gacha::svg::render_convergence(
        {{"A&B<1>", {10.0, 2.0, 0.5, 0.0}, ""}, {"C", {8.0, 3.0, 1.0, 0.2}, ""}},
        {640, 360, "Convergence", "Epoch", "Loss", true});
    GACHA_CHECK(contains(conv, "<svg ") && contains(conv, "</svg>"));
    GACHA_CHECK(contains(conv, "A&amp;B&lt;1&gt;"));

    const std::string pf = gacha::svg::render_pareto_front(
        {{0.1, 0.9}, {0.5, 0.4}, {0.9, 0.1}}, {{0.0, 1.0}, {1.0, 0.0}});
    GACHA_CHECK(contains(pf, "<circle ") && contains(pf, "</svg>"));

    const std::vector<std::vector<bool>> passable = {{true, true}, {true, true}};
    const std::string grid = gacha::svg::render_grid_paths(
        2,
        2,
        passable,
        {0, 0},
        {1, 1},
        {{0, 1}},
        {{"opt", {{0, 0}, {0, 1}, {1, 1}}, ""}});
    GACHA_CHECK(contains(grid, "<polyline ") && contains(grid, "</svg>"));

    const std::string tsp = gacha::svg::render_tsp_tour(
        {{0.0, 0.0}, {10.0, 0.0}, {10.0, 10.0}, {0.0, 10.0}}, {0, 1, 2, 3});
    GACHA_CHECK(contains(tsp, "<polygon ") && contains(tsp, "</svg>"));

    const std::string ball =
        gacha::svg::render_enclosing_ball({{-1.0, 0.0}, {1.0, 0.0}}, {0.0, 0.0}, 1.0);
    GACHA_CHECK(contains(ball, "<circle ") && contains(ball, "</svg>"));

    const gacha::svg::SvgXYPanel xy_panel{
        "Quality", "N", "Score", {{"PSO", {{5.0, 10.0}, {10.0, 20.0}}, "", true}}, false, true};
    const std::string xy = gacha::svg::render_xy_chart(xy_panel);
    const std::string dual = gacha::svg::render_dual_xy_chart(xy_panel, xy_panel, "Dual");
    GACHA_CHECK(contains(xy, "<polyline ") && contains(dual, "Dual") && contains(dual, "</svg>"));

    GACHA_EXPECT_INVALID((void)gacha::svg::render_convergence({}));
    GACHA_EXPECT_INVALID((void)gacha::svg::render_pareto_front({}));
    GACHA_EXPECT_INVALID((void)gacha::svg::render_enclosing_ball({{0.0, 0.0}}, {0.0, 0.0}, -1.0));
    GACHA_EXPECT_INVALID((void)gacha::svg::render_xy_chart({"Empty", "X", "Y", {}, false, true}));
}

} // namespace

int main() {
    test_dsu();
    test_graph_generators();
    test_bounds_benchmarks_and_pareto();
    test_svg_rendering();
    std::cout << "test_utilities passed!\n";
    return 0;
}
