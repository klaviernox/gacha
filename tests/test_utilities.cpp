#include "gacha/algorithms/evolutionary/cmaes.hpp"
#include "gacha/algorithms/swarm/pso.hpp"
#include "gacha/benchmarks/functions.hpp"
#include "gacha/benchmarks/graph_generator.hpp"
#include "gacha/core/batch_eval.hpp"
#include "gacha/core/bounds.hpp"
#include "gacha/core/constraints.hpp"
#include "gacha/core/pareto.hpp"
#include "gacha/encoding/discrete.hpp"
#include "gacha/metrics/experiment.hpp"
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
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    GACHA_CHECK(!gacha::pareto::strictly_dominates(std::array{qnan, 0.0}, std::array{1.0, 1.0}));
    GACHA_CHECK(!gacha::pareto::strictly_dominates(std::array{0.0, 0.0}, std::array{qnan, 1.0}));
    GACHA_CHECK(std::isinf(gacha::total_violation(std::array{qnan})));
    GACHA_CHECK(std::isinf(gacha::total_violation({}, std::array{qnan})));
    {
        std::vector<double> nan_p{qnan, 0.5};
        std::vector<double> nan_v{2.0, 1.0};
        gacha::apply_bounds(nan_p, gacha::ContinuousBounds::clamp(-1.0, 3.0), &nan_v);
        GACHA_CHECK(std::isfinite(nan_p[0]) && nan_p[0] >= -1.0 && nan_p[0] <= 3.0 &&
                    nan_v[0] == 0.0);
        nan_p[0] = qnan;
        nan_v[0] = -3.0;
        gacha::apply_bounds(nan_p, gacha::ContinuousBounds::reflect(-1.0, 3.0), &nan_v);
        GACHA_CHECK(std::isfinite(nan_p[0]) && nan_p[0] >= -1.0 && nan_p[0] <= 3.0 &&
                    nan_v[0] == 0.0);
    }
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
    const std::vector<gacha::pareto::CostVector> messy_front{
        {3.0, 1.0}, {2.5, 2.5}, {1.0, 3.0}, {2.0, 2.0}, {2.0, 2.0}, {3.5, 3.5}, {5.0, 0.5}};
    GACHA_CHECK(std::abs(gacha::metrics::hypervolume_2d(messy_front, ref2d) - 6.0) < 1e-12);
    GACHA_CHECK(std::abs(gacha::metrics::gd(square_front, square_front)) < 1e-12);
    GACHA_CHECK(std::abs(gacha::metrics::igd(square_front, square_front)) < 1e-12);
    GACHA_CHECK(std::abs(gacha::metrics::igd_plus(square_front, square_front)) < 1e-12);
    GACHA_CHECK(std::abs(gacha::metrics::spacing(square_front)) < 1e-12);
    GACHA_CHECK(std::abs(gacha::metrics::spread(square_front, square_front)) < 1e-12);

    const std::vector<gacha::pareto::CostVector> front3d{{1.0, 1.0, 1.0}};
    const double hv3d = gacha::metrics::hypervolume(front3d, std::array{2.0, 2.0, 2.0}, 10000, 7);
    GACHA_CHECK(std::abs(hv3d - 1.0) < 1e-9);
    GACHA_EXPECT_INVALID(
        (void)gacha::metrics::hypervolume(front3d, std::array{2.0, 2.0, 2.0}, 0, 7));

    // GD must be RMS: sqrt(sum(d^2) / N), not sqrt(sum(d^2)) / N
    const std::vector<gacha::pareto::CostVector> shifted_front{
        {1.0, 1.0}, {1.0, 1.0}, {1.0, 1.0}, {1.0, 1.0}};
    const std::vector<gacha::pareto::CostVector> origin_ref{{0.0, 1.0}};
    GACHA_CHECK(std::abs(gacha::metrics::gd(shifted_front, origin_ref) - 1.0) < 1e-12);

    // Spread only supports 2D fronts
    const std::vector<gacha::pareto::CostVector> f3d_pair{{1.0, 2.0, 3.0}, {3.0, 2.0, 1.0}};
    GACHA_EXPECT_INVALID((void)gacha::metrics::spread(f3d_pair, f3d_pair));

    // Mann-Whitney U outcome must follow U-statistic direction even with tied medians + outlier
    const std::vector<double> mwu_a{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0};
    const std::vector<double> mwu_b{0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    const auto mwu_res = gacha::metrics::mann_whitney_u(mwu_a, mwu_b, 0.1, false);
    GACHA_CHECK(mwu_res.outcome >= 0);
    const std::vector<double> mwu_a2{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0};
    const std::vector<double> mwu_b2{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    const auto mwu_res2 = gacha::metrics::mann_whitney_u(mwu_a2, mwu_b2, 0.05, false);
    GACHA_CHECK(mwu_res2.outcome == 1);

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
                         4.0) < 1e-12);
    GACHA_CHECK(std::abs(gacha::metrics::area_over_convergence_nfe(
                             std::array{4.0, 2.0, 0.0}, std::array<std::size_t, 3>{0, 50, 100}, 100) -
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

    // ParallelBatchEvaluator (reused pool across multiple batches & varying sizes)
    auto par_eval = gacha::make_parallel_evaluator(
        [](const std::vector<double> &v) { return gacha::benchmarks::sphere(v); }, 4);
    const std::vector<std::vector<double>> pts_batch{{1.0, 2.0}, {3.0, 4.0}};
    const auto batch_scores = par_eval(std::span<const std::vector<double>>(pts_batch));
    GACHA_CHECK(batch_scores.size() == 2 && batch_scores[0] == 5.0 && batch_scores[1] == 25.0);
    const std::vector<std::vector<double>> big_batch{
        {1.0, 0.0}, {2.0, 0.0}, {3.0, 0.0}, {4.0, 0.0}, {5.0, 0.0}, {6.0, 0.0}};
    const auto big_scores = par_eval(std::span<const std::vector<double>>(big_batch));
    GACHA_CHECK(big_scores.size() == 6 && big_scores[5] == 36.0);

    // ParallelBatchEvaluator must propagate worker exceptions instead of terminating
    auto throwing_eval = gacha::make_parallel_evaluator(
        [](const std::vector<double> &v) -> double {
            if (v[0] > 2.0) {
                throw std::runtime_error("worker eval failure");
            }
            return gacha::benchmarks::sphere(v);
        },
        4);
    const std::vector<std::vector<double>> err_batch{{1.0, 0.0}, {2.0, 0.0}, {3.0, 0.0}, {4.0, 0.0}};
    bool caught_worker_exception = false;
    try {
        (void)throwing_eval(std::span<const std::vector<double>>(err_batch));
    } catch (const std::runtime_error &ex) {
        caught_worker_exception = (std::string(ex.what()) == "worker eval failure");
    }
    GACHA_CHECK(caught_worker_exception);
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

    const std::string bands = gacha::svg::render_convergence_bands(
        {
            gacha::svg::SvgBandSeries{
                "CMA-ES",
                {100.0, 400.0, 800.0},
                {10.0, 2.0, 0.5},
                {5.0, 1.0, 0.2},
                {20.0, 4.0, 1.0},
                "",
            },
            gacha::svg::SvgBandSeries{
                "PSO",
                {100.0, 400.0, 800.0},
                {12.0, 6.0, 3.0},
                {8.0, 4.0, 1.5},
                {18.0, 9.0, 5.0},
                "",
            },
        },
        {720, 400, "NFE Convergence Bands", "Evaluations (NFE)", "Best f(x)", true});
    GACHA_CHECK(contains(bands, "<polygon ") && contains(bands, "<polyline ") &&
                contains(bands, "CMA-ES") && contains(bands, "</svg>"));

    const std::string box = gacha::svg::render_boxplot(
        {
            {"CMA-ES", {0.01, 0.02, 0.03, 0.05, 0.08}, ""},
            {"PSO", {1.2, 2.4, 3.1, 4.5, 6.0}, ""},
        },
        {640, 380, "Final Distribution", "Solver", "Best f(x)", true});
    GACHA_CHECK(contains(box, "<rect ") && contains(box, "CMA-ES") && contains(box, "</svg>"));

    GACHA_EXPECT_INVALID((void)gacha::svg::render_convergence_bands({}));
    GACHA_EXPECT_INVALID((void)gacha::svg::render_boxplot({}));

    // SVG color attribute XML escaping (prevent attribute breakout / XSS)
    const std::string xss_color = R"("/><script>alert(1)</script><g a=")";
    const std::string conv_xss = gacha::svg::render_convergence(
        {{"S", {2.0, 1.0}, xss_color}}, {480, 300, "T", "X", "Y", false});
    GACHA_CHECK(!contains(conv_xss, "<script>") && contains(conv_xss, "&lt;script&gt;"));

    const std::string grid_xss = gacha::svg::render_grid_paths(
        2, 2, passable, {0, 0}, {1, 1}, {}, {{"p", {{0, 0}, {1, 1}}, xss_color}});
    GACHA_CHECK(!contains(grid_xss, "<script>") && contains(grid_xss, "&lt;script&gt;"));

    const gacha::svg::SvgXYPanel xy_xss_panel{
        "Q", "N", "S", {{"P", {{1.0, 2.0}, {2.0, 3.0}}, xss_color, true}}, false, true};
    const std::string xy_xss = gacha::svg::render_xy_chart(xy_xss_panel);
    GACHA_CHECK(!contains(xy_xss, "<script>") && contains(xy_xss, "&lt;script&gt;"));

    // SVG grid & TSP bounds validation
    const std::vector<std::vector<bool>> ragged_passable = {{true, true}, {true}};
    GACHA_EXPECT_INVALID(
        (void)gacha::svg::render_grid_paths(2, 2, ragged_passable, {0, 0}, {1, 1}, {}, {}));
    const std::vector<std::vector<bool>> bad_hazards_rows = {{false, false}};
    GACHA_EXPECT_INVALID((void)gacha::svg::render_grid_paths(
        2, 2, passable, {0, 0}, {1, 1}, {}, {}, bad_hazards_rows));
    const std::vector<std::vector<bool>> bad_hazards_cols = {{false, false}, {false}};
    GACHA_EXPECT_INVALID((void)gacha::svg::render_grid_paths(
        2, 2, passable, {0, 0}, {1, 1}, {}, {}, bad_hazards_cols));

    GACHA_EXPECT_INVALID((void)gacha::svg::render_tsp_tour({{0.0, 0.0}, {1.0, 1.0}}, {0, 2}));
    GACHA_EXPECT_INVALID((void)gacha::svg::render_tsp_tour({{0.0, 0.0}, {1.0, 1.0}}, {-1, 0}));
}

void test_experiment_harness() {
    // NFE resampling (stepwise ZOH over eval budget)
    const std::vector<double> hist{10.0, 5.0, 1.0};
    const std::vector<std::size_t> evals{10, 30, 50};
    const auto curve = gacha::metrics::resample_history_nfe(
        hist, evals, std::array<double, 4>{10.0, 20.0, 40.0, 50.0});
    GACHA_CHECK(curve.size() == 4);
    GACHA_CHECK(std::abs(curve[0] - 10.0) < 1e-12);
    GACHA_CHECK(std::abs(curve[1] - 10.0) < 1e-12);
    GACHA_CHECK(std::abs(curve[2] - 5.0) < 1e-12);
    GACHA_CHECK(std::abs(curve[3] - 1.0) < 1e-12);

    // Mann-Whitney U significance: clearly separated vs identical samples
    const std::vector<double> better{0.01, 0.02, 0.03, 0.04, 0.05};
    const std::vector<double> worse{1.1, 1.2, 1.3, 1.4, 1.5};
    const auto mw_diff = gacha::metrics::mann_whitney_u(better, worse, 0.05, false);
    GACHA_CHECK(mw_diff.outcome == 1);
    GACHA_CHECK(mw_diff.p_value < 0.05);

    const auto mw_same = gacha::metrics::mann_whitney_u(better, better, 0.05, false);
    GACHA_CHECK(mw_same.outcome == 0);

    // Full solver benchmark runner + baseline comparison + Markdown/CSV export
    std::vector<gacha::metrics::SolverBenchmarkRecord<std::vector<double>, double>> recs;
    recs.push_back(gacha::metrics::run_solver_benchmark(
        "CMA-ES", "sphere", 5, 42,
        [](std::uint32_t s) {
            gacha::CMAESConfig cfg;
            cfg.max_epochs = 0;
            cfg.max_evals = 600;
            cfg.patience = 0;
            cfg.record_history = true;
            cfg.seed = s;
            return gacha::CMAES::solve_continuous(
                3, gacha::ContinuousBounds::clamp(-5.0, 5.0), gacha::benchmarks::sphere, cfg);
        },
        1e-2, false, 15, 600));
    recs.push_back(gacha::metrics::run_solver_benchmark(
        "PSO", "sphere", 5, 142,
        [](std::uint32_t s) {
            gacha::PSOConfig cfg;
            cfg.population_size = 20;
            cfg.max_epochs = 0;
            cfg.max_evals = 600;
            cfg.patience = 0;
            cfg.record_history = true;
            cfg.seed = s;
            return gacha::ParticleSwarm::solve_continuous(
                3, gacha::ContinuousBounds::clamp(-5.0, 5.0), gacha::benchmarks::sphere, cfg);
        },
        1e-2, false, 15, 600));

    GACHA_CHECK(recs[0].runs.size() == 5);
    GACHA_CHECK(recs[0].nfe_curve.eval_grid.size() == 15);
    gacha::metrics::compare_against_baseline<std::vector<double>, double>(recs, 0, 0.05, false);
    GACHA_CHECK(recs[0].vs_baseline.has_value() && recs[0].vs_baseline->outcome == 0);
    GACHA_CHECK(recs[1].vs_baseline.has_value());

    const std::string md =
        gacha::metrics::format_markdown_table<std::vector<double>, double>(recs);
    const std::string csv = gacha::metrics::format_csv_table<std::vector<double>, double>(recs);
    GACHA_CHECK(md.find("| Problem |") != std::string::npos &&
                md.find("CMA-ES") != std::string::npos);
    GACHA_CHECK(csv.find("problem,solver,runs") != std::string::npos &&
                csv.find("sphere,CMA-ES,5") != std::string::npos);
}

} // namespace

int main() {
    test_dsu();
    test_graph_generators();
    test_bounds_benchmarks_and_pareto();
    test_svg_rendering();
    test_experiment_harness();
    std::cout << "test_utilities passed!\n";
    return 0;
}
