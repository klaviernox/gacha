#include "gacha/gacha.hpp"
#include "test_common.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <version>

#if defined(_MSC_VER)
static_assert(_MSVC_LANG > 202002L, "gacha requires C++23 mode");
#else
static_assert(__cplusplus >= 202302L, "gacha requires C++23 mode");
#endif
static_assert(__cpp_lib_expected >= 202202L, "gacha requires std::expected");
static_assert(__cpp_lib_ranges_zip >= 202110L, "gacha requires std::views::zip");

// Concept checks for generic and convenience solver contracts
static_assert(gacha::concepts::ContinuousObjective<decltype(gacha::benchmarks::sphere)>);
static_assert(gacha::concepts::MultiObjectiveObjective<decltype(gacha::benchmarks::zdt1)>);
static_assert(!gacha::concepts::ScoreComparator<gacha::GAConfig, decltype([](const std::vector<int> &) { return 0.0; }), std::vector<int>>);
static_assert(gacha::concepts::ScoreComparator<gacha::concepts::LessComparator,
                                                   decltype([](const std::vector<int> &) { return 0; }),
                                                   std::vector<int>>);

int main() {
    // Verify umbrella header exposes all utilities, metaheuristics, search, and Release validation.
    GACHA_EXPECT_INVALID(gacha::DisjointSetUnion dsu(0));
    GACHA_EXPECT_INVALID([&]() {
        std::vector<double> x{0.0};
        gacha::apply_bounds(x, gacha::ContinuousBounds::clamp(5.0, -5.0));
    }());
    GACHA_EXPECT_INVALID((void)gacha::benchmarks::rosenbrock(std::array<double, 1>{1.0}));
    GACHA_EXPECT_INVALID((void)gacha::benchmarks::ackley(std::span<const double>{}));

    // C++20/23 std::span support for benchmarks and apply_bounds with fixed std::array
    std::array<double, 3> pt{1.0, 1.0, 1.0};
    GACHA_CHECK(std::abs(gacha::benchmarks::sphere(pt) - 3.0) < 1e-12);
    GACHA_CHECK(std::abs(gacha::benchmarks::rosenbrock(pt)) < 1e-12);
    std::array<double, 2> clamped{10.0, -10.0};
    gacha::apply_bounds(clamped, gacha::ContinuousBounds::clamp(-2.0, 3.0));
    GACHA_CHECK(std::abs(clamped[0] - 3.0) < 1e-12);
    GACHA_CHECK(std::abs(clamped[1] - (-2.0)) < 1e-12);

    // Stateless concept-constrained comparators (LessComparator / GreaterComparator / LexCostLess)
    GACHA_CHECK(gacha::concepts::LessComparator{}(1, 2));
    GACHA_CHECK(gacha::concepts::GreaterComparator{}(5, 2));
    GACHA_CHECK(gacha::pareto::LexCostLess{}(
        std::array<double, 2>{1.0, 2.0}, std::array<double, 2>{1.0, 3.0}));

    // C++20/23 defaulted <=> on GridCoord
    GACHA_CHECK((gacha::GridCoord{1, 2} < gacha::GridCoord{1, 3}));
    GACHA_CHECK((gacha::GridCoord{2, 0} > gacha::GridCoord{1, 9}));

    // C++23 std::expected non-throwing solver wrapper
    const auto bad_run = gacha::try_solve([&]() {
        return gacha::DifferentialEvolution::solve_continuous(
            0, gacha::ContinuousBounds::clamp(-5.0, 5.0), gacha::benchmarks::sphere);
    });
    GACHA_CHECK(!bad_run.has_value());
    GACHA_CHECK(!bad_run.error().empty());

    const auto ok_run = gacha::try_solve([&]() {
        return gacha::DifferentialEvolution::solve_continuous(
            3, gacha::ContinuousBounds::clamp(-5.0, 5.0), gacha::benchmarks::sphere);
    });
    GACHA_CHECK(ok_run.has_value());
    GACHA_CHECK(ok_run->best_score < 1e-6);

    // Multi-objective metrics & benchmarks sanity
    const auto z1 = gacha::benchmarks::zdt1_reference_front(20);
    GACHA_CHECK(gacha::metrics::igd_plus(z1, z1) < 1e-12);

    // GridMOAStar: short cell_costs row at start.row must throw instead of OOB
    {
        gacha::GridMOAProblem prob;
        prob.rows = 2;
        prob.cols = 3;
        prob.start = {0, 2};
        prob.goal = {1, 2};
        prob.passable = {{true, true, true}, {true, true, true}};
        prob.cell_costs = {{{1.0}}, {{1.0}, {1.0}, {1.0}}};
        GACHA_EXPECT_INVALID((void)gacha::GridMOAStar::solve(prob));
    }

    // NSGA-II / NSGA-III / MOEA/D: inconsistent objective vector dimension must throw
    auto make_inconsistent_mo_eval = [](int flip_after) {
        int calls = 0;
        return [calls, flip_after](const std::vector<double> &x) mutable -> std::vector<double> {
            ++calls;
            if (calls > flip_after) {
                return {x[0]};
            }
            return {x[0], 1.0 - x[0]};
        };
    };
    const auto unit_bounds = gacha::ContinuousBounds::clamp(0.0, 1.0);
    {
        gacha::NSGA2Config cfg;
        cfg.population_size = 4;
        cfg.max_epochs = 2;
        GACHA_EXPECT_INVALID((void)gacha::NSGA2::solve_continuous(
            2, unit_bounds, make_inconsistent_mo_eval(2), cfg));
        GACHA_EXPECT_INVALID((void)gacha::NSGA2::solve_continuous(
            2, unit_bounds, make_inconsistent_mo_eval(5), cfg));
    }
    {
        gacha::NSGA3Config cfg;
        cfg.population_size = 4;
        cfg.max_epochs = 2;
        GACHA_EXPECT_INVALID((void)gacha::NSGA3::solve_continuous(
            2, unit_bounds, make_inconsistent_mo_eval(5), cfg));
    }
    {
        gacha::MOEADConfig cfg;
        cfg.population_size = 4;
        cfg.neighbor_size = 2;
        cfg.max_epochs = 2;
        GACHA_EXPECT_INVALID((void)gacha::MOEAD::solve_continuous(
            2, unit_bounds, make_inconsistent_mo_eval(5), cfg));
    }

    // High-dimensional simplex weights must not overflow signed integers
    const auto many_obj_weights = gacha::detail::mo::generate_simplex_weights(20, 100);
    GACHA_CHECK(!many_obj_weights.empty() && many_obj_weights[0].size() == 20);

    // SA continuous with fixed per-dimension bound (span == 0) must not trigger normal_distribution UB
    {
        gacha::SAConfig sa_cfg;
        sa_cfg.bounds = gacha::ContinuousBounds::clamp({2.0, -5.0}, {2.0, 5.0});
        sa_cfg.max_epochs = 20;
        const auto sa_res = gacha::SimulatedAnnealing::solve_continuous(
            2, -5.0, 5.0, gacha::benchmarks::sphere, sa_cfg);
        GACHA_CHECK(std::abs(sa_res.best_solution[0] - 2.0) < 1e-12);

        sa_cfg.step_scale = 0.0;
        GACHA_EXPECT_INVALID((void)gacha::SimulatedAnnealing::solve_continuous(
            2, -5.0, 5.0, gacha::benchmarks::sphere, sa_cfg));
    }

    std::cout << "test_umbrella_and_validation passed!\n";
    return 0;
}
