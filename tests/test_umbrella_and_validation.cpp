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

    std::cout << "test_umbrella_and_validation passed!\n";
    return 0;
}
