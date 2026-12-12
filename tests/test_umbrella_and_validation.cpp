#include "gene_gym/gene_gym.hpp"
#include "test_common.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <version>

#if defined(_MSC_VER)
static_assert(_MSVC_LANG > 202002L, "gene_gym requires C++23 mode");
#else
static_assert(__cplusplus >= 202302L, "gene_gym requires C++23 mode");
#endif
static_assert(__cpp_lib_expected >= 202202L, "gene_gym requires std::expected");
static_assert(__cpp_lib_ranges_zip >= 202110L, "gene_gym requires std::views::zip");

// Concept checks for generic and convenience solver contracts
static_assert(gene_gym::concepts::ContinuousObjective<decltype(gene_gym::benchmarks::sphere)>);
static_assert(gene_gym::concepts::MultiObjectiveObjective<decltype(gene_gym::benchmarks::zdt1)>);
static_assert(!gene_gym::concepts::ScoreComparator<gene_gym::GAConfig, decltype([](const std::vector<int> &) { return 0.0; }), std::vector<int>>);
static_assert(gene_gym::concepts::ScoreComparator<gene_gym::concepts::LessComparator,
                                                   decltype([](const std::vector<int> &) { return 0; }),
                                                   std::vector<int>>);

int main() {
    // Verify umbrella header exposes all utilities, metaheuristics, search, and Release validation.
    GGYM_EXPECT_INVALID(gene_gym::DisjointSetUnion dsu(0));
    GGYM_EXPECT_INVALID([&]() {
        std::vector<double> x{0.0};
        gene_gym::apply_bounds(x, gene_gym::ContinuousBounds::clamp(5.0, -5.0));
    }());
    GGYM_EXPECT_INVALID((void)gene_gym::benchmarks::rosenbrock(std::array<double, 1>{1.0}));
    GGYM_EXPECT_INVALID((void)gene_gym::benchmarks::ackley(std::span<const double>{}));

    // C++20/23 std::span support for benchmarks and apply_bounds with fixed std::array
    std::array<double, 3> pt{1.0, 1.0, 1.0};
    GGYM_CHECK(std::abs(gene_gym::benchmarks::sphere(pt) - 3.0) < 1e-12);
    GGYM_CHECK(std::abs(gene_gym::benchmarks::rosenbrock(pt)) < 1e-12);
    std::array<double, 2> clamped{10.0, -10.0};
    gene_gym::apply_bounds(clamped, gene_gym::ContinuousBounds::clamp(-2.0, 3.0));
    GGYM_CHECK(std::abs(clamped[0] - 3.0) < 1e-12);
    GGYM_CHECK(std::abs(clamped[1] - (-2.0)) < 1e-12);

    // Stateless concept-constrained comparators (LessComparator / GreaterComparator / LexCostLess)
    GGYM_CHECK(gene_gym::concepts::LessComparator{}(1, 2));
    GGYM_CHECK(gene_gym::concepts::GreaterComparator{}(5, 2));
    GGYM_CHECK(gene_gym::pareto::LexCostLess{}(
        std::array<double, 2>{1.0, 2.0}, std::array<double, 2>{1.0, 3.0}));

    // C++20/23 defaulted <=> on GridCoord
    GGYM_CHECK((gene_gym::GridCoord{1, 2} < gene_gym::GridCoord{1, 3}));
    GGYM_CHECK((gene_gym::GridCoord{2, 0} > gene_gym::GridCoord{1, 9}));

    // C++23 std::expected non-throwing solver wrapper
    const auto bad_run = gene_gym::try_solve([&]() {
        return gene_gym::DifferentialEvolution::solve_continuous(
            0, gene_gym::ContinuousBounds::clamp(-5.0, 5.0), gene_gym::benchmarks::sphere);
    });
    GGYM_CHECK(!bad_run.has_value());
    GGYM_CHECK(!bad_run.error().empty());

    const auto ok_run = gene_gym::try_solve([&]() {
        return gene_gym::DifferentialEvolution::solve_continuous(
            3, gene_gym::ContinuousBounds::clamp(-5.0, 5.0), gene_gym::benchmarks::sphere);
    });
    GGYM_CHECK(ok_run.has_value());
    GGYM_CHECK(ok_run->best_score < 1e-6);

    std::cout << "test_umbrella_and_validation passed!\n";
    return 0;
}
