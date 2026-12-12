#include "gene_gym/gene_gym.hpp"
#include "test_common.hpp"

#include <iostream>
#include <vector>

int main() {
    // Verify umbrella header exposes all utilities, metaheuristics, search, and Release validation.
    GGYM_EXPECT_INVALID(gene_gym::DisjointSetUnion dsu(0));
    GGYM_EXPECT_INVALID([&]() {
        std::vector<double> x{0.0};
        gene_gym::apply_bounds(x, gene_gym::ContinuousBounds::clamp(5.0, -5.0));
    }());
    GGYM_EXPECT_INVALID((void)gene_gym::benchmarks::rosenbrock({1.0}));
    GGYM_EXPECT_INVALID((void)gene_gym::benchmarks::ackley({}));

    const auto res = gene_gym::DifferentialEvolution::solve_continuous(
        3, gene_gym::ContinuousBounds::clamp(-5.0, 5.0), gene_gym::benchmarks::sphere);
    GGYM_CHECK(res.best_score < 1e-6);

    std::cout << "test_umbrella_and_validation passed!\n";
    return 0;
}
