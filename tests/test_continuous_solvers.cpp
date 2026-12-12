#include "gene_gym/metaheuristics/de.hpp"
#include "gene_gym/metaheuristics/ga.hpp"
#include "gene_gym/metaheuristics/pso.hpp"
#include "gene_gym/metaheuristics/sa.hpp"
#include "gene_gym/metaheuristics/woa.hpp"
#include "gene_gym/utilities/benchmarks.hpp"
#include "test_common.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <vector>

namespace {

void check_nonincreasing(const std::vector<double> &hist) {
    GGYM_CHECK(!hist.empty());
    for (std::size_t i = 1; i < hist.size(); ++i) {
        GGYM_CHECK(hist[i] <= hist[i - 1] + 1e-12);
    }
}

void test_continuous_solvers() {
    const auto clamp_bounds = gene_gym::ContinuousBounds::clamp(-5.12, 5.12);

    // 1. ParticleSwarm (unbounded + bounded + history + default seed reproducibility)
    gene_gym::PSOConfig pso_cfg;
    pso_cfg.num_particles = 50;
    pso_cfg.max_epochs = 250;
    pso_cfg.patience = 0;
    pso_cfg.record_history = true;
    auto pso_a = gene_gym::ParticleSwarm::solve_continuous(
        4, clamp_bounds, gene_gym::benchmarks::sphere, pso_cfg);
    auto pso_b = gene_gym::ParticleSwarm::solve_continuous(
        4, clamp_bounds, gene_gym::benchmarks::sphere, pso_cfg);
    GGYM_CHECK(pso_a.best_score < 1e-2);
    GGYM_CHECK(pso_a.best_score == pso_b.best_score);
    for (double x : pso_a.best_solution) {
        GGYM_CHECK(x >= -5.12 && x <= 5.12);
    }
    check_nonincreasing(pso_a.history);

    // 2. WhaleOptimization (reflect bounds + history)
    gene_gym::WOAConfig woa_cfg;
    woa_cfg.population_size = 40;
    woa_cfg.max_epochs = 250;
    woa_cfg.patience = 0;
    woa_cfg.record_history = true;
    auto woa_res = gene_gym::WhaleOptimization::solve_continuous(
        4, gene_gym::ContinuousBounds::reflect(-5.12, 5.12), gene_gym::benchmarks::sphere, woa_cfg);
    GGYM_CHECK(woa_res.best_score < 1e-2);
    for (double x : woa_res.best_solution) {
        GGYM_CHECK(x >= -5.12 && x <= 5.12);
    }
    check_nonincreasing(woa_res.history);

    // 3. DifferentialEvolution (Rand1Bin on Rastrigin, Best1Bin on Ackley)
    gene_gym::DEConfig de_cfg;
    de_cfg.population_size = 50;
    de_cfg.max_epochs = 400;
    de_cfg.patience = 0;
    de_cfg.crossover_rate = 0.3;
    de_cfg.record_history = true;
    auto de_res = gene_gym::DifferentialEvolution::solve_continuous(
        5, clamp_bounds, gene_gym::benchmarks::rastrigin, de_cfg);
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
    auto deb_res = gene_gym::DifferentialEvolution::solve_continuous(
        5, gene_gym::ContinuousBounds::clamp(-32.768, 32.768), gene_gym::benchmarks::ackley, deb_cfg);
    GGYM_CHECK(deb_res.best_score < 1e-6);

    // 4. SimulatedAnnealing (generic kernel + bounded solve_continuous)
    gene_gym::SAConfig sa_cfg;
    sa_cfg.initial_temp = 50.0;
    sa_cfg.min_temp = 1e-8;
    sa_cfg.max_iterations = 8000;
    auto sa_res = gene_gym::SimulatedAnnealing::solve_continuous(
        4, clamp_bounds, gene_gym::benchmarks::sphere, sa_cfg, gene_gym::cooling::exponential(0.998));
    GGYM_CHECK(sa_res.best_score < 1e-2);
    for (double x : sa_res.best_solution) {
        GGYM_CHECK(x >= -5.12 && x <= 5.12);
    }

    // 5. GeneticAlgorithm::solve_continuous (SBX + polynomial mutation)
    gene_gym::GAConfig ga_cfg;
    ga_cfg.population_size = 60;
    ga_cfg.max_epochs = 250;
    ga_cfg.patience = 0;
    auto ga_res = gene_gym::GeneticAlgorithm::solve_continuous(
        4, clamp_bounds, gene_gym::benchmarks::sphere, ga_cfg);
    GGYM_CHECK(ga_res.best_score < 1e-2);
    for (double x : ga_res.best_solution) {
        GGYM_CHECK(x >= -5.12 && x <= 5.12);
    }
}

void test_continuous_validation() {
    auto dummy = [](const std::vector<double> &) { return 0.0; };
    GGYM_EXPECT_INVALID(gene_gym::ParticleSwarm::solve_continuous(0, -1.0, 1.0, dummy));
    GGYM_EXPECT_INVALID(gene_gym::ParticleSwarm::solve_continuous(2, 5.0, 1.0, dummy));
    GGYM_EXPECT_INVALID(gene_gym::DifferentialEvolution::solve_continuous(0, -1.0, 1.0, dummy));
    gene_gym::DEConfig bad_de;
    bad_de.population_size = 3;
    GGYM_EXPECT_INVALID(gene_gym::DifferentialEvolution::solve_continuous(2, -1.0, 1.0, dummy, bad_de));
    GGYM_EXPECT_INVALID(gene_gym::WhaleOptimization::solve_continuous(0, -1.0, 1.0, dummy));
    GGYM_EXPECT_INVALID(gene_gym::SimulatedAnnealing::solve_continuous(2, 1.0, 1.0, dummy));
    GGYM_EXPECT_INVALID(gene_gym::GeneticAlgorithm::solve_continuous(0, -1.0, 1.0, dummy));
}

} // namespace

int main() {
    test_continuous_solvers();
    test_continuous_validation();
    std::cout << "test_continuous_solvers passed!\n";
    return 0;
}
