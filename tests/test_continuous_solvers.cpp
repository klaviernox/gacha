#include "gacha/algorithms/evolutionary/cmaes.hpp"
#include "gacha/algorithms/evolutionary/de.hpp"
#include "gacha/algorithms/evolutionary/ga.hpp"
#include "gacha/algorithms/evolutionary/lshade.hpp"
#include "gacha/algorithms/swarm/pso.hpp"
#include "gacha/algorithms/swarm/woa.hpp"
#include "gacha/algorithms/trajectory/sa.hpp"
#include "gacha/benchmarks/engineering.hpp"
#include "gacha/benchmarks/functions.hpp"
#include "gacha/core/batch_eval.hpp"
#include "gacha/core/constraints.hpp"
#include "gacha/metrics/single_objective.hpp"
#include "test_common.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <vector>

namespace {

void check_nonincreasing(const std::vector<double> &hist) {
    GACHA_CHECK(!hist.empty());
    for (std::size_t i = 1; i < hist.size(); ++i) {
        GACHA_CHECK(hist[i] <= hist[i - 1] + 1e-12);
    }
}

void test_continuous_solvers() {
    const auto clamp_bounds = gacha::ContinuousBounds::clamp(-5.12, 5.12);

    // 1. ParticleSwarm (unbounded + bounded + history + default seed reproducibility)
    gacha::PSOConfig pso_cfg;
    pso_cfg.population_size = 50;
    pso_cfg.max_epochs = 250;
    pso_cfg.patience = 0;
    pso_cfg.record_history = true;
    auto pso_a = gacha::ParticleSwarm::solve_continuous(
        4, clamp_bounds, gacha::benchmarks::sphere, pso_cfg);
    auto pso_b = gacha::ParticleSwarm::solve_continuous(
        4, clamp_bounds, gacha::benchmarks::sphere, pso_cfg);
    GACHA_CHECK(pso_a.best_score < 1e-2);
    GACHA_CHECK(pso_a.best_score == pso_b.best_score);
    for (double x : pso_a.best_solution) {
        GACHA_CHECK(x >= -5.12 && x <= 5.12);
    }
    check_nonincreasing(pso_a.history);

    // 2. WhaleOptimization (reflect bounds + history)
    gacha::WOAConfig woa_cfg;
    woa_cfg.population_size = 40;
    woa_cfg.max_epochs = 250;
    woa_cfg.patience = 0;
    woa_cfg.record_history = true;
    auto woa_res = gacha::WhaleOptimization::solve_continuous(
        4, gacha::ContinuousBounds::reflect(-5.12, 5.12), gacha::benchmarks::sphere, woa_cfg);
    GACHA_CHECK(woa_res.best_score < 1e-2);
    for (double x : woa_res.best_solution) {
        GACHA_CHECK(x >= -5.12 && x <= 5.12);
    }
    check_nonincreasing(woa_res.history);

    // 3. DifferentialEvolution (Rand1Bin on Rastrigin, Best1Bin on Ackley)
    gacha::DEConfig de_cfg;
    de_cfg.population_size = 50;
    de_cfg.max_epochs = 400;
    de_cfg.patience = 0;
    de_cfg.crossover_rate = 0.3;
    de_cfg.record_history = true;
    auto de_res = gacha::DifferentialEvolution::solve_continuous(
        5, clamp_bounds, gacha::benchmarks::rastrigin, de_cfg);
    GACHA_CHECK(de_res.best_score < 1e-2);
    for (double x : de_res.best_solution) {
        GACHA_CHECK(x >= -5.12 && x <= 5.12);
    }
    check_nonincreasing(de_res.history);

    gacha::DEConfig deb_cfg;
    deb_cfg.population_size = 50;
    deb_cfg.max_epochs = 400;
    deb_cfg.patience = 0;
    deb_cfg.strategy = gacha::DEStrategy::Best1Bin;
    auto deb_res = gacha::DifferentialEvolution::solve_continuous(
        5, gacha::ContinuousBounds::clamp(-32.768, 32.768), gacha::benchmarks::ackley, deb_cfg);
    GACHA_CHECK(deb_res.best_score < 1e-6);

    // 4. SimulatedAnnealing (generic kernel + bounded solve_continuous)
    gacha::SAConfig sa_cfg;
    sa_cfg.initial_temp = 50.0;
    sa_cfg.min_temp = 1e-8;
    sa_cfg.max_epochs = 8000;
    auto sa_res = gacha::SimulatedAnnealing::solve_continuous(
        4, clamp_bounds, gacha::benchmarks::sphere, sa_cfg, gacha::cooling::exponential(0.998));
    GACHA_CHECK(sa_res.best_score < 1e-2);
    for (double x : sa_res.best_solution) {
        GACHA_CHECK(x >= -5.12 && x <= 5.12);
    }

    // 5. GeneticAlgorithm::solve_continuous (SBX + polynomial mutation)
    gacha::GAConfig ga_cfg;
    ga_cfg.population_size = 60;
    ga_cfg.max_epochs = 250;
    ga_cfg.patience = 0;
    auto ga_res = gacha::GeneticAlgorithm::solve_continuous(
        4, clamp_bounds, gacha::benchmarks::sphere, ga_cfg);
    GACHA_CHECK(ga_res.best_score < 1e-2);
    for (double x : ga_res.best_solution) {
        GACHA_CHECK(x >= -5.12 && x <= 5.12);
    }

    // 6. NFE budget, target_score early stop, Observer, and per-dimension ContinuousBounds
    gacha::DEConfig budget_cfg;
    budget_cfg.population_size = 20;
    budget_cfg.max_epochs = 0;
    budget_cfg.max_evals = 250;
    budget_cfg.patience = 0;
    int observer_calls = 0;
    auto budget_res = gacha::DifferentialEvolution::solve_continuous(
        3,
        gacha::ContinuousBounds::clamp({-2.0, -5.0, 1.0}, {2.0, 5.0, 3.0}),
        gacha::benchmarks::sphere,
        budget_cfg,
        [&](const gacha::EpochSnapshot<std::vector<double>, double> &snap) {
            ++observer_calls;
            GACHA_CHECK(snap.population.size() == 20);
        });
    GACHA_CHECK(budget_res.eval_count <= 250);
    GACHA_CHECK(budget_res.stop_reason == gacha::StopReason::MaxEvals);
    GACHA_CHECK(observer_calls > 0);
    GACHA_CHECK(budget_res.best_solution[2] >= 1.0 && budget_res.best_solution[2] <= 3.0);

    gacha::DEConfig target_cfg;
    target_cfg.population_size = 30;
    target_cfg.max_epochs = 300;
    target_cfg.target_score = 1e-3;
    auto target_res = gacha::DifferentialEvolution::solve_continuous(
        3, clamp_bounds, gacha::benchmarks::sphere, target_cfg);
    GACHA_CHECK(target_res.best_score <= 1e-3);
    GACHA_CHECK(target_res.stop_reason == gacha::StopReason::TargetReached);

    // Multi-seed helper
    auto runs = gacha::metrics::run_multi_seed(4, 100, [&](std::uint32_t s) {
        gacha::DEConfig c;
        c.population_size = 25;
        c.max_epochs = 80;
        c.seed = s;
        return gacha::DifferentialEvolution::solve_continuous(3, clamp_bounds, gacha::benchmarks::sphere, c);
    });
    const auto stats = gacha::metrics::summarize_runs(runs, 1e-2);
    GACHA_CHECK(stats.runs == 4 && stats.success_rate == 1.0);

    // 7. CMA-ES on Sphere & coupled Rosenbrock (plus ParallelBatchEvaluator)
    gacha::CMAESConfig cma_cfg;
    cma_cfg.max_epochs = 250;
    cma_cfg.patience = 40;
    cma_cfg.record_history = true;
    auto cma_sphere = gacha::CMAES::solve_continuous(
        5, clamp_bounds, gacha::benchmarks::sphere, cma_cfg);
    GACHA_CHECK(cma_sphere.best_score < 1e-8);
    GACHA_CHECK(!cma_sphere.history.empty());

    gacha::CMAESConfig cma_rosen_cfg;
    cma_rosen_cfg.max_epochs = 400;
    cma_rosen_cfg.patience = 80;
    auto par_rosen = gacha::make_parallel_evaluator(
        [](const std::vector<double> &v) { return gacha::benchmarks::rosenbrock(v); }, 2);
    auto cma_rosen = gacha::CMAES::solve_continuous(
        4, gacha::ContinuousBounds::clamp(-5.0, 10.0), par_rosen, cma_rosen_cfg);
    GACHA_CHECK(cma_rosen.best_score < 1e-2);

    // 8. L-SHADE on 5D Rastrigin & Ackley
    gacha::LSHADEConfig lshade_cfg;
    lshade_cfg.population_size = 60;
    lshade_cfg.max_epochs = 250;
    lshade_cfg.patience = 50;
    lshade_cfg.record_history = true;
    auto lshade_rast = gacha::LSHADE::solve_continuous(
        5, clamp_bounds, gacha::benchmarks::rastrigin, lshade_cfg);
    GACHA_CHECK(lshade_rast.best_score < 1e-2);
    GACHA_CHECK(!lshade_rast.history.empty());

    auto lshade_ack = gacha::LSHADE::solve_continuous(
        5, gacha::ContinuousBounds::clamp(-32.768, 32.768), gacha::benchmarks::ackley, lshade_cfg);
    GACHA_CHECK(lshade_ack.best_score < 1e-6);

    // 9. Mixed-Integer Constrained Engineering Benchmark (Pressure Vessel via GA::solve_mixed)
    const auto pv_space = gacha::benchmarks::engineering::pressure_vessel_space();
    gacha::GAConfig pv_cfg;
    pv_cfg.population_size = 80;
    pv_cfg.max_epochs = 300;
    pv_cfg.patience = 60;
    const auto pv_res = gacha::GeneticAlgorithm::solve_mixed(
        pv_space,
        gacha::benchmarks::engineering::pressure_vessel,
        gacha::FeasibilityComparator<>{},
        pv_cfg);
    GACHA_CHECK(pv_res.best_score.is_feasible());
    GACHA_CHECK(pv_res.best_score.objective > 5800.0 && pv_res.best_score.objective < 7500.0);

    // 10. Unified ParallelBatchEvaluator across DE, PSO, WOA, CMA-ES, and L-SHADE
    auto par_sphere = gacha::make_parallel_evaluator(
        [](const std::vector<double> &v) { return gacha::benchmarks::sphere(v); }, 2);
    de_cfg.max_epochs = 80;
    const auto de_par = gacha::DifferentialEvolution::solve_continuous(4, -5.0, 5.0, par_sphere, de_cfg);
    GACHA_CHECK(de_par.best_score < 1e-2);
    gacha::PSOConfig pso_par_cfg;
    pso_par_cfg.population_size = 24;
    pso_par_cfg.max_epochs = 80;
    const auto pso_par = gacha::ParticleSwarm::solve_continuous(4, -5.0, 5.0, par_sphere, pso_par_cfg);
    GACHA_CHECK(pso_par.best_score < 1e-2);
    gacha::WOAConfig woa_par_cfg;
    woa_par_cfg.population_size = 24;
    woa_par_cfg.max_epochs = 80;
    const auto woa_par = gacha::WhaleOptimization::solve_continuous(4, -5.0, 5.0, par_sphere, woa_par_cfg);
    GACHA_CHECK(woa_par.best_score < 1e-2);
}

void test_continuous_validation() {
    auto dummy = [](const std::vector<double> &) { return 0.0; };
    GACHA_EXPECT_INVALID(gacha::ParticleSwarm::solve_continuous(0, -1.0, 1.0, dummy));
    GACHA_EXPECT_INVALID(gacha::ParticleSwarm::solve_continuous(2, 5.0, 1.0, dummy));
    GACHA_EXPECT_INVALID(gacha::DifferentialEvolution::solve_continuous(0, -1.0, 1.0, dummy));
    gacha::DEConfig bad_de;
    bad_de.population_size = 3;
    GACHA_EXPECT_INVALID(gacha::DifferentialEvolution::solve_continuous(2, -1.0, 1.0, dummy, bad_de));
    GACHA_EXPECT_INVALID(gacha::WhaleOptimization::solve_continuous(0, -1.0, 1.0, dummy));
    GACHA_EXPECT_INVALID(gacha::SimulatedAnnealing::solve_continuous(2, 1.0, 1.0, dummy));
    GACHA_EXPECT_INVALID(gacha::GeneticAlgorithm::solve_continuous(0, -1.0, 1.0, dummy));
    GACHA_EXPECT_INVALID(gacha::CMAES::solve_continuous(0, -1.0, 1.0, dummy));
    GACHA_EXPECT_INVALID(gacha::LSHADE::solve_continuous(0, -1.0, 1.0, dummy));
}

} // namespace

int main() {
    test_continuous_solvers();
    test_continuous_validation();
    std::cout << "test_continuous_solvers passed!\n";
    return 0;
}
