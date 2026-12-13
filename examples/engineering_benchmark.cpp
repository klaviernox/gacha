#include "gacha/algorithms/evolutionary/ga.hpp"
#include "gacha/algorithms/evolutionary/moead.hpp"
#include "gacha/algorithms/evolutionary/nsga2.hpp"
#include "gacha/algorithms/evolutionary/nsga3.hpp"
#include "gacha/algorithms/trajectory/sa.hpp"
#include "gacha/benchmarks/engineering.hpp"
#include "gacha/metrics/multi_objective.hpp"

#include <array>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

int main() {
    namespace eng = gacha::benchmarks::engineering;

    std::cout << "=== 1. Mixed-Integer Constrained Pressure Vessel (GA vs SA) ===\n";
    const auto pv_space = eng::pressure_vessel_space();

    gacha::GAConfig ga_cfg;
    ga_cfg.population_size = 80;
    ga_cfg.max_epochs = 400;
    ga_cfg.patience = 80;
    const auto pv_ga = gacha::GeneticAlgorithm::solve_mixed(
        pv_space, eng::pressure_vessel, gacha::FeasibilityComparator<>{}, ga_cfg);

    gacha::SAConfig sa_cfg;
    sa_cfg.initial_temp = 2000.0;
    sa_cfg.min_temp = 1e-4;
    sa_cfg.max_epochs = 12000;
    const auto pv_sa = gacha::SimulatedAnnealing::solve_mixed(
        pv_space, eng::pressure_vessel, gacha::FeasibilityComparator<>{}, sa_cfg);

    std::cout << "  GA (Mixed) : cost=" << std::fixed << std::setprecision(4)
              << pv_ga.best_score.objective << ", feasible=" << pv_ga.best_score.is_feasible()
              << ", evals=" << pv_ga.eval_count << "\n";
    std::cout << "  SA (Mixed) : cost=" << std::fixed << std::setprecision(4)
              << pv_sa.best_score.objective << ", feasible=" << pv_sa.best_score.is_feasible()
              << ", evals=" << pv_sa.eval_count << "\n\n";

    std::cout << "=== 2. Continuous Constrained Welded Beam (GA Generic + Deb Rules) ===\n";
    const auto wb_bounds = eng::welded_beam_bounds();
    const gacha::encoding::ContinuousSpace wb_space =
        gacha::encoding::ContinuousSpace::from_bounds(4, wb_bounds);
    const auto wb_res = gacha::GeneticAlgorithm::solve<std::vector<double>>(
        [&](std::mt19937 &rng) { return gacha::encoding::random_continuous(wb_space, rng); },
        eng::welded_beam,
        gacha::FeasibilityComparator<>{},
        [&](const std::vector<double> &a, const std::vector<double> &b, std::mt19937 &rng) {
            return gacha::encoding::sbx_crossover(a, b, wb_space, 20.0, rng);
        },
        [&](const std::vector<double> &x, std::mt19937 &rng) {
            return gacha::encoding::polynomial_mutation(x, wb_space, 0.25, 20.0, rng);
        },
        ga_cfg);
    std::cout << "  Welded Beam GA : cost=" << std::fixed << std::setprecision(4)
              << wb_res.best_score.objective << ", feasible=" << wb_res.best_score.is_feasible()
              << ", evals=" << wb_res.eval_count << "\n\n";

    std::cout << "=== 3. Constrained Bi-Objective Engineering (Binh-Korn & SRN) ===\n";
    auto run_cmo = [&](const std::string &name,
                       const gacha::ContinuousBounds &b,
                       auto &&fn,
                       std::span<const double> hv_ref) {
        gacha::NSGA2Config n2;
        n2.population_size = 80;
        n2.max_epochs = 150;
        gacha::MOEADConfig md;
        md.population_size = 80;
        md.max_epochs = 150;
        md.neighbor_size = 15;
        gacha::NSGA3Config n3;
        n3.population_size = 80;
        n3.max_epochs = 150;

        const auto r2 = gacha::NSGA2::solve_continuous(2, b, fn, n2);
        const auto rm = gacha::MOEAD::solve_continuous(2, b, fn, md);
        const auto r3 = gacha::NSGA3::solve_continuous(2, b, fn, n3);

        auto print = [&](const std::string &s, const auto &res) {
            std::vector<gacha::pareto::CostVector> feas;
            for (const auto &sol : res.pareto_front) {
                if (sol.is_feasible()) feas.push_back(sol.objectives);
            }
            const double hv = feas.empty() ? 0.0 : gacha::metrics::hypervolume_2d(feas, hv_ref);
            std::cout << "  " << std::left << std::setw(10) << name << std::setw(10) << s
                      << "feasible=" << feas.size() << "/" << res.pareto_front.size()
                      << "  HV=" << std::fixed << std::setprecision(2) << hv
                      << "  time=" << res.elapsed_ms << "ms\n";
        };
        print("NSGA-II", r2);
        print("MOEA/D", rm);
        print("NSGA-III", r3);
    };

    run_cmo("Binh-Korn", eng::binh_korn_bounds(), eng::binh_korn, std::array{145.0, 55.0});
    run_cmo("SRN", eng::srn_bounds(), eng::srn, std::array{250.0, 50.0});
    return 0;
}
