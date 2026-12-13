#include "gacha/algorithms/evolutionary/moead.hpp"
#include "gacha/algorithms/evolutionary/nsga2.hpp"
#include "gacha/algorithms/evolutionary/nsga3.hpp"
#include "gacha/benchmarks/functions.hpp"
#include "gacha/benchmarks/graph_generator.hpp"
#include "gacha/metrics/multi_objective.hpp"
#include "gacha/utilities/svg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    int dim = 10;
    int max_epochs = 220;
    std::uint32_t seed = 42;
    std::string csv_path;
    std::string svg_path;
    std::string svg_problem = "zdt3";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--dim" && i + 1 < argc) {
            dim = std::stoi(argv[++i]);
        } else if (arg == "--epochs" && i + 1 < argc) {
            max_epochs = std::stoi(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (arg == "--svg" && i + 1 < argc) {
            svg_path = argv[++i];
        } else if (arg == "--svg-problem" && i + 1 < argc) {
            svg_problem = argv[++i];
        }
    }

    const auto zdt1_ref = gacha::benchmarks::zdt1_reference_front(250);
    const auto zdt3_ref = gacha::benchmarks::zdt3_reference_front(400);
    const auto dtlz2_ref = gacha::benchmarks::dtlz2_reference_front(3, 12);

    std::cout << "=== Part 1: Multi-Objective Solvers (NSGA-II vs MOEA/D vs NSGA-III) ===\n";
    std::cout << std::left << std::setw(10) << "Problem" << std::setw(12) << "Solver"
              << std::setw(8) << "|PF|" << std::setw(11) << "HV" << std::setw(11) << "IGD+"
              << std::setw(11) << "GD" << std::setw(11) << "Spacing" << "Time(ms)\n";
    std::cout << std::string(84, '-') << "\n";

    auto report_row = [&](const std::string &prob,
                          const std::string &solver,
                          const auto &res,
                          const std::vector<gacha::pareto::CostVector> &ref,
                          std::span<const double> hv_ref) {
        const auto obj = gacha::metrics::extract_objectives(res.pareto_front);
        const double hv = obj.empty() ? 0.0 : gacha::metrics::hypervolume(obj, hv_ref, 25000, seed);
        const double igdp = obj.empty() ? 0.0 : gacha::metrics::igd_plus(obj, ref);
        const double gd = obj.empty() ? 0.0 : gacha::metrics::gd(obj, ref);
        const double sp = gacha::metrics::spacing(obj);
        std::cout << std::left << std::setw(10) << prob << std::setw(12) << solver
                  << std::setw(8) << res.pareto_front.size()
                  << std::fixed << std::setprecision(4) << std::setw(11) << hv
                  << std::scientific << std::setprecision(2) << std::setw(11) << igdp
                  << std::setw(11) << gd << std::setw(11) << sp
                  << std::fixed << std::setprecision(2) << res.elapsed_ms << "\n";
    };

    gacha::NSGA2Config n2_cfg;
    n2_cfg.population_size = 91;
    n2_cfg.max_epochs = max_epochs;
    n2_cfg.seed = seed;

    gacha::MOEADConfig md_cfg;
    md_cfg.population_size = 91;
    md_cfg.max_epochs = max_epochs;
    md_cfg.neighbor_size = 18;
    md_cfg.seed = seed;

    gacha::NSGA3Config n3_cfg;
    n3_cfg.population_size = 91;
    n3_cfg.max_epochs = max_epochs;
    n3_cfg.seed = seed;

    const auto zdt1_n2 = gacha::NSGA2::solve_continuous(dim, 0.0, 1.0, gacha::benchmarks::zdt1, n2_cfg);
    const auto zdt1_md = gacha::MOEAD::solve_continuous(dim, 0.0, 1.0, gacha::benchmarks::zdt1, md_cfg);
    const auto zdt1_n3 = gacha::NSGA3::solve_continuous(dim, 0.0, 1.0, gacha::benchmarks::zdt1, n3_cfg);
    const std::array<double, 2> zdt_hv_ref{1.1, 1.1};
    report_row("ZDT1", "NSGA-II", zdt1_n2, zdt1_ref, zdt_hv_ref);
    report_row("ZDT1", "MOEA/D", zdt1_md, zdt1_ref, zdt_hv_ref);
    report_row("ZDT1", "NSGA-III", zdt1_n3, zdt1_ref, zdt_hv_ref);

    const auto zdt3_n2 = gacha::NSGA2::solve_continuous(dim, 0.0, 1.0, gacha::benchmarks::zdt3, n2_cfg);
    const auto zdt3_md = gacha::MOEAD::solve_continuous(dim, 0.0, 1.0, gacha::benchmarks::zdt3, md_cfg);
    const auto zdt3_n3 = gacha::NSGA3::solve_continuous(dim, 0.0, 1.0, gacha::benchmarks::zdt3, n3_cfg);
    report_row("ZDT3", "NSGA-II", zdt3_n2, zdt3_ref, zdt_hv_ref);
    report_row("ZDT3", "MOEA/D", zdt3_md, zdt3_ref, zdt_hv_ref);
    report_row("ZDT3", "NSGA-III", zdt3_n3, zdt3_ref, zdt_hv_ref);

    gacha::MOEADConfig md3_cfg = md_cfg;
    md3_cfg.method = gacha::DecompositionMethod::PBI;
    const auto dtlz2_n2 = gacha::NSGA2::solve_continuous(7, 0.0, 1.0, gacha::benchmarks::dtlz2_3d, n2_cfg);
    const auto dtlz2_md = gacha::MOEAD::solve_continuous(7, 0.0, 1.0, gacha::benchmarks::dtlz2_3d, md3_cfg);
    const auto dtlz2_n3 = gacha::NSGA3::solve_continuous(7, 0.0, 1.0, gacha::benchmarks::dtlz2_3d, n3_cfg);
    const std::array<double, 3> dtlz_hv_ref{1.2, 1.2, 1.2};
    report_row("DTLZ2(3D)", "NSGA-II", dtlz2_n2, dtlz2_ref, dtlz_hv_ref);
    report_row("DTLZ2(3D)", "MOEA/D-PBI", dtlz2_md, dtlz2_ref, dtlz_hv_ref);
    report_row("DTLZ2(3D)", "NSGA-III", dtlz2_n3, dtlz2_ref, dtlz_hv_ref);

    if (!csv_path.empty()) {
        std::ofstream csv(csv_path);
        csv << "problem,solver,f1,f2\n";
        for (const auto &sol : zdt1_n2.pareto_front) {
            csv << "ZDT1,NSGA2," << sol.objectives[0] << "," << sol.objectives[1] << "\n";
        }
        for (const auto &sol : zdt3_n2.pareto_front) {
            csv << "ZDT3,NSGA2," << sol.objectives[0] << "," << sol.objectives[1] << "\n";
        }
        std::cout << "Saved Pareto front samples to " << csv_path << "\n";
    }

    if (!svg_path.empty()) {
        std::vector<gacha::svg::SvgPoint2D> pts;
        std::vector<gacha::svg::SvgPoint2D> ref_pts;
        const bool is_zdt1 = (svg_problem == "zdt1");
        const auto &src = is_zdt1 ? zdt1_n2.pareto_front : zdt3_n2.pareto_front;
        const auto &ref_src = is_zdt1 ? zdt1_ref : zdt3_ref;
        for (const auto &sol : src) {
            pts.push_back({sol.objectives[0], sol.objectives[1]});
        }
        for (const auto &r : ref_src) {
            ref_pts.push_back({r[0], r[1]});
        }
        gacha::svg::SvgPlotOptions opts;
        opts.title = std::string("NSGA-II on ") + std::to_string(dim) + "D " +
                     (is_zdt1 ? "ZDT1" : "ZDT3") + " Pareto Front";
        opts.x_label = "f1";
        opts.y_label = "f2";
        if (gacha::svg::save_svg(
                svg_path,
                gacha::svg::render_pareto_front(
                    pts, ref_pts, opts, "NSGA-II", "Analytical PF*"))) {
            std::cout << "Saved Pareto front SVG to " << svg_path << "\n";
        }
    }

    // --- Part 2: Bi-Objective TSP (Distance vs Risk/Toll) ---
    const int n_cities = 12;
    std::mt19937 rng(seed);
    const auto dist_mat = gacha::graph::weighted_complete_graph(n_cities, 10, 100, rng);
    const auto risk_mat = gacha::graph::weighted_complete_graph(n_cities, 1, 50, rng);

    gacha::NSGA2Config tsp_cfg;
    tsp_cfg.population_size = 80;
    tsp_cfg.max_epochs = 200;
    tsp_cfg.crossover_rate = 0.85;
    tsp_cfg.mutation_rate = 0.25;
    tsp_cfg.seed = seed;

    const auto tsp_res = gacha::NSGA2::solve_permutation(
        n_cities,
        [&](const std::vector<int> &tour) -> gacha::pareto::CostVector {
            double total_d = 0.0;
            double total_r = 0.0;
            for (int i = 0; i < n_cities; ++i) {
                const int u = tour[i];
                const int v = tour[(i + 1) % n_cities];
                total_d += static_cast<double>(dist_mat[u][v]);
                total_r += static_cast<double>(risk_mat[u][v]);
            }
            return {total_d, total_r};
        },
        tsp_cfg);

    std::cout << "\n=== Part 2: NSGA-II Bi-Objective TSP (" << n_cities << " Cities) ===\n";
    std::cout << "Solved in " << std::fixed << std::setprecision(2) << tsp_res.elapsed_ms
              << " ms | Distinct Pareto trade-offs: " << tsp_res.pareto_front.size() << "\n";

    return 0;
}
