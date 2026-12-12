#include "gene_gym/metaheuristics/nsga2.hpp"
#include "gene_gym/utilities/benchmarks.hpp"
#include "gene_gym/utilities/graph_generator.hpp"
#include "gene_gym/utilities/svg.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    int dim = 10;
    int max_epochs = 250;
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

    auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    // --- Part 1: Continuous Bi-Objective ZDT1 & ZDT3 ---
    gene_gym::NSGA2Config cfg;
    cfg.population_size = 80;
    cfg.max_epochs = max_epochs;
    cfg.seed = seed;

    const auto t0 = std::chrono::steady_clock::now();
    const auto zdt1_res =
        gene_gym::NSGA2::solve_continuous(dim, 0.0, 1.0, gene_gym::benchmarks::zdt1, cfg);
    const auto t1 = std::chrono::steady_clock::now();

    double zdt1_err = 0.0;
    for (const auto &sol : zdt1_res.pareto_front) {
        const double f1 = sol.objectives[0];
        const double f2 = sol.objectives[1];
        zdt1_err += std::abs(f2 - (1.0 - std::sqrt(std::max(0.0, f1))));
    }
    zdt1_err /= static_cast<double>(std::max<std::size_t>(1, zdt1_res.pareto_front.size()));

    const auto t2 = std::chrono::steady_clock::now();
    const auto zdt3_res =
        gene_gym::NSGA2::solve_continuous(dim, 0.0, 1.0, gene_gym::benchmarks::zdt3, cfg);
    const auto t3 = std::chrono::steady_clock::now();

    constexpr double kTenPi = 31.4159265358979323846;
    double zdt3_err = 0.0;
    for (const auto &sol : zdt3_res.pareto_front) {
        const double f1 = sol.objectives[0];
        const double f2 = sol.objectives[1];
        const double true_f2 = 1.0 - std::sqrt(std::max(0.0, f1)) - f1 * std::sin(kTenPi * f1);
        zdt3_err += std::abs(f2 - true_f2);
    }
    zdt3_err /= static_cast<double>(std::max<std::size_t>(1, zdt3_res.pareto_front.size()));

    std::cout << "=== Part 1: NSGA-II Continuous Multi-Objective Benchmarks (dim=" << dim << ") ===\n";
    std::cout << std::left << std::setw(10) << "Problem" << std::setw(12) << "FrontSize"
              << std::setw(22) << "f1 Range" << std::setw(16) << "Mean|f2-PF*|"
              << "Time(ms)\n";
    std::cout << std::string(70, '-') << "\n";

    auto print_row = [&](const std::string &name, const auto &res, double err, double elapsed_ms) {
        const double f1_min = res.pareto_front.front().objectives[0];
        const double f1_max = res.pareto_front.back().objectives[0];
        std::cout << std::left << std::setw(10) << name << std::setw(12)
                  << res.pareto_front.size() << "[" << std::fixed << std::setprecision(3) << f1_min
                  << ", " << f1_max << "]      " << std::scientific << std::setprecision(2)
                  << std::setw(16) << err << std::fixed << std::setprecision(2) << elapsed_ms
                  << "\n";
    };
    print_row("ZDT1", zdt1_res, zdt1_err, ms(t0, t1));
    print_row("ZDT3", zdt3_res, zdt3_err, ms(t2, t3));

    if (!csv_path.empty()) {
        std::ofstream csv(csv_path);
        csv << "problem,f1,f2\n";
        for (const auto &sol : zdt1_res.pareto_front) {
            csv << "ZDT1," << sol.objectives[0] << "," << sol.objectives[1] << "\n";
        }
        for (const auto &sol : zdt3_res.pareto_front) {
            csv << "ZDT3," << sol.objectives[0] << "," << sol.objectives[1] << "\n";
        }
        std::cout << "Saved Pareto front samples to " << csv_path << "\n";
    }

    if (!svg_path.empty()) {
        std::vector<gene_gym::svg::SvgPoint2D> pts;
        std::vector<gene_gym::svg::SvgPoint2D> ref;
        const bool is_zdt1 = (svg_problem == "zdt1");
        const auto &src = is_zdt1 ? zdt1_res.pareto_front : zdt3_res.pareto_front;
        for (const auto &sol : src) {
            pts.push_back({sol.objectives[0], sol.objectives[1]});
        }
        for (int k = 0; k <= 300; ++k) {
            const double f1 = static_cast<double>(k) / 300.0;
            const double f2 = is_zdt1 ? (1.0 - std::sqrt(f1))
                                      : (1.0 - std::sqrt(f1) - f1 * std::sin(kTenPi * f1));
            if (is_zdt1 || f1 <= 0.852) {
                ref.push_back({f1, f2});
            }
        }
        // Keep only non-dominated reference samples for ZDT3
        if (!is_zdt1) {
            std::vector<gene_gym::pareto::CostVector> raw;
            for (const auto &p : ref) {
                raw.push_back({p.x, p.y});
            }
            const auto nd = gene_gym::pareto::filter_nondominated(raw);
            ref.clear();
            for (const auto &v : nd) {
                ref.push_back({v[0], v[1]});
            }
        }
        gene_gym::svg::SvgPlotOptions opts;
        opts.title = std::string("NSGA-II on 10D ") + (is_zdt1 ? "ZDT1" : "ZDT3") +
                     " Pareto Front";
        opts.x_label = "f1";
        opts.y_label = "f2";
        if (gene_gym::svg::save_svg(
                svg_path,
                gene_gym::svg::render_pareto_front(
                    pts, ref, opts, "NSGA-II (pop=80)", "Analytical PF*"))) {
            std::cout << "Saved Pareto front SVG to " << svg_path << "\n";
        }
    }

    // --- Part 2: Bi-Objective TSP (Distance vs Risk/Toll) ---
    const int n_cities = 12;
    std::mt19937 rng(seed);
    const auto dist_mat = gene_gym::graph::weighted_complete_graph(n_cities, 10, 100, rng);
    const auto risk_mat = gene_gym::graph::weighted_complete_graph(n_cities, 1, 50, rng);

    gene_gym::NSGA2Config tsp_cfg;
    tsp_cfg.population_size = 80;
    tsp_cfg.max_epochs = 200;
    tsp_cfg.crossover_rate = 0.85;
    tsp_cfg.mutation_rate = 0.25;
    tsp_cfg.seed = seed;

    const auto t4 = std::chrono::steady_clock::now();
    const auto tsp_res = gene_gym::NSGA2::solve_permutation(
        n_cities,
        [&](const std::vector<int> &tour) -> gene_gym::pareto::CostVector {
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
    const auto t5 = std::chrono::steady_clock::now();

    std::vector<gene_gym::pareto::CostVector> raw_pts;
    for (const auto &sol : tsp_res.pareto_front) {
        raw_pts.push_back(sol.objectives);
    }
    const auto unique_pts = gene_gym::pareto::filter_nondominated(raw_pts);

    std::cout << "\n=== Part 2: NSGA-II Bi-Objective TSP (" << n_cities << " Cities) ===\n";
    std::cout << "Solved in " << std::fixed << std::setprecision(2) << ms(t4, t5)
              << " ms | Distinct Pareto trade-offs: " << unique_pts.size() << "\n";
    for (std::size_t i = 0; i < unique_pts.size(); ++i) {
        std::cout << "  #" << (i + 1) << ": distance=" << static_cast<int>(unique_pts[i][0])
                  << ", risk=" << static_cast<int>(unique_pts[i][1]) << "\n";
    }

    return 0;
}
