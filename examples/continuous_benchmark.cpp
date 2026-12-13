#include "gacha/algorithms/evolutionary/cmaes.hpp"
#include "gacha/algorithms/evolutionary/de.hpp"
#include "gacha/algorithms/evolutionary/ga.hpp"
#include "gacha/algorithms/evolutionary/lshade.hpp"
#include "gacha/algorithms/swarm/pso.hpp"
#include "gacha/algorithms/swarm/woa.hpp"
#include "gacha/algorithms/trajectory/sa.hpp"
#include "gacha/benchmarks/functions.hpp"
#include "gacha/metrics/experiment.hpp"
#include "gacha/utilities/svg.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct FunctionSpec {
    std::string name;
    double low;
    double high;
    std::function<double(const std::vector<double> &)> fn;
};

} // namespace

int main(int argc, char **argv) {
    int dim = 10;
    std::size_t max_evals = 15000;
    int num_runs = 5;
    std::uint32_t seed = 42;
    std::string csv_path;
    std::string svg_path;
    std::string boxplot_path;
    std::string target_func = "rastrigin";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--dim" && i + 1 < argc) {
            dim = std::stoi(argv[++i]);
        } else if (arg == "--evals" && i + 1 < argc) {
            max_evals = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (arg == "--runs" && i + 1 < argc) {
            num_runs = std::stoi(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (arg == "--svg" && i + 1 < argc) {
            svg_path = argv[++i];
        } else if (arg == "--boxplot" && i + 1 < argc) {
            boxplot_path = argv[++i];
        } else if (arg == "--func" && i + 1 < argc) {
            target_func = argv[++i];
        }
    }

    const std::vector<FunctionSpec> suite = {
        {"sphere", -5.12, 5.12, gacha::benchmarks::sphere},
        {"rastrigin", -5.12, 5.12, gacha::benchmarks::rastrigin},
        {"rosenbrock", -5.0, 10.0, gacha::benchmarks::rosenbrock},
        {"ackley", -32.768, 32.768, gacha::benchmarks::ackley},
        {"griewank", -600.0, 600.0, gacha::benchmarks::griewank},
        {"schwefel", -500.0, 500.0, gacha::benchmarks::schwefel},
    };

    std::cout << "Continuous Benchmark (dim=" << dim << ", max_evals=" << max_evals
              << ", runs=" << num_runs << ")\n\n";

    std::vector<gacha::metrics::SolverBenchmarkRecord<std::vector<double>, double>> all_records;
    std::vector<gacha::svg::SvgBandSeries> band_series;
    std::vector<gacha::svg::SvgBoxItem> box_items;

    for (const auto &spec : suite) {
        const auto clamp_bounds = gacha::ContinuousBounds::clamp(spec.low, spec.high);
        const auto reflect_bounds = gacha::ContinuousBounds::reflect(spec.low, spec.high);
        const bool is_target = (spec.name == target_func);

        std::vector<gacha::metrics::SolverBenchmarkRecord<std::vector<double>, double>> func_recs;

        func_recs.push_back(gacha::metrics::run_solver_benchmark(
            "CMA-ES", spec.name, num_runs, seed,
            [&](std::uint32_t s) {
                gacha::CMAESConfig cfg;
                cfg.max_epochs = 0;
                cfg.max_evals = max_evals;
                cfg.patience = 0;
                cfg.record_history = true;
                cfg.seed = s;
                return gacha::CMAES::solve_continuous(dim, clamp_bounds, spec.fn, cfg);
            },
            1e-2, false, 50, max_evals));

        func_recs.push_back(gacha::metrics::run_solver_benchmark(
            "L-SHADE", spec.name, num_runs, seed + 100,
            [&](std::uint32_t s) {
                gacha::LSHADEConfig cfg;
                cfg.max_epochs = 0;
                cfg.max_evals = max_evals;
                cfg.patience = 0;
                cfg.record_history = true;
                cfg.seed = s;
                return gacha::LSHADE::solve_continuous(dim, clamp_bounds, spec.fn, cfg);
            },
            1e-2, false, 50, max_evals));

        func_recs.push_back(gacha::metrics::run_solver_benchmark(
            "DE/rand/1", spec.name, num_runs, seed + 200,
            [&](std::uint32_t s) {
                gacha::DEConfig cfg;
                cfg.population_size = 50;
                cfg.max_epochs = 0;
                cfg.max_evals = max_evals;
                cfg.patience = 0;
                cfg.strategy = gacha::DEStrategy::Rand1Bin;
                cfg.record_history = true;
                cfg.seed = s;
                return gacha::DifferentialEvolution::solve_continuous(dim, clamp_bounds, spec.fn, cfg);
            },
            1e-2, false, 50, max_evals));

        func_recs.push_back(gacha::metrics::run_solver_benchmark(
            "PSO", spec.name, num_runs, seed + 300,
            [&](std::uint32_t s) {
                gacha::PSOConfig cfg;
                cfg.population_size = 50;
                cfg.max_epochs = 0;
                cfg.max_evals = max_evals;
                cfg.patience = 0;
                cfg.record_history = true;
                cfg.seed = s;
                return gacha::ParticleSwarm::solve_continuous(dim, clamp_bounds, spec.fn, cfg);
            },
            1e-2, false, 50, max_evals));

        func_recs.push_back(gacha::metrics::run_solver_benchmark(
            "WOA", spec.name, num_runs, seed + 400,
            [&](std::uint32_t s) {
                gacha::WOAConfig cfg;
                cfg.population_size = 50;
                cfg.max_epochs = 0;
                cfg.max_evals = max_evals;
                cfg.patience = 0;
                cfg.record_history = true;
                cfg.seed = s;
                return gacha::WhaleOptimization::solve_continuous(dim, reflect_bounds, spec.fn, cfg);
            },
            1e-2, false, 50, max_evals));

        func_recs.push_back(gacha::metrics::run_solver_benchmark(
            "GA(SBX)", spec.name, num_runs, seed + 500,
            [&](std::uint32_t s) {
                gacha::GAConfig cfg;
                cfg.population_size = 50;
                cfg.max_epochs = 0;
                cfg.max_evals = max_evals;
                cfg.patience = 0;
                cfg.record_history = true;
                cfg.seed = s;
                return gacha::GeneticAlgorithm::solve_continuous(dim, clamp_bounds, spec.fn, cfg);
            },
            1e-2, false, 50, max_evals));

        // Compare against CMA-ES (index 0)
        gacha::metrics::compare_against_baseline(std::span(func_recs), 0);

        if (is_target) {
            for (const auto &rec : func_recs) {
                band_series.push_back({rec.solver_name, rec.nfe_curve.eval_grid,
                                       rec.nfe_curve.median, rec.nfe_curve.q25, rec.nfe_curve.q75, ""});
                std::vector<double> vals;
                vals.reserve(rec.runs.size());
                for (const auto &r : rec.runs) {
                    vals.push_back(r.best_score);
                }
                box_items.push_back({rec.solver_name, std::move(vals), ""});
            }
        }

        for (auto &rec : func_recs) {
            all_records.push_back(std::move(rec));
        }
    }

    std::cout << gacha::metrics::format_markdown_table<std::vector<double>, double>(all_records)
              << "\n";

    if (!csv_path.empty()) {
        std::ofstream csv(csv_path);
        csv << gacha::metrics::format_csv_table<std::vector<double>, double>(all_records);
        std::cout << "Saved benchmark summary CSV to " << csv_path << "\n";
    }

    if (!svg_path.empty() && !band_series.empty()) {
        gacha::svg::SvgPlotOptions opts;
        opts.title = std::to_string(dim) + "D " + target_func + " NFE Convergence (Median + IQR, " +
                     std::to_string(num_runs) + " Seeds)";
        opts.x_label = "Function Evaluations (NFE)";
        opts.y_label = "Best Objective";
        opts.log_y = true;
        if (gacha::svg::save_svg(svg_path, gacha::svg::render_convergence_bands(band_series, opts))) {
            std::cout << "Saved NFE convergence bands SVG to " << svg_path << "\n";
        }
    }

    if (!boxplot_path.empty() && !box_items.empty()) {
        gacha::svg::SvgPlotOptions opts;
        opts.title = std::to_string(dim) + "D " + target_func + " Final Score Distribution (" +
                     std::to_string(num_runs) + " Seeds)";
        opts.y_label = "Best Objective";
        opts.log_y = true;
        if (gacha::svg::save_svg(boxplot_path, gacha::svg::render_boxplot(box_items, opts))) {
            std::cout << "Saved boxplot SVG to " << boxplot_path << "\n";
        }
    }

    return 0;
}
