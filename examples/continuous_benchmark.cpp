#include "gene_gym/metaheuristics/de.hpp"
#include "gene_gym/metaheuristics/ga.hpp"
#include "gene_gym/metaheuristics/pso.hpp"
#include "gene_gym/metaheuristics/sa.hpp"
#include "gene_gym/metaheuristics/woa.hpp"
#include "gene_gym/utilities/benchmarks.hpp"
#include "gene_gym/utilities/svg.hpp"

#include <algorithm>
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
    int max_epochs = 400;
    std::uint32_t seed = 42;
    std::string csv_path;
    std::string svg_path;
    std::string csv_func = "rastrigin";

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
        } else if (arg == "--func" && i + 1 < argc) {
            csv_func = argv[++i];
        }
    }

    const std::vector<FunctionSpec> suite = {
        {"sphere", -5.12, 5.12, gene_gym::benchmarks::sphere},
        {"rastrigin", -5.12, 5.12, gene_gym::benchmarks::rastrigin},
        {"rosenbrock", -5.0, 10.0, gene_gym::benchmarks::rosenbrock},
        {"ackley", -32.768, 32.768, gene_gym::benchmarks::ackley},
    };

    std::cout << "Continuous Benchmark (dim=" << dim << ", max_epochs=" << max_epochs
              << ", unified bounded API)\n";
    std::cout << std::left << std::setw(13) << "Function" << std::setw(14) << "PSO(clamp)"
              << std::setw(14) << "WOA(reflect)" << std::setw(14) << "DE/rand/1"
              << std::setw(14) << "DE/best/1" << std::setw(14) << "GA(SBX)"
              << std::setw(14) << "SA(clamp)" << "\n";
    std::cout << std::string(97, '-') << "\n";

    std::vector<double> pso_hist;
    std::vector<double> woa_hist;
    std::vector<double> der_hist;
    std::vector<double> deb_hist;
    std::vector<double> ga_hist;

    for (const auto &spec : suite) {
        const bool capture = ((!csv_path.empty() || !svg_path.empty()) && spec.name == csv_func);
        const auto clamp_bounds = gene_gym::ContinuousBounds::clamp(spec.low, spec.high);
        const auto reflect_bounds = gene_gym::ContinuousBounds::reflect(spec.low, spec.high);

        gene_gym::PSOConfig pso_cfg;
        pso_cfg.num_particles = 50;
        pso_cfg.max_epochs = max_epochs;
        pso_cfg.patience = 0;
        pso_cfg.record_history = capture;
        pso_cfg.seed = seed;
        const auto pso_res =
            gene_gym::ParticleSwarm::solve_continuous(dim, clamp_bounds, spec.fn, pso_cfg);

        gene_gym::WOAConfig woa_cfg;
        woa_cfg.population_size = 50;
        woa_cfg.max_epochs = max_epochs;
        woa_cfg.patience = 0;
        woa_cfg.record_history = capture;
        woa_cfg.seed = seed + 1;
        const auto woa_res =
            gene_gym::WhaleOptimization::solve_continuous(dim, reflect_bounds, spec.fn, woa_cfg);

        gene_gym::DEConfig der_cfg;
        der_cfg.population_size = 50;
        der_cfg.max_epochs = max_epochs;
        der_cfg.patience = 0;
        der_cfg.strategy = gene_gym::DEStrategy::Rand1Bin;
        der_cfg.record_history = capture;
        der_cfg.seed = seed + 2;
        const auto der_res =
            gene_gym::DifferentialEvolution::solve_continuous(dim, clamp_bounds, spec.fn, der_cfg);

        gene_gym::DEConfig deb_cfg = der_cfg;
        deb_cfg.strategy = gene_gym::DEStrategy::Best1Bin;
        deb_cfg.seed = seed + 3;
        const auto deb_res =
            gene_gym::DifferentialEvolution::solve_continuous(dim, clamp_bounds, spec.fn, deb_cfg);

        gene_gym::GAConfig ga_cfg;
        ga_cfg.population_size = 50;
        ga_cfg.max_epochs = max_epochs;
        ga_cfg.patience = 0;
        ga_cfg.record_history = capture;
        ga_cfg.seed = seed + 4;
        const auto ga_res =
            gene_gym::GeneticAlgorithm::solve_continuous(dim, clamp_bounds, spec.fn, ga_cfg);

        gene_gym::SAConfig sa_cfg;
        sa_cfg.initial_temp = 50.0;
        sa_cfg.min_temp = 1e-8;
        sa_cfg.max_iterations = max_epochs * 20;
        sa_cfg.seed = seed + 5;
        const auto sa_res = gene_gym::SimulatedAnnealing::solve_continuous(
            dim, clamp_bounds, spec.fn, sa_cfg, gene_gym::cooling::exponential(0.999));

        std::cout << std::left << std::setw(13) << spec.name << std::scientific << std::setprecision(3)
                  << std::setw(14) << pso_res.best_score << std::setw(14) << woa_res.best_score
                  << std::setw(14) << der_res.best_score << std::setw(14) << deb_res.best_score
                  << std::setw(14) << ga_res.best_score << std::setw(14) << sa_res.best_score
                  << "\n";

        if (capture) {
            pso_hist = pso_res.history;
            woa_hist = woa_res.history;
            der_hist = der_res.history;
            deb_hist = deb_res.history;
            ga_hist = ga_res.history;
        }
    }

    if (!csv_path.empty() && !pso_hist.empty()) {
        std::ofstream csv(csv_path);
        csv << "epoch,PSO_clamp,WOA_reflect,DE_rand_1,DE_best_1,GA_SBX\n";
        const std::size_t len = std::max(
            {pso_hist.size(), woa_hist.size(), der_hist.size(), deb_hist.size(), ga_hist.size()});
        for (std::size_t i = 0; i < len; ++i) {
            csv << (i + 1) << ",";
            if (i < pso_hist.size()) csv << pso_hist[i];
            csv << ",";
            if (i < woa_hist.size()) csv << woa_hist[i];
            csv << ",";
            if (i < der_hist.size()) csv << der_hist[i];
            csv << ",";
            if (i < deb_hist.size()) csv << deb_hist[i];
            csv << ",";
            if (i < ga_hist.size()) csv << ga_hist[i];
            csv << "\n";
        }
        std::cout << "Saved convergence history for '" << csv_func << "' to " << csv_path << "\n";
    }

    if (!svg_path.empty() && !pso_hist.empty()) {
        std::vector<gene_gym::svg::SvgSeries> series = {
            {"PSO (clamp)", pso_hist, ""},
            {"WOA (reflect)", woa_hist, ""},
            {"DE/rand/1", der_hist, ""},
            {"DE/best/1", deb_hist, ""},
            {"GA (SBX)", ga_hist, ""},
        };
        gene_gym::svg::SvgPlotOptions opts;
        opts.title = "10D " + csv_func + " Convergence Comparison (" +
                     std::to_string(max_epochs) + " Epochs)";
        opts.x_label = "Epoch";
        opts.y_label = "Best Objective";
        opts.log_y = true;
        if (gene_gym::svg::save_svg(svg_path, gene_gym::svg::render_convergence(series, opts))) {
            std::cout << "Saved SVG convergence chart to " << svg_path << "\n";
        }
    }

    return 0;
}
