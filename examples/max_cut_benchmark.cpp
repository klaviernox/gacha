#include "gene_gym/metaheuristics/pso.hpp"
#include "gene_gym/metaheuristics/tabu.hpp"
#include "gene_gym/utilities/graph_generator.hpp"
#include "gene_gym/utilities/svg.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

int evaluate_cut(const gene_gym::graph::AdjacencyList &adj, const std::vector<int> &partition) {
    const int n = static_cast<int>(adj.size());
    bool has_zero = false;
    bool has_one = false;
    for (int side : partition) {
        if (side == 0) {
            has_zero = true;
        } else {
            has_one = true;
        }
    }
    if (!has_zero || !has_one) {
        return -1;
    }

    int cut = 0;
    for (int u = 0; u < n; ++u) {
        for (int v : adj[u]) {
            if (u < v && partition[u] != partition[v]) {
                ++cut;
            }
        }
    }
    return cut;
}

} // namespace

int main(int argc, char **argv) {
    int min_n = 5;
    int max_n = 50;
    std::uint32_t seed = 42;
    std::string csv_path;
    std::string svg_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--min-n" && i + 1 < argc) {
            min_n = std::stoi(argv[++i]);
        } else if (arg == "--max-n" && i + 1 < argc) {
            max_n = std::stoi(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (arg == "--svg" && i + 1 < argc) {
            svg_path = argv[++i];
        }
    }

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        csv << "n,naive_cut,hybrid_cut,tabu_cut,naive_ms,hybrid_ms,tabu_ms\n";
    }

    gene_gym::svg::SvgXYSeries pso_cut_pts{"Binary PSO", {}, "", true};
    gene_gym::svg::SvgXYSeries hybrid_cut_pts{"Hybrid PSO+SA", {}, "", true};
    gene_gym::svg::SvgXYSeries tabu_cut_pts{"Tabu Search", {}, "", true};
    gene_gym::svg::SvgXYSeries pso_ms_pts{"Binary PSO", {}, "", true};
    gene_gym::svg::SvgXYSeries hybrid_ms_pts{"Hybrid PSO+SA", {}, "", true};
    gene_gym::svg::SvgXYSeries tabu_ms_pts{"Tabu Search", {}, "", true};

    std::mt19937 rng(seed);

    std::cout << std::left << std::setw(6) << "N" << std::setw(11) << "PSO Cut" << std::setw(11)
              << "Hybrid" << std::setw(11) << "Tabu" << std::setw(11) << "PSO(ms)"
              << std::setw(11) << "Hybrid(ms)" << std::setw(11) << "Tabu(ms)" << "\n";
    std::cout << std::string(72, '-') << "\n";

    for (int n = min_n; n <= max_n; ++n) {
        auto graph = gene_gym::graph::sparse_graph(n, rng);
        auto eval_cut = [&](const std::vector<int> &part) { return evaluate_cut(graph, part); };

        gene_gym::PSOConfig pso_cfg;
        pso_cfg.num_particles = 40;
        pso_cfg.max_epochs = 400;
        pso_cfg.patience = 7;
        pso_cfg.seed = rng();

        auto t1 = std::chrono::steady_clock::now();
        auto naive_res = gene_gym::ParticleSwarm::solve_discrete(
            n, 0, 1, eval_cut, std::greater<>{}, pso_cfg);
        auto t2 = std::chrono::steady_clock::now();
        const auto naive_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();

        gene_gym::HybridPSOSAConfig hybrid_cfg;
        hybrid_cfg.pso = pso_cfg;
        hybrid_cfg.pso.seed = rng();
        hybrid_cfg.sa.initial_temp = 1000.0;
        hybrid_cfg.sa.min_temp = 1e-4;
        hybrid_cfg.sa_trigger_patience = 4;

        auto t3 = std::chrono::steady_clock::now();
        auto hybrid_res = gene_gym::HybridPSOSA::solve_discrete(
            n, 0, 1, eval_cut, std::greater<>{}, hybrid_cfg);
        auto t4 = std::chrono::steady_clock::now();
        const auto hybrid_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t4 - t3).count();

        gene_gym::TabuConfig tabu_cfg;
        tabu_cfg.max_iterations = 150;
        tabu_cfg.patience = 30;
        tabu_cfg.tabu_tenure = std::max(3, n / 4);
        tabu_cfg.seed = rng();

        auto t5 = std::chrono::steady_clock::now();
        auto tabu_res = gene_gym::TabuSearch::solve_discrete(
            n, 0, 1, eval_cut, std::greater<>{}, tabu_cfg);
        auto t6 = std::chrono::steady_clock::now();
        const auto tabu_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t6 - t5).count();

        std::cout << std::left << std::setw(6) << n << std::setw(11) << naive_res.best_score
                  << std::setw(11) << hybrid_res.best_score << std::setw(11) << tabu_res.best_score
                  << std::setw(11) << naive_ms << std::setw(11) << hybrid_ms << std::setw(11)
                  << tabu_ms << "\n";

        if (csv.is_open()) {
            csv << n << "," << naive_res.best_score << "," << hybrid_res.best_score << ","
                << tabu_res.best_score << "," << naive_ms << "," << hybrid_ms << "," << tabu_ms
                << "\n";
        }
        if (!svg_path.empty()) {
            const double x = static_cast<double>(n);
            pso_cut_pts.points.push_back({x, static_cast<double>(naive_res.best_score)});
            hybrid_cut_pts.points.push_back({x, static_cast<double>(hybrid_res.best_score)});
            tabu_cut_pts.points.push_back({x, static_cast<double>(tabu_res.best_score)});
            pso_ms_pts.points.push_back({x, static_cast<double>(naive_ms)});
            hybrid_ms_pts.points.push_back({x, static_cast<double>(hybrid_ms)});
            tabu_ms_pts.points.push_back({x, static_cast<double>(tabu_ms)});
        }
    }

    if (!svg_path.empty()) {
        gene_gym::svg::SvgXYPanel left{"Cut Size vs Graph Size", "Graph Size (N)", "Cut Size",
                                       {pso_cut_pts, hybrid_cut_pts, tabu_cut_pts}, false, true};
        gene_gym::svg::SvgXYPanel right{"Runtime Scaling", "Graph Size (N)", "Runtime (ms)",
                                        {pso_ms_pts, hybrid_ms_pts, tabu_ms_pts}, false, true};
        if (gene_gym::svg::save_svg(
                svg_path, gene_gym::svg::render_dual_xy_chart(left, right, "Max-Cut Scaling Benchmark"))) {
            std::cout << "Saved Max-Cut scaling SVG to " << svg_path << "\n";
        }
    }

    return 0;
}
