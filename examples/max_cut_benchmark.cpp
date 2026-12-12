#include "gene_gym/utilities/graph_generator.hpp"
#include "gene_gym/metaheuristics/pso.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>

int main(int argc, char **argv) {
    int min_n = 5;
    int max_n = 50;
    std::uint32_t seed = 42;
    std::string csv_path;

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
        }
    }

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        csv << "n,naive_cut,hybrid_cut,naive_ms,hybrid_ms,naive_epoch,hybrid_epoch\n";
    }

    std::mt19937 rng(seed);

    std::cout << std::left << std::setw(6) << "N" << std::setw(12) << "Naive Cut" << std::setw(12)
              << "Hybrid Cut" << std::setw(12) << "Naive(ms)" << std::setw(12) << "Hybrid(ms)"
              << std::setw(12) << "Naive Ep" << std::setw(12) << "Hybrid Ep" << "\n";
    std::cout << std::string(78, '-') << "\n";

    for (int n = min_n; n <= max_n; ++n) {
        auto graph = gene_gym::graph::sparse_graph(n, rng);

        gene_gym::PSOConfig pso_cfg;
        pso_cfg.num_particles = 40;
        pso_cfg.max_epochs = 400;
        pso_cfg.patience = 7;
        pso_cfg.seed = rng();

        auto t1 = std::chrono::steady_clock::now();
        auto naive_res = gene_gym::BinaryMaxCutPSO::solve(graph, pso_cfg);
        auto t2 = std::chrono::steady_clock::now();
        const auto naive_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();

        gene_gym::HybridMaxCutConfig hybrid_cfg;
        hybrid_cfg.pso = pso_cfg;
        hybrid_cfg.pso.seed = rng();
        hybrid_cfg.sa.initial_temp = 1000.0;
        hybrid_cfg.sa.min_temp = 1e-4;
        hybrid_cfg.sa_trigger_patience = 4;

        auto t3 = std::chrono::steady_clock::now();
        auto hybrid_res = gene_gym::HybridMaxCutPSO::solve(graph, hybrid_cfg);
        auto t4 = std::chrono::steady_clock::now();
        const auto hybrid_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t4 - t3).count();

        std::cout << std::left << std::setw(6) << n << std::setw(12) << naive_res.max_cut
                  << std::setw(12) << hybrid_res.max_cut << std::setw(12) << naive_ms
                  << std::setw(12) << hybrid_ms << std::setw(12) << naive_res.converged_epoch
                  << std::setw(12) << hybrid_res.converged_epoch << "\n";

        if (csv.is_open()) {
            csv << n << "," << naive_res.max_cut << "," << hybrid_res.max_cut << "," << naive_ms
                << "," << hybrid_ms << "," << naive_res.converged_epoch << ","
                << hybrid_res.converged_epoch << "\n";
        }
    }

    return 0;
}
