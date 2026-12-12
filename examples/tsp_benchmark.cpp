#include "gene_gym/aco.hpp"
#include "gene_gym/graph_generator.hpp"
#include "gene_gym/sa.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int exact_dp_tsp(const std::vector<std::vector<int>> &dist) {
    const int n = static_cast<int>(dist.size());
    const int inf = std::numeric_limits<int>::max() / 4;
    const int full_mask = (1 << n) - 1;
    std::vector<std::vector<int>> dp(1 << n, std::vector<int>(n, inf));
    dp[1][0] = 0;

    for (int mask = 1; mask <= full_mask; ++mask) {
        for (int u = 0; u < n; ++u) {
            if (((mask >> u) & 1) == 0 || dp[mask][u] >= inf) {
                continue;
            }
            for (int v = 0; v < n; ++v) {
                if ((mask >> v) & 1) {
                    continue;
                }
                const int next_mask = mask | (1 << v);
                dp[next_mask][v] = std::min(dp[next_mask][v], dp[mask][u] + dist[u][v]);
            }
        }
    }

    int ans = inf;
    for (int u = 1; u < n; ++u) {
        ans = std::min(ans, dp[full_mask][u] + dist[u][0]);
    }
    return ans;
}

int tour_length(const std::vector<std::vector<int>> &dist, const std::vector<int> &tour) {
    const int n = static_cast<int>(tour.size());
    int total = 0;
    for (int i = 0; i < n; ++i) {
        total += dist[tour[i]][tour[(i + 1) % n]];
    }
    return total;
}

} // namespace

int main(int argc, char **argv) {
    int min_n = 5;
    int max_n = 16;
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
        csv << "n,dp_opt,greedy,sa_best,aco_best,aco_epoch,sa_ms,aco_ms\n";
    }

    std::mt19937 rng(seed);

    std::cout << std::left << std::setw(6) << "N" << std::setw(10) << "DP(Opt)" << std::setw(10)
              << "Greedy" << std::setw(10) << "SA" << std::setw(10) << "ACO" << std::setw(12)
              << "ACO Epoch" << std::setw(10) << "SA(ms)" << std::setw(10) << "ACO(ms)" << "\n";
    std::cout << std::string(78, '-') << "\n";

    for (int n = min_n; n <= max_n; ++n) {
        auto dist = gene_gym::graph::weighted_complete_graph(n, n, 1000 + n - 1, rng);
        const int dp_opt = (n <= 19) ? exact_dp_tsp(dist) : -1;
        const int greedy_ans = gene_gym::nearest_neighbor_tsp(dist).first;

        // Simulated Annealing on TSP
        auto t1 = std::chrono::steady_clock::now();
        std::vector<int> init_tour(n);
        std::iota(init_tour.begin(), init_tour.end(), 0);
        std::shuffle(init_tour.begin(), init_tour.end(), rng);

        gene_gym::SAConfig sa_cfg;
        sa_cfg.initial_temp = 3000.0;
        sa_cfg.min_temp = 1e-6;
        sa_cfg.seed = rng();

        auto sa_res = gene_gym::SimulatedAnnealing::solve<std::vector<int>, int>(
            init_tour,
            [&](const std::vector<int> &tour) { return tour_length(dist, tour); },
            [](int a, int b) { return a < b; },
            [&](const std::vector<int> &tour, double, std::mt19937 &sa_rng) {
                std::vector<int> next = tour;
                std::uniform_int_distribution<int> idx_dist(0, n - 1);
                int a = idx_dist(sa_rng);
                int b = idx_dist(sa_rng);
                if (a > b) {
                    std::swap(a, b);
                }
                if (a != b) {
                    std::reverse(next.begin() + a, next.begin() + b + 1);
                }
                return next;
            },
            gene_gym::cooling::exponential(0.998),
            sa_cfg);
        auto t2 = std::chrono::steady_clock::now();
        const auto sa_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();

        // Ant Colony Optimization on TSP
        auto t3 = std::chrono::steady_clock::now();
        gene_gym::ACOConfig aco_cfg;
        aco_cfg.ant_count = 40;
        aco_cfg.epochs = 30;
        aco_cfg.seed = rng();
        auto aco_res = gene_gym::AntColonyTSP::solve(dist, aco_cfg);
        auto t4 = std::chrono::steady_clock::now();
        const auto aco_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t4 - t3).count();

        std::cout << std::left << std::setw(6) << n << std::setw(10) << dp_opt << std::setw(10)
                  << greedy_ans << std::setw(10) << sa_res.best_score << std::setw(10)
                  << aco_res.best_length << std::setw(12) << aco_res.converged_epoch << std::setw(10)
                  << sa_ms << std::setw(10) << aco_ms << "\n";

        if (csv.is_open()) {
            csv << n << "," << dp_opt << "," << greedy_ans << "," << sa_res.best_score << ","
                << aco_res.best_length << "," << aco_res.converged_epoch << "," << sa_ms << ","
                << aco_ms << "\n";
        }
    }

    return 0;
}
