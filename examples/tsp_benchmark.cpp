#include "gene_gym/metaheuristics/aco.hpp"
#include "gene_gym/metaheuristics/ga.hpp"
#include "gene_gym/utilities/graph_generator.hpp"
#include "gene_gym/metaheuristics/hlns.hpp"
#include "gene_gym/metaheuristics/sa.hpp"
#include "gene_gym/utilities/svg.hpp"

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
    std::vector<std::vector<int>> dp(static_cast<std::size_t>(1) << n, std::vector<int>(n, inf));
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

int nearest_neighbor_tsp(const std::vector<std::vector<int>> &dist) {
    const int n = static_cast<int>(dist.size());
    std::vector<bool> visited(n, false);
    int cur = 0;
    visited[cur] = true;
    int total_len = 0;
    for (int step = 1; step < n; ++step) {
        int next_city = -1;
        int min_d = std::numeric_limits<int>::max();
        for (int j = 0; j < n; ++j) {
            if (!visited[j] && dist[cur][j] < min_d) {
                min_d = dist[cur][j];
                next_city = j;
            }
        }
        total_len += min_d;
        cur = next_city;
        visited[cur] = true;
    }
    return total_len + dist[cur][0];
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
        csv << "n,dp_opt,greedy,sa_best,aco_best,perm_ga,hlns,sa_ms,aco_ms,ga_ms,hlns_ms\n";
    }

    gene_gym::svg::SvgXYSeries dp_pts{"Exact DP", {}, "", true};
    gene_gym::svg::SvgXYSeries greedy_pts{"Greedy", {}, "", true};
    gene_gym::svg::SvgXYSeries sa_pts{"SA", {}, "", true};
    gene_gym::svg::SvgXYSeries aco_pts{"ACO", {}, "", true};
    gene_gym::svg::SvgXYSeries ga_pts{"Perm-GA", {}, "", true};
    gene_gym::svg::SvgXYSeries hlns_pts{"Trace-HLNS", {}, "", true};
    gene_gym::svg::SvgXYSeries sa_time{"SA", {}, "#059669", true};
    gene_gym::svg::SvgXYSeries aco_time{"ACO", {}, "#d97706", true};
    gene_gym::svg::SvgXYSeries ga_time{"Perm-GA", {}, "#7c3aed", true};
    gene_gym::svg::SvgXYSeries hlns_time{"Trace-HLNS", {}, "#0891b2", true};

    std::mt19937 rng(seed);

    std::cout << std::left << std::setw(5) << "N" << std::setw(9) << "DP(Opt)" << std::setw(9)
              << "Greedy" << std::setw(9) << "SA" << std::setw(9) << "ACO" << std::setw(9)
              << "PermGA" << std::setw(9) << "HLNS" << std::setw(8) << "SA(ms)" << std::setw(8)
              << "ACO(ms)" << std::setw(8) << "GA(ms)" << std::setw(9) << "HLNS(ms)" << "\n";
    std::cout << std::string(92, '-') << "\n";

    for (int n = min_n; n <= max_n; ++n) {
        auto dist = gene_gym::graph::weighted_complete_graph(n, n, 1000 + n - 1, rng);
        const int dp_opt = (n <= 19) ? exact_dp_tsp(dist) : -1;
        const int greedy_ans = nearest_neighbor_tsp(dist);

        auto eval_tour = [&](const std::vector<int> &tour) { return tour_length(dist, tour); };

        // Simulated Annealing on TSP
        auto t1 = std::chrono::steady_clock::now();
        gene_gym::SAConfig sa_cfg;
        sa_cfg.initial_temp = 3000.0;
        sa_cfg.min_temp = 1e-6;
        sa_cfg.seed = rng();
        auto sa_res = gene_gym::SimulatedAnnealing::solve_permutation(
            n, eval_tour, sa_cfg, gene_gym::cooling::exponential(0.998));
        auto t2 = std::chrono::steady_clock::now();
        const auto sa_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();

        // Ant Colony Optimization on TSP
        auto t3 = std::chrono::steady_clock::now();
        gene_gym::ACOConfig aco_cfg;
        aco_cfg.ant_count = 40;
        aco_cfg.max_epochs = 30;
        aco_cfg.seed = rng();
        auto aco_res = gene_gym::AntColony::solve_permutation(
            n, eval_tour, aco_cfg, gene_gym::AntColony::heuristic_from_costs(dist));
        auto t4 = std::chrono::steady_clock::now();
        const auto aco_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t4 - t3).count();

        // Permutation GA on TSP
        auto t5 = std::chrono::steady_clock::now();
        gene_gym::GAConfig ga_cfg;
        ga_cfg.population_size = 50;
        ga_cfg.max_epochs = 200;
        ga_cfg.patience = 25;
        ga_cfg.seed = rng();
        auto ga_res = gene_gym::GeneticAlgorithm::solve_permutation(n, eval_tour, ga_cfg);
        auto t6 = std::chrono::steady_clock::now();
        const auto ga_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t6 - t5).count();

        // Trace-Guided HLNS on TSP
        auto t7 = std::chrono::steady_clock::now();
        gene_gym::HLNSConfig hlns_cfg;
        hlns_cfg.population_size = 50;
        hlns_cfg.max_epochs = 200;
        hlns_cfg.patience = 25;
        hlns_cfg.seed = rng();
        auto hlns_res = gene_gym::TraceGuidedHLNS::solve_permutation(n, eval_tour, hlns_cfg);
        auto t8 = std::chrono::steady_clock::now();
        const auto hlns_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t8 - t7).count();

        std::cout << std::left << std::setw(5) << n << std::setw(9) << dp_opt << std::setw(9)
                  << greedy_ans << std::setw(9) << sa_res.best_score << std::setw(9)
                  << aco_res.best_score << std::setw(9) << ga_res.best_score << std::setw(9)
                  << hlns_res.best_score << std::setw(8) << sa_ms << std::setw(8) << aco_ms
                  << std::setw(8) << ga_ms << std::setw(9) << hlns_ms << "\n";

        if (csv.is_open()) {
            csv << n << "," << dp_opt << "," << greedy_ans << "," << sa_res.best_score << ","
                << aco_res.best_score << "," << ga_res.best_score << "," << hlns_res.best_score
                << "," << sa_ms << "," << aco_ms << "," << ga_ms << "," << hlns_ms << "\n";
        }
        if (!svg_path.empty()) {
            const double x = static_cast<double>(n);
            if (dp_opt >= 0) {
                dp_pts.points.push_back({x, static_cast<double>(dp_opt)});
            }
            greedy_pts.points.push_back({x, static_cast<double>(greedy_ans)});
            sa_pts.points.push_back({x, static_cast<double>(sa_res.best_score)});
            aco_pts.points.push_back({x, static_cast<double>(aco_res.best_score)});
            ga_pts.points.push_back({x, static_cast<double>(ga_res.best_score)});
            hlns_pts.points.push_back({x, static_cast<double>(hlns_res.best_score)});
            sa_time.points.push_back({x, static_cast<double>(sa_ms)});
            aco_time.points.push_back({x, static_cast<double>(aco_ms)});
            ga_time.points.push_back({x, static_cast<double>(ga_ms)});
            hlns_time.points.push_back({x, static_cast<double>(hlns_ms)});
        }
    }

    if (!svg_path.empty()) {
        gene_gym::svg::SvgXYPanel left{"Tour Length vs Cities", "Cities (N)", "Tour Length",
                                       {dp_pts, greedy_pts, sa_pts, aco_pts, ga_pts, hlns_pts},
                                       false, true};
        gene_gym::svg::SvgXYPanel right{"Runtime Scaling", "Cities (N)", "Runtime (ms)",
                                        {sa_time, aco_time, ga_time, hlns_time}, false, true};
        if (gene_gym::svg::save_svg(
                svg_path, gene_gym::svg::render_dual_xy_chart(left, right, "TSP Solver Scaling"))) {
            std::cout << "Saved TSP scaling SVG to " << svg_path << "\n";
        }
    }

    return 0;
}
