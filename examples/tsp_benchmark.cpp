#include "gacha/algorithms/evolutionary/ga.hpp"
#include "gacha/algorithms/hybrids/trace_hlns.hpp"
#include "gacha/algorithms/swarm/aco.hpp"
#include "gacha/algorithms/trajectory/alns.hpp"
#include "gacha/algorithms/trajectory/ils.hpp"
#include "gacha/algorithms/trajectory/sa.hpp"
#include "gacha/benchmarks/graph_generator.hpp"
#include "gacha/utilities/svg.hpp"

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

    gacha::svg::SvgXYSeries dp_pts{"Exact DP", {}, "", true};
    gacha::svg::SvgXYSeries greedy_pts{"Greedy", {}, "", true};
    gacha::svg::SvgXYSeries sa_pts{"SA", {}, "", true};
    gacha::svg::SvgXYSeries aco_pts{"ACO", {}, "", true};
    gacha::svg::SvgXYSeries ga_pts{"Perm-GA", {}, "", true};
    gacha::svg::SvgXYSeries hlns_pts{"Trace-HLNS", {}, "", true};
    gacha::svg::SvgXYSeries alns_pts{"ALNS", {}, "", true};
    gacha::svg::SvgXYSeries ils_pts{"ILS (2-opt/Or-opt)", {}, "", true};
    gacha::svg::SvgXYSeries sa_time{"SA", {}, "#059669", true};
    gacha::svg::SvgXYSeries aco_time{"ACO", {}, "#d97706", true};
    gacha::svg::SvgXYSeries ga_time{"Perm-GA", {}, "#7c3aed", true};
    gacha::svg::SvgXYSeries hlns_time{"Trace-HLNS", {}, "#0891b2", true};
    gacha::svg::SvgXYSeries alns_time{"ALNS", {}, "#dc2626", true};
    gacha::svg::SvgXYSeries ils_time{"ILS (2-opt/Or-opt)", {}, "#db2777", true};

    std::mt19937 rng(seed);

    std::cout << std::left << std::setw(5) << "N" << std::setw(8) << "DP(Opt)" << std::setw(8)
              << "Greedy" << std::setw(8) << "SA" << std::setw(8) << "ACO" << std::setw(8)
              << "GA" << std::setw(8) << "HLNS" << std::setw(8) << "ALNS" << std::setw(8)
              << "ILS" << std::setw(8) << "ILS(ms)" << "\n";
    std::cout << std::string(78, '-') << "\n";

    for (int n = min_n; n <= max_n; ++n) {
        auto dist = gacha::graph::weighted_complete_graph(n, n, 1000 + n - 1, rng);
        const int dp_opt = (n <= 19) ? exact_dp_tsp(dist) : -1;
        const int greedy_ans = nearest_neighbor_tsp(dist);

        auto eval_tour = [&](const std::vector<int> &tour) { return tour_length(dist, tour); };

        // Simulated Annealing on TSP
        auto t1 = std::chrono::steady_clock::now();
        gacha::SAConfig sa_cfg;
        sa_cfg.initial_temp = 3000.0;
        sa_cfg.min_temp = 1e-6;
        sa_cfg.seed = rng();
        auto sa_res = gacha::SimulatedAnnealing::solve_permutation(
            n, eval_tour, sa_cfg, gacha::cooling::exponential(0.998));
        auto t2 = std::chrono::steady_clock::now();
        const auto sa_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();

        // Ant Colony Optimization on TSP
        auto t3 = std::chrono::steady_clock::now();
        gacha::ACOConfig aco_cfg;
        aco_cfg.population_size = 40;
        aco_cfg.max_epochs = 30;
        aco_cfg.seed = rng();
        auto aco_res = gacha::AntColony::solve_permutation(
            n, eval_tour, aco_cfg, gacha::AntColony::heuristic_from_costs(dist));
        auto t4 = std::chrono::steady_clock::now();
        const auto aco_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t4 - t3).count();

        // Permutation GA on TSP
        auto t5 = std::chrono::steady_clock::now();
        gacha::GAConfig ga_cfg;
        ga_cfg.population_size = 50;
        ga_cfg.max_epochs = 200;
        ga_cfg.patience = 25;
        ga_cfg.seed = rng();
        auto ga_res = gacha::GeneticAlgorithm::solve_permutation(n, eval_tour, ga_cfg);
        auto t6 = std::chrono::steady_clock::now();
        const auto ga_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t6 - t5).count();

        // Trace-Guided HLNS on TSP
        auto t7 = std::chrono::steady_clock::now();
        gacha::HLNSConfig hlns_cfg;
        hlns_cfg.population_size = 50;
        hlns_cfg.max_epochs = 200;
        hlns_cfg.patience = 25;
        hlns_cfg.seed = rng();
        auto hlns_res = gacha::TraceGuidedHLNS::solve_permutation(n, eval_tour, hlns_cfg);
        auto t8 = std::chrono::steady_clock::now();
        const auto hlns_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t8 - t7).count();

        gacha::ALNSConfig alns_cfg;
        alns_cfg.max_epochs = 400;
        alns_cfg.patience = 80;
        alns_cfg.seed = rng();
        auto alns_res = gacha::ALNS::solve_permutation(n, eval_tour, alns_cfg);

        gacha::ILSConfig ils_cfg;
        ils_cfg.max_epochs = 30;
        ils_cfg.patience = 10;
        ils_cfg.seed = rng();
        auto ils_res = gacha::IteratedLocalSearch::solve_permutation(n, eval_tour, ils_cfg);

        std::cout << std::left << std::setw(5) << n << std::setw(8) << dp_opt << std::setw(8)
                  << greedy_ans << std::setw(8) << sa_res.best_score << std::setw(8)
                  << aco_res.best_score << std::setw(8) << ga_res.best_score << std::setw(8)
                  << hlns_res.best_score << std::setw(8) << alns_res.best_score << std::setw(8)
                  << ils_res.best_score << std::setw(8) << std::fixed << std::setprecision(2)
                  << ils_res.elapsed_ms << "\n";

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
            alns_pts.points.push_back({x, static_cast<double>(alns_res.best_score)});
            ils_pts.points.push_back({x, static_cast<double>(ils_res.best_score)});
            sa_time.points.push_back({x, static_cast<double>(sa_ms)});
            aco_time.points.push_back({x, static_cast<double>(aco_ms)});
            ga_time.points.push_back({x, static_cast<double>(ga_ms)});
            hlns_time.points.push_back({x, static_cast<double>(hlns_ms)});
            alns_time.points.push_back({x, alns_res.elapsed_ms});
            ils_time.points.push_back({x, ils_res.elapsed_ms});
        }
    }

    if (!svg_path.empty()) {
        gacha::svg::SvgXYPanel left{
            "Tour Length vs Cities",
            "Cities (N)",
            "Tour Length",
            {dp_pts, greedy_pts, sa_pts, aco_pts, ga_pts, hlns_pts, alns_pts, ils_pts},
            false,
            true};
        gacha::svg::SvgXYPanel right{
            "Runtime Scaling",
            "Cities (N)",
            "Runtime (ms)",
            {sa_time, aco_time, ga_time, hlns_time, alns_time, ils_time},
            false,
            true};
        if (gacha::svg::save_svg(
                svg_path, gacha::svg::render_dual_xy_chart(left, right, "TSP Solver Scaling"))) {
            std::cout << "Saved TSP scaling SVG to " << svg_path << "\n";
        }
    }

    return 0;
}
