#include "gene_gym/metaheuristics/ga.hpp"
#include "gene_gym/metaheuristics/hlns.hpp"
#include "gene_gym/search/moastar.hpp"
#include "gene_gym/utilities/svg.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <queue>
#include <string>
#include <vector>

namespace {

int bfs_distance(const std::vector<std::vector<bool>> &passable,
                 gene_gym::GridCoord src,
                 gene_gym::GridCoord dst) {
    const int rows = static_cast<int>(passable.size());
    const int cols = static_cast<int>(passable[0].size());
    std::vector<std::vector<int>> dist(rows, std::vector<int>(cols, -1));
    std::queue<gene_gym::GridCoord> q;
    dist[src.row][src.col] = 0;
    q.push(src);

    constexpr int kDirs[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    while (!q.empty()) {
        const auto cur = q.front();
        q.pop();
        if (cur == dst) {
            return dist[cur.row][cur.col];
        }
        for (const auto &d : kDirs) {
            const int nr = cur.row + d[0];
            const int nc = cur.col + d[1];
            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && passable[nr][nc] &&
                dist[nr][nc] == -1) {
                dist[nr][nc] = dist[cur.row][cur.col] + 1;
                q.push({nr, nc});
            }
        }
    }
    return 1000000;
}

} // namespace

int main(int argc, char **argv) {
    std::string svg_path;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--svg" && i + 1 < argc) {
            svg_path = argv[++i];
        }
    }
    // 11x11 obstacle grid ('#' = obstacle, '.' = free, 'H' = hazard cell)
    const std::vector<std::string> layout = {
        "....#......",
        ".##.#.##...",
        ".#..H....#.",
        ".#.####..#.",
        "....H..H...",
        "###.#.####.",
        "....#....H.",
        ".#####.###.",
        ".H.........",
        "...###.###.",
        "......H....",
    };

    const int rows = static_cast<int>(layout.size());
    const int cols = static_cast<int>(layout[0].size());
    std::vector<std::vector<bool>> passable(rows, std::vector<bool>(cols, false));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            passable[r][c] = (layout[r][c] != '#');
        }
    }

    const gene_gym::GridCoord start{0, 0};
    const gene_gym::GridCoord goal{10, 10};
    const std::vector<gene_gym::GridCoord> keypoints = {
        {0, 8}, {4, 1}, {2, 6}, {6, 2}, {8, 8}, {10, 1},
    };

    // --- Part 1: Single-objective shortest waypoint tour (Exact MOA* vs Perm-GA vs HLNS) ---
    gene_gym::GridMOAProblem single_prob;
    single_prob.rows = rows;
    single_prob.cols = cols;
    single_prob.start = start;
    single_prob.goal = goal;
    single_prob.passable = passable;
    single_prob.keypoints = keypoints;

    gene_gym::GridMOAConfig single_cfg;
    single_cfg.max_paths_per_group = 1;

    const auto t0 = std::chrono::steady_clock::now();
    const auto exact_res = gene_gym::GridMOAStar::solve(single_prob, single_cfg);
    const auto t1 = std::chrono::steady_clock::now();

    // Build pairwise BFS step matrix: start (0), keypoints (1..K), goal (K+1)
    const int k = static_cast<int>(keypoints.size());
    std::vector<gene_gym::GridCoord> stops;
    stops.push_back(start);
    stops.insert(stops.end(), keypoints.begin(), keypoints.end());
    stops.push_back(goal);
    const int total_stops = static_cast<int>(stops.size());
    std::vector<std::vector<int>> pairwise(total_stops, std::vector<int>(total_stops, 0));
    for (int i = 0; i < total_stops; ++i) {
        for (int j = 0; j < total_stops; ++j) {
            pairwise[i][j] = bfs_distance(passable, stops[i], stops[j]);
        }
    }

    auto eval_order = [&](const std::vector<int> &perm) {
        int cost = 1; // Include start cell to match GridMOAStar unit cell costs
        int cur = 0;
        for (int idx : perm) {
            cost += pairwise[cur][idx + 1];
            cur = idx + 1;
        }
        cost += pairwise[cur][k + 1];
        return cost;
    };

    gene_gym::GAConfig ga_cfg;
    ga_cfg.population_size = 50;
    ga_cfg.max_epochs = 200;
    ga_cfg.patience = 30;
    ga_cfg.seed = 42;

    const auto t2 = std::chrono::steady_clock::now();
    const auto ga_res = gene_gym::GeneticAlgorithm::solve_permutation<int>(
        k, eval_order, [](int a, int b) { return a < b; }, ga_cfg);
    const auto t3 = std::chrono::steady_clock::now();

    gene_gym::HLNSConfig hlns_cfg;
    hlns_cfg.population_size = 50;
    hlns_cfg.max_epochs = 200;
    hlns_cfg.patience = 30;
    hlns_cfg.seed = 42;

    const auto t4 = std::chrono::steady_clock::now();
    const auto hlns_res = gene_gym::TraceGuidedHLNS::solve_permutation<int>(
        k, eval_order, [](int a, int b) { return a < b; }, hlns_cfg);
    const auto t5 = std::chrono::steady_clock::now();

    auto ms = [](auto start_t, auto end_t) {
        return std::chrono::duration<double, std::milli>(end_t - start_t).count();
    };

    std::cout << "=== Part 1: Mandatory-Waypoint Shortest Path (11x11 Grid, " << k << " Keypoints) ===\n";
    std::cout << std::left << std::setw(18) << "Solver" << std::setw(14) << "PathCost"
              << std::setw(14) << "Time(ms)" << "Notes\n";
    std::cout << std::setw(18) << "GridMOAStar"
              << std::setw(14) << (exact_res.solvable ? exact_res.solutions[0].objectives[0] : -1.0)
              << std::setw(14) << std::fixed << std::setprecision(2) << ms(t0, t1)
              << "Exact (reduced " << exact_res.reduced_nodes << " nodes, "
              << exact_res.expansions << " expansions)\n";
    std::cout << std::setw(18) << "Perm-GA" << std::setw(14) << ga_res.best_score
              << std::setw(14) << std::fixed << std::setprecision(2) << ms(t2, t3)
              << "Keypoint order via OX1 + 2-opt/swap\n";
    std::cout << std::setw(18) << "Trace-HLNS" << std::setw(14) << hlns_res.best_score
              << std::setw(14) << std::fixed << std::setprecision(2) << ms(t4, t5)
              << "Permutation GA + trace-guided LNS\n\n";

    // --- Part 2: Multi-Objective Grid Routing (Length, Hazard Cells, Intersections) ---
    gene_gym::GridMOAProblem mo_prob = single_prob;
    mo_prob.cell_costs.assign(rows, std::vector<std::vector<double>>(cols));
    constexpr int kDirs[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (!passable[r][c]) {
                continue;
            }
            int deg = 0;
            for (const auto &d : kDirs) {
                const int nr = r + d[0];
                const int nc = c + d[1];
                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && passable[nr][nc]) {
                    ++deg;
                }
            }
            const double is_hazard = (layout[r][c] == 'H') ? 1.0 : 0.0;
            const double is_junction = (deg >= 3) ? 1.0 : 0.0;
            mo_prob.cell_costs[r][c] = {1.0, is_hazard, is_junction};
        }
    }

    const auto m0 = std::chrono::steady_clock::now();
    const auto mo_res = gene_gym::GridMOAStar::solve(mo_prob, single_cfg);
    const auto m1 = std::chrono::steady_clock::now();

    std::cout << "=== Part 2: Multi-Objective Pareto Front (Length, Hazards, Junctions) ===\n";
    std::cout << "Solved in " << std::fixed << std::setprecision(2) << ms(m0, m1)
              << " ms | Pareto solutions: " << mo_res.solutions.size()
              << " | Expansions: " << mo_res.expansions << "\n";
    for (std::size_t i = 0; i < mo_res.solutions.size(); ++i) {
        const auto &sol = mo_res.solutions[i];
        std::cout << "  #" << (i + 1) << ": length=" << static_cast<int>(sol.objectives[0])
                  << ", hazards=" << static_cast<int>(sol.objectives[1])
                  << ", junctions=" << static_cast<int>(sol.objectives[2])
                  << " (sample path steps=" << sol.paths[0].size() << ")\n";
    }

    if (!svg_path.empty() && !mo_res.solutions.empty()) {
        std::vector<std::vector<bool>> hazards(rows, std::vector<bool>(cols, false));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                hazards[r][c] = (layout[r][c] == 'H');
            }
        }
        std::vector<std::pair<int, int>> kps;
        for (const auto &kp : keypoints) {
            kps.emplace_back(kp.row, kp.col);
        }

        // Showcase up to 4 representative Pareto trade-off paths (shortest, safest, balanced, fewest junctions)
        std::vector<std::size_t> pick_indices;
        auto add_unique = [&](std::size_t idx) {
            if (std::find(pick_indices.begin(), pick_indices.end(), idx) == pick_indices.end()) {
                pick_indices.push_back(idx);
            }
        };
        add_unique(0); // Shortest length
        std::size_t safest = 0, min_junc = 0;
        for (std::size_t i = 0; i < mo_res.solutions.size(); ++i) {
            if (mo_res.solutions[i].objectives[1] < mo_res.solutions[safest].objectives[1]) {
                safest = i;
            }
            if (mo_res.solutions[i].objectives[2] < mo_res.solutions[min_junc].objectives[2]) {
                min_junc = i;
            }
        }
        add_unique(safest);
        add_unique(min_junc);
        if (mo_res.solutions.size() > 2) {
            add_unique(mo_res.solutions.size() / 2);
        }

        std::vector<gene_gym::svg::SvgGridPath> svg_paths;
        for (std::size_t idx : pick_indices) {
            const auto &sol = mo_res.solutions[idx];
            if (sol.paths.empty()) {
                continue;
            }
            gene_gym::svg::SvgGridPath gp;
            gp.label = "len=" + std::to_string(static_cast<int>(sol.objectives[0])) +
                       ", haz=" + std::to_string(static_cast<int>(sol.objectives[1])) +
                       ", junc=" + std::to_string(static_cast<int>(sol.objectives[2]));
            for (const auto &pt : sol.paths[0]) {
                gp.cells.emplace_back(pt.row, pt.col);
            }
            svg_paths.push_back(std::move(gp));
        }

        const std::string content = gene_gym::svg::render_grid_paths(
            rows,
            cols,
            passable,
            {start.row, start.col},
            {goal.row, goal.col},
            kps,
            svg_paths,
            hazards,
            "GridMOAStar Pareto Paths (11x11 Maze, 6 Keypoints)");
        if (gene_gym::svg::save_svg(svg_path, content)) {
            std::cout << "Saved grid routing SVG to " << svg_path << "\n";
        }
    }

    return 0;
}
