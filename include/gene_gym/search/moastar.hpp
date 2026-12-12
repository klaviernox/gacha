#pragma once

#include "../utilities/dsu.hpp"
#include "../utilities/pareto.hpp"
#include "../utilities/validation.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gene_gym {

struct GridCoord {
    int row = 0;
    int col = 0;

    bool operator==(const GridCoord &other) const noexcept {
        return row == other.row && col == other.col;
    }
    bool operator!=(const GridCoord &other) const noexcept { return !(*this == other); }
    bool operator<(const GridCoord &other) const noexcept {
        return std::tie(row, col) < std::tie(other.row, other.col);
    }
};

/**
 * @brief Multi-objective 4-neighbor grid path planning problem with optional mandatory keypoints.
 *
 * When @p cell_costs is empty, every passable cell defaults to unit length cost {1.0}, reducing
 * the problem to shortest-path search (or exact shortest waypoint-visiting tour on grids).
 */
struct GridMOAProblem {
    int rows = 0;
    int cols = 0;
    GridCoord start{0, 0};
    GridCoord goal{0, 0};
    std::vector<std::vector<bool>> passable;
    std::vector<GridCoord> keypoints;
    std::vector<std::vector<std::vector<double>>> cell_costs;
};

struct GridMOAConfig {
    /// Maximum number of paths reconstructed per Pareto objective vector (0 = all simple paths).
    int max_paths_per_group = 0;
    /// Optional cap on A* state expansions (0 = unlimited, guarantees exact Pareto optimality).
    int max_expansions = 0;
};

struct ParetoPathGroup {
    std::vector<double> objectives;
    std::vector<std::vector<GridCoord>> paths;
};

struct GridMOAResult {
    bool solvable = false;
    bool completed = false;
    std::vector<ParetoPathGroup> solutions;
    int reduced_nodes = 0;
    int reduced_edges = 0;
    int expansions = 0;
};

/**
 * @brief Exact Multi-Objective A* (NAMOA*-style) for grids with optional mandatory keypoints.
 *
 * Combines:
 *  1. Tarjan biconnected/bridge reduction to prune unreachable dead-end subgraphs.
 *  2. Degree-2 corridor contraction into a compressed graph of junctions and keypoints.
 *  3. Per-objective backward Dijkstra shortest paths + Kruskal MST lower-bound heuristic
 *     (reusing DisjointSetUnion) over unvisited keypoints.
 *  4. Pareto-front search per (node, visited_keypoints_bitmask) with superset dominance pruning.
 */
class GridMOAStar {
  public:
    static GridMOAResult solve(const GridMOAProblem &problem, const GridMOAConfig &config = {}) {
        detail::require(problem.rows > 0 && problem.cols > 0,
                        "GridMOAStar::solve: grid rows and cols must be > 0");
        detail::require(static_cast<int>(problem.passable.size()) == problem.rows,
                        "GridMOAStar::solve: passable row count mismatch");
        for (int r = 0; r < problem.rows; ++r) {
            detail::require(static_cast<int>(problem.passable[r].size()) == problem.cols,
                            "GridMOAStar::solve: passable column count mismatch");
        }

        const int rows = problem.rows;
        const int cols = problem.cols;
        auto in_bounds = [rows, cols](int r, int c) {
            return r >= 0 && r < rows && c >= 0 && c < cols;
        };

        detail::require(in_bounds(problem.start.row, problem.start.col),
                        "GridMOAStar::solve: start coordinate out of bounds");
        detail::require(in_bounds(problem.goal.row, problem.goal.col),
                        "GridMOAStar::solve: goal coordinate out of bounds");

        if (!problem.passable[problem.start.row][problem.start.col] ||
            !problem.passable[problem.goal.row][problem.goal.col]) {
            return {};
        }

        // Deduplicate mandatory keypoints and exclude start/goal if already present.
        std::vector<GridCoord> key_list;
        std::vector<std::vector<int>> key_matrix(rows, std::vector<int>(cols, -1));
        for (const auto &kp : problem.keypoints) {
            detail::require(in_bounds(kp.row, kp.col),
                            "GridMOAStar::solve: keypoint coordinate out of bounds");
            if (kp == problem.start || kp == problem.goal) {
                continue;
            }
            if (!problem.passable[kp.row][kp.col]) {
                return {};
            }
            if (key_matrix[kp.row][kp.col] == -1) {
                key_matrix[kp.row][kp.col] = static_cast<int>(key_list.size());
                key_list.push_back(kp);
            }
        }
        const int dim_k = static_cast<int>(key_list.size());
        detail::require(dim_k <= 20, "GridMOAStar::solve: at most 20 unique keypoints supported");

        // Extract or synthesize per-cell objective vectors.
        int dim_c = 1;
        std::vector<std::vector<pareto::CostVector>> cost_grid(
            rows, std::vector<pareto::CostVector>(cols));
        if (problem.cell_costs.empty()) {
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    if (problem.passable[r][c]) {
                        cost_grid[r][c] = {1.0};
                    }
                }
            }
        } else {
            detail::require(static_cast<int>(problem.cell_costs.size()) == rows,
                            "GridMOAStar::solve: cell_costs row count mismatch");
            dim_c = static_cast<int>(problem.cell_costs[problem.start.row][problem.start.col].size());
            detail::require(dim_c > 0, "GridMOAStar::solve: objective dimension must be > 0");
            for (int r = 0; r < rows; ++r) {
                detail::require(static_cast<int>(problem.cell_costs[r].size()) == cols,
                                "GridMOAStar::solve: cell_costs column count mismatch");
                for (int c = 0; c < cols; ++c) {
                    if (problem.passable[r][c]) {
                        detail::require(static_cast<int>(problem.cell_costs[r][c].size()) == dim_c,
                                        "GridMOAStar::solve: inconsistent objective vector size");
                        for (double v : problem.cell_costs[r][c]) {
                            detail::require(v >= 0.0,
                                            "GridMOAStar::solve: cell_costs must be non-negative");
                        }
                        cost_grid[r][c] = problem.cell_costs[r][c];
                    }
                }
            }
        }

        // 1. Tarjan dead-end grid reduction: prune branches that neither loop back nor reach goal/keys.
        constexpr int kDirs[4][2] = {{-1, 0}, {0, -1}, {0, 1}, {1, 0}};
        std::vector<std::vector<bool>> retained(rows, std::vector<bool>(cols, false));
        {
            std::vector<std::vector<int>> depth(rows, std::vector<int>(cols, 0));
            std::vector<std::vector<int>> low(rows, std::vector<int>(cols, 0));
            std::vector<std::vector<bool>> flag(rows, std::vector<bool>(cols, false));
            std::vector<std::vector<std::vector<GridCoord>>> children(
                rows, std::vector<std::vector<GridCoord>>(cols));

            std::function<void(int, int, int, int, int)> build_tree =
                [&](int r, int c, int pr, int pc, int d) {
                    depth[r][c] = d;
                    low[r][c] = d;
                    flag[r][c] = ((r == problem.start.row && c == problem.start.col) ||
                                  (r == problem.goal.row && c == problem.goal.col) ||
                                  key_matrix[r][c] != -1);

                    for (const auto &dir : kDirs) {
                        const int nr = r + dir[0];
                        const int nc = c + dir[1];
                        if (!in_bounds(nr, nc) || !problem.passable[nr][nc] ||
                            (nr == pr && nc == pc)) {
                            continue;
                        }
                        if (depth[nr][nc] == 0) {
                            children[r][c].push_back({nr, nc});
                            build_tree(nr, nc, r, c, d + 1);
                            low[r][c] = std::min(low[r][c], low[nr][nc]);
                            if (flag[nr][nc]) {
                                flag[r][c] = true;
                            }
                        } else {
                            low[r][c] = std::min(low[r][c], depth[nr][nc]);
                        }
                    }
                };

            std::function<void(int, int)> trim_tree = [&](int r, int c) {
                retained[r][c] = true;
                for (const auto &next : children[r][c]) {
                    if (low[next.row][next.col] < depth[r][c] || flag[next.row][next.col]) {
                        trim_tree(next.row, next.col);
                    }
                }
            };

            build_tree(problem.start.row, problem.start.col, -1, -1, 1);
            trim_tree(problem.start.row, problem.start.col);
        }

        if (!retained[problem.start.row][problem.start.col] ||
            !retained[problem.goal.row][problem.goal.col]) {
            return {};
        }
        for (const auto &kp : key_list) {
            if (!retained[kp.row][kp.col]) {
                return {};
            }
        }

        // 2. Contract degree-2 corridors into weighted edges between critical nodes.
        std::vector<std::vector<int>> degree(rows, std::vector<int>(cols, 0));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (!retained[r][c]) {
                    continue;
                }
                int deg = 0;
                for (const auto &dir : kDirs) {
                    const int nr = r + dir[0];
                    const int nc = c + dir[1];
                    if (in_bounds(nr, nc) && retained[nr][nc]) {
                        ++deg;
                    }
                }
                degree[r][c] = deg;
            }
        }

        int start_node = -1;
        int goal_node = -1;
        std::vector<int> key_nodes(dim_k, -1);
        std::vector<std::vector<int>> node_matrix(rows, std::vector<int>(cols, -1));
        std::vector<GridCoord> coords;
        std::vector<int> node_keys;
        std::vector<pareto::CostVector> node_costs;

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const bool is_start = (r == problem.start.row && c == problem.start.col);
                const bool is_goal = (r == problem.goal.row && c == problem.goal.col);
                const bool is_key = (key_matrix[r][c] != -1);
                if (is_start || is_goal || is_key || degree[r][c] >= 3) {
                    const int id = static_cast<int>(coords.size());
                    if (is_start) {
                        start_node = id;
                    }
                    if (is_goal) {
                        goal_node = id;
                    }
                    if (is_key) {
                        key_nodes[key_matrix[r][c]] = id;
                    }
                    node_matrix[r][c] = id;
                    coords.push_back({r, c});
                    node_keys.push_back(key_matrix[r][c]);
                    node_costs.push_back(cost_grid[r][c]);
                }
            }
        }

        const int dim_n = static_cast<int>(coords.size());
        struct Edge {
            int prev_node = 0;
            int next_node = 0;
            pareto::CostVector edge_cost;
            std::vector<GridCoord> edge_pass;
        };

        std::vector<Edge> edges;
        std::vector<std::vector<int>> out_edges(dim_n);
        std::vector<std::vector<int>> in_edges(dim_n);

        for (int prev_node = 0; prev_node < dim_n; ++prev_node) {
            const auto [r, c] = coords[prev_node];
            for (const auto &dir : kDirs) {
                const int sr = r + dir[0];
                const int sc = c + dir[1];
                if (!in_bounds(sr, sc) || !retained[sr][sc]) {
                    continue;
                }
                pareto::CostVector edge_cost(dim_c, 0.0);
                std::vector<GridCoord> edge_pass;
                int pr = r;
                int pc = c;
                int cr = sr;
                int cc = sc;

                while (node_matrix[cr][cc] == -1) {
                    for (int obj = 0; obj < dim_c; ++obj) {
                        edge_cost[obj] += cost_grid[cr][cc][obj];
                    }
                    edge_pass.push_back({cr, cc});

                    bool stepped = false;
                    for (const auto &ndir : kDirs) {
                        const int nr = cr + ndir[0];
                        const int nc = cc + ndir[1];
                        if (in_bounds(nr, nc) && retained[nr][nc] && !(nr == pr && nc == pc)) {
                            pr = cr;
                            pc = cc;
                            cr = nr;
                            cc = nc;
                            stepped = true;
                            break;
                        }
                    }
                    assert(stepped);
                    (void)stepped;
                }

                const int next_node = node_matrix[cr][cc];
                const int edge_id = static_cast<int>(edges.size());
                out_edges[prev_node].push_back(edge_id);
                in_edges[next_node].push_back(edge_id);
                edges.push_back({prev_node, next_node, std::move(edge_cost), std::move(edge_pass)});
            }
        }

        // 3. Backward Dijkstra per objective to precompute ideal-point lower bounds.
        constexpr double kInf = std::numeric_limits<double>::infinity();
        auto compute_reverse_ideal = [&](int target_node, int obj) {
            std::vector<double> dist(dim_n, kInf);
            using QueueItem = std::pair<double, int>;
            std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> pq;
            dist[target_node] = 0.0;
            pq.push({0.0, target_node});

            while (!pq.empty()) {
                const auto [d, node] = pq.top();
                pq.pop();
                if (d > dist[node]) {
                    continue;
                }
                for (int edge_id : in_edges[node]) {
                    const int prev_node = edges[edge_id].prev_node;
                    double new_dist = d + edges[edge_id].edge_cost[obj];
                    if (node != target_node) {
                        new_dist += node_costs[node][obj];
                    }
                    if (new_dist < dist[prev_node]) {
                        dist[prev_node] = new_dist;
                        pq.push({new_dist, prev_node});
                    }
                }
            }
            return dist;
        };

        std::vector<std::vector<pareto::CostVector>> ideal_to_keys(
            dim_n, std::vector<pareto::CostVector>(dim_k, pareto::CostVector(dim_c, kInf)));
        for (int obj = 0; obj < dim_c; ++obj) {
            for (int k = 0; k < dim_k; ++k) {
                auto d = compute_reverse_ideal(key_nodes[k], obj);
                for (int u = 0; u < dim_n; ++u) {
                    ideal_to_keys[u][k][obj] = d[u];
                }
            }
        }

        std::vector<pareto::CostVector> ideal_to_goal(dim_n, pareto::CostVector(dim_c, kInf));
        for (int obj = 0; obj < dim_c; ++obj) {
            auto d = compute_reverse_ideal(goal_node, obj);
            for (int u = 0; u < dim_n; ++u) {
                ideal_to_goal[u][obj] = d[u];
            }
        }

        // 4. Admissible lower-bound heuristic via ideal-point shortest paths + Kruskal MST.
        const int full_mask = (1 << dim_k) - 1;
        std::vector<std::unordered_map<int, pareto::CostVector>> heu_mem(dim_n);
        std::unordered_map<int, pareto::CostVector> mst_mem;

        auto heuristic = [&](int node, int status) -> const pareto::CostVector & {
            if (auto it = heu_mem[node].find(status); it != heu_mem[node].end()) {
                return it->second;
            }

            if (status == full_mask) {
                pareto::CostVector lb(dim_c, 0.0);
                if (node != goal_node) {
                    for (int c = 0; c < dim_c; ++c) {
                        lb[c] = ideal_to_goal[node][c] + node_costs[goal_node][c];
                    }
                }
                return heu_mem[node].emplace(status, std::move(lb)).first->second;
            }

            pareto::CostVector lb = node_costs[goal_node];
            std::vector<int> key_ids;
            for (int k = 0; k < dim_k; ++k) {
                if ((status & (1 << k)) == 0) {
                    key_ids.push_back(k);
                    for (int c = 0; c < dim_c; ++c) {
                        lb[c] += node_costs[key_nodes[k]][c];
                    }
                }
            }

            if (key_ids.size() == 1) {
                const int k0 = key_ids[0];
                for (int c = 0; c < dim_c; ++c) {
                    lb[c] += ideal_to_keys[node][k0][c] + ideal_to_goal[key_nodes[k0]][c];
                }
            } else if (key_ids.size() == 2) {
                const int k0 = key_ids[0];
                const int k1 = key_ids[1];
                for (int c = 0; c < dim_c; ++c) {
                    const double dist_a = ideal_to_keys[node][k0][c] +
                                          ideal_to_keys[key_nodes[k0]][k1][c] +
                                          ideal_to_goal[key_nodes[k1]][c];
                    const double dist_b = ideal_to_keys[node][k1][c] +
                                          ideal_to_keys[key_nodes[k1]][k0][c] +
                                          ideal_to_goal[key_nodes[k0]][c];
                    lb[c] += std::min(dist_a, dist_b);
                }
            } else {
                for (int c = 0; c < dim_c; ++c) {
                    double min_from_curr = kInf;
                    double min_to_goal = kInf;
                    for (int k : key_ids) {
                        min_from_curr = std::min(min_from_curr, ideal_to_keys[node][k][c]);
                        min_to_goal = std::min(min_to_goal, ideal_to_goal[key_nodes[k]][c]);
                    }
                    lb[c] += min_from_curr + min_to_goal;
                }

                auto mst_it = mst_mem.find(status);
                if (mst_it == mst_mem.end()) {
                    pareto::CostVector mst_cost(dim_c, 0.0);
                    const int m = static_cast<int>(key_ids.size());
                    for (int c = 0; c < dim_c; ++c) {
                        std::vector<std::tuple<double, int, int>> links;
                        links.reserve(static_cast<std::size_t>(m * (m - 1) / 2));
                        for (int i = 0; i < m; ++i) {
                            for (int j = i + 1; j < m; ++j) {
                                const double w = std::min(
                                    ideal_to_keys[key_nodes[key_ids[i]]][key_ids[j]][c],
                                    ideal_to_keys[key_nodes[key_ids[j]]][key_ids[i]][c]);
                                links.emplace_back(w, i, j);
                            }
                        }
                        std::sort(links.begin(), links.end());

                        DisjointSetUnion dsu(m);
                        double total_weight = 0.0;
                        int added = 0;
                        for (const auto &[w, i, j] : links) {
                            if (added == m - 1) {
                                break;
                            }
                            if (!dsu.same(i, j)) {
                                dsu.merge(i, j);
                                total_weight += w;
                                ++added;
                            }
                        }
                        mst_cost[c] = total_weight;
                    }
                    mst_it = mst_mem.emplace(status, std::move(mst_cost)).first;
                }
                for (int c = 0; c < dim_c; ++c) {
                    lb[c] += mst_it->second[c];
                }
            }

            return heu_mem[node].emplace(status, std::move(lb)).first->second;
        };

        // 5. NAMOA* multi-objective search loop.
        struct Previous {
            int prev_node = 0;
            int prev_status = 0;
            pareto::CostVector prev_cost;
            int edge_id = 0;
        };

        struct NodeEntry {
            pareto::CostVector est;
            std::vector<Previous> previous;
        };

        struct OpenState {
            int node = 0;
            int status = 0;
            pareto::CostVector cost;

            bool operator<(const OpenState &other) const {
                if (node != other.node) {
                    return node < other.node;
                }
                if (status != other.status) {
                    return status < other.status;
                }
                return std::lexicographical_compare(cost.begin(), cost.end(),
                                                    other.cost.begin(), other.cost.end());
            }
        };

        std::vector<std::unordered_map<int, pareto::ParetoMap<NodeEntry>>> tentative(dim_n);
        const pareto::CostVector &start_cost = node_costs[start_node];
        const pareto::CostVector &start_h = heuristic(start_node, 0);
        pareto::CostVector start_est(dim_c);
        for (int c = 0; c < dim_c; ++c) {
            start_est[c] = start_cost[c] + start_h[c];
        }

        tentative[start_node][0].insert_or_assign(start_cost, NodeEntry{start_est, {}});
        auto &goal_front = tentative[goal_node][full_mask];

        std::map<pareto::CostVector, std::set<OpenState>, pareto::LexCostLess> open;
        open[start_est].insert({start_node, 0, start_cost});

        auto remove_from_open = [&](const pareto::CostVector &est_key, const OpenState &st) {
            auto it_open = open.find(est_key);
            if (it_open == open.end()) {
                return;
            }
            it_open->second.erase(st);
            if (it_open->second.empty()) {
                open.erase(it_open);
            }
        };

        int expansions = 0;
        bool completed = true;

        while (!open.empty()) {
            if (config.max_expansions > 0 && expansions >= config.max_expansions) {
                completed = false;
                break;
            }

            auto it_min = open.begin();
            const pareto::CostVector est = it_min->first;
            const OpenState current = *it_min->second.begin();
            if (it_min->second.size() == 1) {
                open.erase(it_min);
            } else {
                it_min->second.erase(it_min->second.begin());
            }

            const int node = current.node;
            const int status = current.status;
            const pareto::CostVector &cost = current.cost;

            if (node == goal_node && status == full_mask) {
                continue;
            }

            if (goal_front.dominates(est)) {
                tentative[node][status].erase(cost);
                continue;
            }

            ++expansions;

            for (int edge_id : out_edges[node]) {
                const int next_node = edges[edge_id].next_node;
                int next_status = status;
                if (node_keys[next_node] != -1) {
                    next_status |= (1 << node_keys[next_node]);
                }

                pareto::CostVector next_cost(dim_c);
                for (int c = 0; c < dim_c; ++c) {
                    next_cost[c] = cost[c] + edges[edge_id].edge_cost[c] + node_costs[next_node][c];
                }

                auto &next_tent = tentative[next_node][next_status];
                if (next_tent.dominates(next_cost)) {
                    continue;
                }

                // Superset status dominance check: a superset of visited keypoints with better cost.
                bool dominated_by_superset = false;
                for (const auto &[cur_status, cur_front] : tentative[next_node]) {
                    if (cur_status != next_status && (cur_status & next_status) == next_status &&
                        cur_front.dominates(next_cost)) {
                        dominated_by_superset = true;
                        break;
                    }
                }
                if (dominated_by_superset) {
                    continue;
                }

                if (auto *existing = next_tent.find(next_cost)) {
                    existing->previous.push_back({node, status, cost, edge_id});
                    continue;
                }

                const pareto::CostVector &next_h = heuristic(next_node, next_status);
                pareto::CostVector next_est(dim_c);
                for (int c = 0; c < dim_c; ++c) {
                    next_est[c] = next_cost[c] + next_h[c];
                }

                next_tent.erase_dominated_by(
                    next_cost, [&](const pareto::CostVector &dom_cost, const NodeEntry &dom_entry) {
                        remove_from_open(dom_entry.est, {next_node, next_status, dom_cost});
                    });

                if (goal_front.dominates(next_est)) {
                    continue;
                }

                open[next_est].insert({next_node, next_status, next_cost});
                next_tent.insert_or_assign(
                    next_cost, NodeEntry{std::move(next_est), {{node, status, cost, edge_id}}});
            }
        }

        // 6. Backtrack predecessors to materialize Pareto-optimal simple grid paths.
        GridMOAResult result;
        result.solvable = !goal_front.empty();
        result.completed = completed;
        result.reduced_nodes = dim_n;
        result.reduced_edges = static_cast<int>(edges.size());
        result.expansions = expansions;

        for (const auto &[goal_cost, _] : goal_front) {
            ParetoPathGroup group;
            group.objectives = goal_cost;

            std::vector<GridCoord> rev_path;
            std::vector<std::unordered_set<int>> visited(dim_n);

            std::function<void(int, int, const pareto::CostVector &)> backtrack =
                [&](int node, int status, const pareto::CostVector &cost) {
                    if (config.max_paths_per_group > 0 &&
                        static_cast<int>(group.paths.size()) >= config.max_paths_per_group) {
                        return;
                    }
                    rev_path.push_back(coords[node]);
                    visited[node].insert(status);

                    const NodeEntry *entry = tentative[node][status].find(cost);
                    if (node == start_node && status == 0) {
                        group.paths.emplace_back(rev_path.rbegin(), rev_path.rend());
                    } else if (entry != nullptr) {
                        const std::size_t saved_size = rev_path.size();
                        for (const auto &prev : entry->previous) {
                            if (config.max_paths_per_group > 0 &&
                                static_cast<int>(group.paths.size()) >= config.max_paths_per_group) {
                                break;
                            }
                            if (visited[prev.prev_node].find(prev.prev_status) ==
                                visited[prev.prev_node].end()) {
                                const auto &edge_pass = edges[prev.edge_id].edge_pass;
                                rev_path.insert(rev_path.end(), edge_pass.rbegin(), edge_pass.rend());
                                backtrack(prev.prev_node, prev.prev_status, prev.prev_cost);
                                rev_path.resize(saved_size);
                            }
                        }
                    }

                    rev_path.pop_back();
                    visited[node].erase(status);
                };

            backtrack(goal_node, full_mask, goal_cost);
            result.solutions.push_back(std::move(group));
        }

        return result;
    }
};

} // namespace gene_gym
