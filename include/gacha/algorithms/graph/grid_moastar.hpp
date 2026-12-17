#pragma once

#include "../../core/pareto.hpp"
#include "../../core/validation.hpp"
#include "../../utilities/dsu.hpp"

#include <algorithm>
#include <cassert>
#include <compare>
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

namespace gacha {

struct GridCoord {
    int row = 0;
    int col = 0;

    auto operator<=>(const GridCoord &other) const noexcept = default;
};

/**
 * @brief Multi-objective 4-neighbor grid path planning problem with optional mandatory keypoints.
 *
 * When @p cell_costs is empty, every passable cell defaults to unit length cost `{1.0}`,
 * reducing the problem to shortest-path search (or exact shortest waypoint-visiting tour).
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
    int max_paths_per_group = 16;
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

namespace detail::moa {

inline constexpr int kDirs[4][2] = {{-1, 0}, {0, -1}, {0, 1}, {1, 0}};
inline constexpr double kInf = std::numeric_limits<double>::infinity();

struct Edge {
    int prev_node = 0;
    int next_node = 0;
    pareto::CostVector edge_cost;
    std::vector<GridCoord> edge_pass;
};

struct ContractedGraph {
    int start_node = -1;
    int goal_node = -1;
    int dim_c = 1;
    int dim_k = 0;
    std::vector<int> key_nodes;
    std::vector<GridCoord> coords;
    std::vector<int> node_keys;
    std::vector<pareto::CostVector> node_costs;
    std::vector<Edge> edges;
    std::vector<std::vector<int>> out_edges;
    std::vector<std::vector<int>> in_edges;
};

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

struct TarjanContext {
    const GridMOAProblem &problem;
    const std::vector<std::vector<int>> &key_matrix;
    std::vector<std::vector<int>> depth;
    std::vector<std::vector<int>> low;
    std::vector<std::vector<bool>> flag;
    std::vector<std::vector<std::vector<GridCoord>>> children;
    std::vector<std::vector<bool>> retained;

    TarjanContext(const GridMOAProblem &p, const std::vector<std::vector<int>> &km)
        : problem(p),
          key_matrix(km),
          depth(p.rows, std::vector<int>(p.cols, 0)),
          low(p.rows, std::vector<int>(p.cols, 0)),
          flag(p.rows, std::vector<bool>(p.cols, false)),
          children(p.rows, std::vector<std::vector<GridCoord>>(p.cols)),
          retained(p.rows, std::vector<bool>(p.cols, false)) {}

    [[nodiscard]] bool in_bounds(int r, int c) const noexcept {
        return r >= 0 && r < problem.rows && c >= 0 && c < problem.cols;
    }

    void build_tree(int start_r, int start_c, int start_pr, int start_pc, int start_d) {
        struct Frame {
            int r;
            int c;
            int pr;
            int pc;
            int dir_idx;
        };

        auto init_node = [&](int r, int c, int d) {
            depth[r][c] = d;
            low[r][c] = d;
            flag[r][c] = ((r == problem.start.row && c == problem.start.col) ||
                          (r == problem.goal.row && c == problem.goal.col) ||
                          key_matrix[r][c] != -1);
        };

        std::vector<Frame> stack;
        init_node(start_r, start_c, start_d);
        stack.push_back({start_r, start_c, start_pr, start_pc, 0});

        while (!stack.empty()) {
            auto &f = stack.back();
            if (f.dir_idx < 4) {
                const auto &dir = kDirs[f.dir_idx++];
                const int nr = f.r + dir[0];
                const int nc = f.c + dir[1];
                if (!in_bounds(nr, nc) || !problem.passable[nr][nc] ||
                    (nr == f.pr && nc == f.pc)) {
                    continue;
                }
                if (depth[nr][nc] == 0) {
                    const int cur_r = f.r;
                    const int cur_c = f.c;
                    const int next_d = depth[cur_r][cur_c] + 1;
                    children[cur_r][cur_c].push_back({nr, nc});
                    init_node(nr, nc, next_d);
                    stack.push_back({nr, nc, cur_r, cur_c, 0});
                } else {
                    low[f.r][f.c] = std::min(low[f.r][f.c], depth[nr][nc]);
                }
            } else {
                const int r = f.r;
                const int c = f.c;
                const int pr = f.pr;
                const int pc = f.pc;
                stack.pop_back();
                if (pr != -1) {
                    low[pr][pc] = std::min(low[pr][pc], low[r][c]);
                    if (flag[r][c]) {
                        flag[pr][pc] = true;
                    }
                }
            }
        }
    }

    void trim_tree(int start_r, int start_c) {
        std::vector<GridCoord> stack;
        stack.push_back({start_r, start_c});
        while (!stack.empty()) {
            const auto cur = stack.back();
            stack.pop_back();
            retained[cur.row][cur.col] = true;
            for (const auto &next : children[cur.row][cur.col]) {
                if (low[next.row][next.col] < depth[cur.row][cur.col] ||
                    flag[next.row][next.col]) {
                    stack.push_back(next);
                }
            }
        }
    }
};

[[nodiscard]] inline std::vector<double> compute_reverse_ideal(const ContractedGraph &g,
                                                               int target_node,
                                                               int obj) {
    const int dim_n = static_cast<int>(g.coords.size());
    std::vector<double> dist(static_cast<std::size_t>(dim_n), kInf);
    using QueueItem = std::pair<double, int>;
    std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> pq;
    dist[static_cast<std::size_t>(target_node)] = 0.0;
    pq.push({0.0, target_node});

    while (!pq.empty()) {
        const auto [d, node] = pq.top();
        pq.pop();
        if (d > dist[static_cast<std::size_t>(node)]) {
            continue;
        }
        for (int edge_id : g.in_edges[static_cast<std::size_t>(node)]) {
            const int prev_node = g.edges[static_cast<std::size_t>(edge_id)].prev_node;
            double new_dist = d + g.edges[static_cast<std::size_t>(edge_id)].edge_cost[obj];
            if (node != target_node) {
                new_dist += g.node_costs[static_cast<std::size_t>(node)][obj];
            }
            if (new_dist < dist[static_cast<std::size_t>(prev_node)]) {
                dist[static_cast<std::size_t>(prev_node)] = new_dist;
                pq.push({new_dist, prev_node});
            }
        }
    }
    return dist;
}

class KeypointMstHeuristic {
  public:
    explicit KeypointMstHeuristic(const ContractedGraph &graph)
        : g_(graph),
          full_mask_((1 << g_.dim_k) - 1),
          ideal_to_keys_(g_.coords.size(),
                         std::vector<pareto::CostVector>(
                             static_cast<std::size_t>(g_.dim_k),
                             pareto::CostVector(static_cast<std::size_t>(g_.dim_c), kInf))),
          ideal_to_goal_(g_.coords.size(),
                         pareto::CostVector(static_cast<std::size_t>(g_.dim_c), kInf)),
          heu_mem_(g_.coords.size()) {
        const std::size_t dim_n = g_.coords.size();
        for (int obj = 0; obj < g_.dim_c; ++obj) {
            for (int k = 0; k < g_.dim_k; ++k) {
                auto d = compute_reverse_ideal(g_, g_.key_nodes[static_cast<std::size_t>(k)], obj);
                for (std::size_t u = 0; u < dim_n; ++u) {
                    ideal_to_keys_[u][static_cast<std::size_t>(k)][static_cast<std::size_t>(obj)] =
                        d[u];
                }
            }
            auto dg = compute_reverse_ideal(g_, g_.goal_node, obj);
            for (std::size_t u = 0; u < dim_n; ++u) {
                ideal_to_goal_[u][static_cast<std::size_t>(obj)] = dg[u];
            }
        }
    }

    const pareto::CostVector &operator()(int node, int status) {
        auto &table = heu_mem_[static_cast<std::size_t>(node)];
        if (auto it = table.find(status); it != table.end()) {
            return it->second;
        }

        if (status == full_mask_) {
            pareto::CostVector lb(static_cast<std::size_t>(g_.dim_c), 0.0);
            if (node != g_.goal_node) {
                for (int c = 0; c < g_.dim_c; ++c) {
                    const std::size_t sc = static_cast<std::size_t>(c);
                    lb[sc] = ideal_to_goal_[static_cast<std::size_t>(node)][sc] +
                             g_.node_costs[static_cast<std::size_t>(g_.goal_node)][sc];
                }
            }
            return table.emplace(status, std::move(lb)).first->second;
        }

        pareto::CostVector lb = g_.node_costs[static_cast<std::size_t>(g_.goal_node)];
        std::vector<int> key_ids;
        for (int k = 0; k < g_.dim_k; ++k) {
            if ((status & (1 << k)) == 0) {
                key_ids.push_back(k);
                const std::size_t kn = static_cast<std::size_t>(g_.key_nodes[static_cast<std::size_t>(k)]);
                for (int c = 0; c < g_.dim_c; ++c) {
                    const std::size_t sc = static_cast<std::size_t>(c);
                    lb[sc] += g_.node_costs[kn][sc];
                }
            }
        }

        if (key_ids.size() == 1) {
            const std::size_t k0 = static_cast<std::size_t>(key_ids[0]);
            const std::size_t kn0 = static_cast<std::size_t>(g_.key_nodes[k0]);
            for (int c = 0; c < g_.dim_c; ++c) {
                const std::size_t sc = static_cast<std::size_t>(c);
                lb[sc] += ideal_to_keys_[static_cast<std::size_t>(node)][k0][sc] +
                          ideal_to_goal_[kn0][sc];
            }
        } else if (key_ids.size() == 2) {
            const std::size_t k0 = static_cast<std::size_t>(key_ids[0]);
            const std::size_t k1 = static_cast<std::size_t>(key_ids[1]);
            const std::size_t kn0 = static_cast<std::size_t>(g_.key_nodes[k0]);
            const std::size_t kn1 = static_cast<std::size_t>(g_.key_nodes[k1]);
            for (int c = 0; c < g_.dim_c; ++c) {
                const std::size_t sc = static_cast<std::size_t>(c);
                const double dist_a = ideal_to_keys_[static_cast<std::size_t>(node)][k0][sc] +
                                      ideal_to_keys_[kn0][k1][sc] + ideal_to_goal_[kn1][sc];
                const double dist_b = ideal_to_keys_[static_cast<std::size_t>(node)][k1][sc] +
                                      ideal_to_keys_[kn1][k0][sc] + ideal_to_goal_[kn0][sc];
                lb[sc] += std::min(dist_a, dist_b);
            }
        } else {
            for (int c = 0; c < g_.dim_c; ++c) {
                const std::size_t sc = static_cast<std::size_t>(c);
                double min_from_curr = kInf;
                double min_to_goal = kInf;
                for (int k : key_ids) {
                    const std::size_t sk = static_cast<std::size_t>(k);
                    const std::size_t kn = static_cast<std::size_t>(g_.key_nodes[sk]);
                    min_from_curr = std::min(
                        min_from_curr, ideal_to_keys_[static_cast<std::size_t>(node)][sk][sc]);
                    min_to_goal = std::min(min_to_goal, ideal_to_goal_[kn][sc]);
                }
                lb[sc] += min_from_curr + min_to_goal;
            }

            auto mst_it = mst_mem_.find(status);
            if (mst_it == mst_mem_.end()) {
                pareto::CostVector mst_cost(static_cast<std::size_t>(g_.dim_c), 0.0);
                const int m = static_cast<int>(key_ids.size());
                for (int c = 0; c < g_.dim_c; ++c) {
                    const std::size_t sc = static_cast<std::size_t>(c);
                    std::vector<std::tuple<double, int, int>> links;
                    links.reserve(static_cast<std::size_t>(m * (m - 1) / 2));
                    for (int i = 0; i < m; ++i) {
                        for (int j = i + 1; j < m; ++j) {
                            const std::size_t ki = static_cast<std::size_t>(key_ids[static_cast<std::size_t>(i)]);
                            const std::size_t kj = static_cast<std::size_t>(key_ids[static_cast<std::size_t>(j)]);
                            const double w = std::min(
                                ideal_to_keys_[static_cast<std::size_t>(g_.key_nodes[ki])][kj][sc],
                                ideal_to_keys_[static_cast<std::size_t>(g_.key_nodes[kj])][ki][sc]);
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
                    mst_cost[sc] = total_weight;
                }
                mst_it = mst_mem_.emplace(status, std::move(mst_cost)).first;
            }
            for (int c = 0; c < g_.dim_c; ++c) {
                lb[static_cast<std::size_t>(c)] += mst_it->second[static_cast<std::size_t>(c)];
            }
        }

        return table.emplace(status, std::move(lb)).first->second;
    }

  private:
    const ContractedGraph &g_;
    int full_mask_;
    std::vector<std::vector<pareto::CostVector>> ideal_to_keys_;
    std::vector<pareto::CostVector> ideal_to_goal_;
    std::vector<std::unordered_map<int, pareto::CostVector>> heu_mem_;
    std::unordered_map<int, pareto::CostVector> mst_mem_;
};

inline void backtrack_paths(const ContractedGraph &g,
                            const std::vector<std::unordered_map<int, pareto::ParetoMap<NodeEntry>>> &tentative,
                            int node,
                            int status,
                            const pareto::CostVector &cost,
                            int max_paths,
                            std::vector<GridCoord> &rev_path,
                            std::vector<std::unordered_set<int>> &visited,
                            ParetoPathGroup &group) {
    if (max_paths > 0 && static_cast<int>(group.paths.size()) >= max_paths) {
        return;
    }
    rev_path.push_back(g.coords[static_cast<std::size_t>(node)]);
    visited[static_cast<std::size_t>(node)].insert(status);

    const auto &status_map = tentative[static_cast<std::size_t>(node)];
    const auto st_it = status_map.find(status);
    const NodeEntry *entry = (st_it != status_map.end()) ? st_it->second.find(cost) : nullptr;
    if (node == g.start_node && status == 0) {
        group.paths.emplace_back(rev_path.rbegin(), rev_path.rend());
    } else if (entry != nullptr) {
        const std::size_t saved_size = rev_path.size();
        for (const auto &prev : entry->previous) {
            if (max_paths > 0 && static_cast<int>(group.paths.size()) >= max_paths) {
                break;
            }
            if (!visited[static_cast<std::size_t>(prev.prev_node)].contains(prev.prev_status)) {
                const auto &edge_pass = g.edges[static_cast<std::size_t>(prev.edge_id)].edge_pass;
                rev_path.insert(rev_path.end(), edge_pass.rbegin(), edge_pass.rend());
                backtrack_paths(g, tentative, prev.prev_node, prev.prev_status, prev.prev_cost,
                                max_paths, rev_path, visited, group);
                rev_path.resize(saved_size);
            }
        }
    }

    rev_path.pop_back();
    visited[static_cast<std::size_t>(node)].erase(status);
}

} // namespace detail::moa

/**
 * @brief Exact Multi-Objective A* (NAMOA*-style) for grids with optional mandatory keypoints.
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
            for (int r = 0; r < rows; ++r) {
                detail::require(static_cast<int>(problem.cell_costs[r].size()) == cols,
                                "GridMOAStar::solve: cell_costs column count mismatch");
            }
            dim_c = static_cast<int>(problem.cell_costs[problem.start.row][problem.start.col].size());
            detail::require(dim_c > 0, "GridMOAStar::solve: objective dimension must be > 0");
            for (int r = 0; r < rows; ++r) {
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

        // 1. Tarjan dead-end grid reduction.
        detail::moa::TarjanContext tarjan(problem, key_matrix);
        tarjan.build_tree(problem.start.row, problem.start.col, -1, -1, 1);
        tarjan.trim_tree(problem.start.row, problem.start.col);

        if (!tarjan.retained[problem.start.row][problem.start.col] ||
            !tarjan.retained[problem.goal.row][problem.goal.col]) {
            return {};
        }
        for (const auto &kp : key_list) {
            if (!tarjan.retained[kp.row][kp.col]) {
                return {};
            }
        }

        // 2. Contract degree-2 corridors into weighted edges between critical nodes.
        detail::moa::ContractedGraph graph =
            contract_corridors(problem, tarjan.retained, key_matrix, cost_grid, dim_c, dim_k);

        // 3 & 4. Precompute backward Dijkstra bounds and Kruskal MST heuristic.
        detail::moa::KeypointMstHeuristic heuristic(graph);

        // 5. NAMOA* multi-objective search.
        const int dim_n = static_cast<int>(graph.coords.size());
        const int full_mask = (1 << dim_k) - 1;

        std::vector<std::unordered_map<int, pareto::ParetoMap<detail::moa::NodeEntry>>> tentative(
            static_cast<std::size_t>(dim_n));
        const pareto::CostVector &start_cost =
            graph.node_costs[static_cast<std::size_t>(graph.start_node)];
        const pareto::CostVector &start_h = heuristic(graph.start_node, 0);
        pareto::CostVector start_est(static_cast<std::size_t>(dim_c));
        for (int c = 0; c < dim_c; ++c) {
            start_est[c] = start_cost[c] + start_h[c];
        }

        tentative[static_cast<std::size_t>(graph.start_node)][0].insert_or_assign(
            start_cost, detail::moa::NodeEntry{start_est, {}});
        auto &goal_front = tentative[static_cast<std::size_t>(graph.goal_node)][full_mask];

        std::map<pareto::CostVector, std::set<detail::moa::OpenState>, pareto::LexCostLess> open;
        open[start_est].insert({graph.start_node, 0, start_cost});

        auto remove_from_open = [&](const pareto::CostVector &est_key,
                                    const detail::moa::OpenState &st) {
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
            const detail::moa::OpenState current = *it_min->second.begin();
            if (it_min->second.size() == 1) {
                open.erase(it_min);
            } else {
                it_min->second.erase(it_min->second.begin());
            }

            const int node = current.node;
            const int status = current.status;
            const pareto::CostVector &cost = current.cost;

            if (node == graph.goal_node && status == full_mask) {
                continue;
            }
            if (goal_front.dominates(est)) {
                tentative[static_cast<std::size_t>(node)][status].erase(cost);
                continue;
            }

            ++expansions;

            for (int edge_id : graph.out_edges[static_cast<std::size_t>(node)]) {
                const auto &edge = graph.edges[static_cast<std::size_t>(edge_id)];
                const int next_node = edge.next_node;
                int next_status = status;
                const int key_id = graph.node_keys[static_cast<std::size_t>(next_node)];
                if (key_id != -1) {
                    next_status |= (1 << key_id);
                }

                pareto::CostVector next_cost(static_cast<std::size_t>(dim_c));
                for (int c = 0; c < dim_c; ++c) {
                    next_cost[c] = cost[c] + edge.edge_cost[c] +
                                   graph.node_costs[static_cast<std::size_t>(next_node)][c];
                }

                auto &next_tent = tentative[static_cast<std::size_t>(next_node)][next_status];
                if (next_tent.dominates(next_cost)) {
                    continue;
                }

                bool dominated_by_superset = false;
                for (const auto &[cur_status, cur_front] :
                     tentative[static_cast<std::size_t>(next_node)]) {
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
                pareto::CostVector next_est(static_cast<std::size_t>(dim_c));
                for (int c = 0; c < dim_c; ++c) {
                    next_est[c] = next_cost[c] + next_h[c];
                }

                next_tent.erase_dominated_by(
                    next_cost,
                    [&](const pareto::CostVector &dom_cost, const detail::moa::NodeEntry &dom_entry) {
                        remove_from_open(dom_entry.est, {next_node, next_status, dom_cost});
                    });

                if (goal_front.dominates(next_est)) {
                    continue;
                }

                open[next_est].insert({next_node, next_status, next_cost});
                next_tent.insert_or_assign(
                    next_cost,
                    detail::moa::NodeEntry{std::move(next_est), {{node, status, cost, edge_id}}});
            }
        }

        // 6. Backtrack predecessors to materialize Pareto-optimal simple grid paths.
        GridMOAResult result;
        result.solvable = !goal_front.empty();
        result.completed = completed;
        result.reduced_nodes = dim_n;
        result.reduced_edges = static_cast<int>(graph.edges.size());
        result.expansions = expansions;

        for (const auto &[goal_cost, _] : goal_front) {
            ParetoPathGroup group;
            group.objectives = goal_cost;
            std::vector<GridCoord> rev_path;
            std::vector<std::unordered_set<int>> visited(static_cast<std::size_t>(dim_n));
            detail::moa::backtrack_paths(graph,
                                         tentative,
                                         graph.goal_node,
                                         full_mask,
                                         goal_cost,
                                         config.max_paths_per_group,
                                         rev_path,
                                         visited,
                                         group);
            result.solutions.push_back(std::move(group));
        }

        return result;
    }

  private:
    static detail::moa::ContractedGraph contract_corridors(
        const GridMOAProblem &problem,
        const std::vector<std::vector<bool>> &retained,
        const std::vector<std::vector<int>> &key_matrix,
        const std::vector<std::vector<pareto::CostVector>> &cost_grid,
        int dim_c,
        int dim_k) {
        const int rows = problem.rows;
        const int cols = problem.cols;
        auto in_bounds = [rows, cols](int r, int c) {
            return r >= 0 && r < rows && c >= 0 && c < cols;
        };

        std::vector<std::vector<int>> degree(rows, std::vector<int>(cols, 0));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (!retained[r][c]) {
                    continue;
                }
                int deg = 0;
                for (const auto &dir : detail::moa::kDirs) {
                    const int nr = r + dir[0];
                    const int nc = c + dir[1];
                    if (in_bounds(nr, nc) && retained[nr][nc]) {
                        ++deg;
                    }
                }
                degree[r][c] = deg;
            }
        }

        detail::moa::ContractedGraph g;
        g.dim_c = dim_c;
        g.dim_k = dim_k;
        g.key_nodes.assign(static_cast<std::size_t>(dim_k), -1);
        std::vector<std::vector<int>> node_matrix(rows, std::vector<int>(cols, -1));

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const bool is_start = (r == problem.start.row && c == problem.start.col);
                const bool is_goal = (r == problem.goal.row && c == problem.goal.col);
                const bool is_key = (key_matrix[r][c] != -1);
                if (is_start || is_goal || is_key || degree[r][c] >= 3) {
                    const int id = static_cast<int>(g.coords.size());
                    if (is_start) {
                        g.start_node = id;
                    }
                    if (is_goal) {
                        g.goal_node = id;
                    }
                    if (is_key) {
                        g.key_nodes[static_cast<std::size_t>(key_matrix[r][c])] = id;
                    }
                    node_matrix[r][c] = id;
                    g.coords.push_back({r, c});
                    g.node_keys.push_back(key_matrix[r][c]);
                    g.node_costs.push_back(cost_grid[r][c]);
                }
            }
        }

        const int dim_n = static_cast<int>(g.coords.size());
        g.out_edges.resize(static_cast<std::size_t>(dim_n));
        g.in_edges.resize(static_cast<std::size_t>(dim_n));

        for (int prev_node = 0; prev_node < dim_n; ++prev_node) {
            const auto [r, c] = g.coords[static_cast<std::size_t>(prev_node)];
            for (const auto &dir : detail::moa::kDirs) {
                const int sr = r + dir[0];
                const int sc = c + dir[1];
                if (!in_bounds(sr, sc) || !retained[sr][sc]) {
                    continue;
                }
                pareto::CostVector edge_cost(static_cast<std::size_t>(dim_c), 0.0);
                std::vector<GridCoord> edge_pass;
                int pr = r;
                int pc = c;
                int cr = sr;
                int cc = sc;

                while (node_matrix[cr][cc] == -1) {
                    for (int obj = 0; obj < dim_c; ++obj) {
                        edge_cost[static_cast<std::size_t>(obj)] +=
                            cost_grid[cr][cc][static_cast<std::size_t>(obj)];
                    }
                    edge_pass.push_back({cr, cc});

                    bool stepped = false;
                    for (const auto &ndir : detail::moa::kDirs) {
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
                const int edge_id = static_cast<int>(g.edges.size());
                g.out_edges[static_cast<std::size_t>(prev_node)].push_back(edge_id);
                g.in_edges[static_cast<std::size_t>(next_node)].push_back(edge_id);
                g.edges.push_back(
                    {prev_node, next_node, std::move(edge_cost), std::move(edge_pass)});
            }
        }

        return g;
    }
};

} // namespace gacha
