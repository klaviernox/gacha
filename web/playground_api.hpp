#pragma once

#include "gacha/gacha.hpp"
#include "mini_json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gacha::web {

using ProgressFn = std::function<void(const std::string &stage, double progress, double best_score)>;

namespace detail {

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

inline web_json::Value err_json(const std::string &msg) {
    web_json::Value res = web_json::Value::object();
    res["ok"] = false;
    res["error"] = msg;
    return res;
}

inline std::vector<double> downsample_history(const std::vector<double> &hist, std::size_t max_len = 250) {
    if (hist.size() <= max_len) {
        return hist;
    }
    std::vector<double> out;
    out.reserve(max_len);
    for (std::size_t i = 0; i < max_len - 1; ++i) {
        const std::size_t idx = (i * (hist.size() - 1)) / (max_len - 1);
        out.push_back(hist[idx]);
    }
    out.push_back(hist.back());
    return out;
}

template <typename T>
std::vector<T> downsample_items(const std::vector<T> &items, std::size_t max_len = 80) {
    if (items.size() <= max_len) {
        return items;
    }
    std::vector<T> out;
    out.reserve(max_len);
    for (std::size_t i = 0; i < max_len - 1; ++i) {
        const std::size_t idx = (i * (items.size() - 1)) / (max_len - 1);
        out.push_back(items[idx]);
    }
    out.push_back(items.back());
    return out;
}

struct ContinuousFrame {
    int step = 0;
    double best_score = 0.0;
    std::vector<double> best_pos;
    std::vector<std::vector<double>> agents;
};

struct TourFrame {
    int step = 0;
    double best_score = 0.0;
    std::vector<int> best_tour;
};

inline std::vector<GridCoord> bfs_path(const std::vector<std::vector<bool>> &passable,
                                       GridCoord src,
                                       GridCoord dst) {
    const int rows = static_cast<int>(passable.size());
    const int cols = rows > 0 ? static_cast<int>(passable[0].size()) : 0;
    auto in_bounds = [&](GridCoord p) {
        return p.row >= 0 && p.row < rows && p.col >= 0 && p.col < cols;
    };
    if (rows == 0 || cols == 0 || !in_bounds(src) || !in_bounds(dst) ||
        !passable[src.row][src.col] || !passable[dst.row][dst.col]) {
        return {};
    }
    std::vector<std::vector<int>> dist(rows, std::vector<int>(cols, -1));
    std::vector<std::vector<GridCoord>> parent(rows, std::vector<GridCoord>(cols, {-1, -1}));
    std::queue<GridCoord> q;
    dist[src.row][src.col] = 0;
    q.push(src);

    constexpr int kDirs[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    while (!q.empty()) {
        const auto cur = q.front();
        q.pop();
        if (cur == dst) {
            std::vector<GridCoord> path;
            for (GridCoord p = dst; p.row != -1; p = parent[p.row][p.col]) {
                path.push_back(p);
                if (p == src) {
                    break;
                }
            }
            std::reverse(path.begin(), path.end());
            return path;
        }
        for (const auto &d : kDirs) {
            const int nr = cur.row + d[0];
            const int nc = cur.col + d[1];
            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && passable[nr][nc] &&
                dist[nr][nc] == -1) {
                dist[nr][nc] = dist[cur.row][cur.col] + 1;
                parent[nr][nc] = cur;
                q.push({nr, nc});
            }
        }
    }
    return {};
}

inline web_json::Value coords_to_json(const std::vector<GridCoord> &coords) {
    web_json::Value arr = web_json::Value::array();
    for (const auto &pt : coords) {
        web_json::Value pair = web_json::Value::array();
        pair.push_back(pt.row);
        pair.push_back(pt.col);
        arr.push_back(std::move(pair));
    }
    return arr;
}

inline double tsp_tour_length(const std::vector<int> &perm,
                              const std::vector<std::vector<double>> &dist) {
    const int n = static_cast<int>(perm.size());
    double total = 0.0;
    for (int i = 0; i < n; ++i) {
        total += dist[perm[i]][perm[(i + 1) % n]];
    }
    return total;
}

struct ContinuousDomainSpec {
    std::string name;
    double low = -5.12;
    double high = 5.12;
    std::function<double(const std::vector<double> &)> fn;
};

inline ContinuousDomainSpec get_continuous_func(const std::string &name) {
    if (name == "sphere") {
        return {"Sphere", -5.12, 5.12, benchmarks::sphere};
    }
    if (name == "rastrigin") {
        return {"Rastrigin", -5.12, 5.12, benchmarks::rastrigin};
    }
    if (name == "rosenbrock") {
        return {"Rosenbrock", -2.5, 2.5, benchmarks::rosenbrock};
    }
    if (name == "ackley") {
        return {"Ackley", -10.0, 10.0, benchmarks::ackley};
    }
    if (name == "griewank") {
        return {"Griewank", -30.0, 30.0, benchmarks::griewank};
    }
    if (name == "schwefel") {
        return {"Schwefel", -500.0, 500.0, benchmarks::schwefel};
    }
    throw std::invalid_argument("Unknown continuous function: " + name);
}

inline void emit_progress(const ProgressFn &cb,
                          const std::string &stage,
                          double progress,
                          double best_score) {
    if (cb) {
        cb(stage, std::max(0.0, std::min(1.0, progress)), best_score);
    }
}

} // namespace detail

inline std::string solve_grid(const std::string &req_str, const ProgressFn &on_progress = {}) {
    try {
        const auto req = web_json::parse(req_str);
        const int rows = req.get("rows").as_int(11);
        const int cols = req.get("cols").as_int(11);
        const auto &grid_arr = req.get("grid").arr_val;
        gacha::detail::require(rows > 1 && cols > 1, "Grid dimensions must be >= 2");
        gacha::detail::require(static_cast<int>(grid_arr.size()) == rows, "Grid row count mismatch");

        std::vector<std::vector<bool>> passable(rows, std::vector<bool>(cols, true));
        std::vector<std::vector<bool>> hazards(rows, std::vector<bool>(cols, false));
        for (int r = 0; r < rows; ++r) {
            const std::string &row_str = grid_arr[r].as_string();
            gacha::detail::require(static_cast<int>(row_str.size()) == cols,
                                      "Grid column count mismatch");
            for (int c = 0; c < cols; ++c) {
                passable[r][c] = (row_str[c] != '#');
                hazards[r][c] = (row_str[c] == 'H');
            }
        }

        const auto &start_arr = req.get("start").arr_val;
        const auto &goal_arr = req.get("goal").arr_val;
        gacha::detail::require(start_arr.size() >= 2 && goal_arr.size() >= 2,
                                  "Start and goal must be [row, col]");
        const GridCoord start{start_arr[0].as_int(0), start_arr[1].as_int(0)};
        const GridCoord goal{goal_arr[0].as_int(rows - 1), goal_arr[1].as_int(cols - 1)};
        auto in_bounds = [&](GridCoord p) {
            return p.row >= 0 && p.row < rows && p.col >= 0 && p.col < cols;
        };
        gacha::detail::require(in_bounds(start) && in_bounds(goal),
                               "Start and goal coordinates out of bounds");

        std::vector<GridCoord> keypoints;
        for (const auto &kp_val : req.get("keypoints").arr_val) {
            if (kp_val.arr_val.size() >= 2) {
                const GridCoord kp{kp_val.arr_val[0].as_int(), kp_val.arr_val[1].as_int()};
                gacha::detail::require(in_bounds(kp), "Keypoint coordinate out of bounds");
                keypoints.push_back(kp);
            }
        }

        const bool multi_obj = req.get("multi_objective").as_bool(true);
        const bool compare_heuristics = req.get("compare_heuristics").as_bool(true);
        const int max_expansions = std::max(0, req.get("max_expansions").as_int(0));
        const int max_paths = std::max(1, req.get("max_paths_per_group").as_int(1));
        const int epochs = std::max(10, req.get("epochs").as_int(150));
        const std::uint32_t seed = req.get("seed").as_u32(42u);

        detail::emit_progress(on_progress, "GridMOAStar", 0.1, 0.0);

        GridMOAProblem prob;
        prob.rows = rows;
        prob.cols = cols;
        prob.start = start;
        prob.goal = goal;
        prob.passable = passable;
        prob.keypoints = keypoints;

        if (multi_obj) {
            prob.cell_costs.assign(rows, std::vector<std::vector<double>>(cols));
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
                    const double h = hazards[r][c] ? 1.0 : 0.0;
                    const double j = (deg >= 3) ? 1.0 : 0.0;
                    prob.cell_costs[r][c] = {1.0, h, j};
                }
            }
        }

        GridMOAConfig cfg;
        cfg.max_paths_per_group = max_paths;
        cfg.max_expansions = max_expansions;

        const auto t0 = std::chrono::steady_clock::now();
        const auto moa_res = GridMOAStar::solve(prob, cfg);
        const double moa_ms = detail::elapsed_ms(t0);

        web_json::Value out = web_json::Value::object();
        out["ok"] = true;
        out["multi_objective"] = multi_obj;
        out["solvable"] = moa_res.solvable;
        out["completed"] = moa_res.completed;
        out["reduced_nodes"] = moa_res.reduced_nodes;
        out["reduced_edges"] = moa_res.reduced_edges;
        out["expansions"] = moa_res.expansions;
        out["time_ms"] = moa_ms;

        web_json::Value sols_json = web_json::Value::array();
        for (const auto &grp : moa_res.solutions) {
            web_json::Value g = web_json::Value::object();
            web_json::Value objs = web_json::Value::array();
            for (double ov : grp.objectives) {
                objs.push_back(ov);
            }
            g["objectives"] = std::move(objs);
            if (!grp.paths.empty()) {
                g["path"] = detail::coords_to_json(grp.paths[0]);
            } else {
                g["path"] = web_json::Value::array();
            }
            sols_json.push_back(std::move(g));
        }
        out["solutions"] = std::move(sols_json);

        if (compare_heuristics && moa_res.solvable) {
            detail::emit_progress(on_progress, "Heuristics (Perm-GA & Trace-HLNS)", 0.55,
                                  moa_res.solutions.empty() ? 0.0
                                                            : moa_res.solutions[0].objectives[0]);
            // Deduplicate keypoints excluding start/goal and unpassable cells
            std::vector<GridCoord> kps;
            for (const auto &kp : keypoints) {
                if (kp == start || kp == goal || !passable[kp.row][kp.col]) {
                    continue;
                }
                if (std::find(kps.begin(), kps.end(), kp) == kps.end()) {
                    kps.push_back(kp);
                }
            }

            std::vector<GridCoord> stops;
            stops.push_back(start);
            stops.insert(stops.end(), kps.begin(), kps.end());
            stops.push_back(goal);
            const int total_stops = static_cast<int>(stops.size());
            std::vector<std::vector<std::vector<GridCoord>>> seg_paths(
                total_stops, std::vector<std::vector<GridCoord>>(total_stops));
            std::vector<std::vector<int>> pairwise(total_stops, std::vector<int>(total_stops, 1000000));
            for (int i = 0; i < total_stops; ++i) {
                for (int j = 0; j < total_stops; ++j) {
                    if (i == j) {
                        pairwise[i][j] = 0;
                    } else {
                        seg_paths[i][j] = detail::bfs_path(passable, stops[i], stops[j]);
                        if (!seg_paths[i][j].empty()) {
                            pairwise[i][j] = static_cast<int>(seg_paths[i][j].size()) - 1;
                        }
                    }
                }
            }

            auto eval_order = [&](const std::vector<int> &perm) {
                int cost = 1;
                int cur = 0;
                for (int idx : perm) {
                    cost += pairwise[cur][idx + 1];
                    cur = idx + 1;
                }
                cost += pairwise[cur][total_stops - 1];
                return cost;
            };

            auto build_full_path = [&](const std::vector<int> &perm) {
                std::vector<GridCoord> full;
                full.push_back(start);
                int cur = 0;
                auto append_seg = [&](int next) {
                    const auto &seg = seg_paths[cur][next];
                    for (std::size_t i = 1; i < seg.size(); ++i) {
                        full.push_back(seg[i]);
                    }
                    cur = next;
                };
                for (int idx : perm) {
                    append_seg(idx + 1);
                }
                append_seg(total_stops - 1);
                return full;
            };

            web_json::Value comp = web_json::Value::array();
            const int k = static_cast<int>(kps.size());
            if (k >= 2) {
                GAConfig ga_cfg;
                ga_cfg.population_size = 50;
                ga_cfg.max_epochs = epochs;
                ga_cfg.patience = std::max(25, epochs / 5);
                ga_cfg.record_history = true;
                ga_cfg.seed = seed;

                const auto ga_t0 = std::chrono::steady_clock::now();
                const auto ga_res =
                    GeneticAlgorithm::solve_permutation(k, eval_order, ga_cfg);
                const double ga_ms = detail::elapsed_ms(ga_t0);

                HLNSConfig hlns_cfg;
                hlns_cfg.population_size = 50;
                hlns_cfg.max_epochs = epochs;
                hlns_cfg.patience = std::max(25, epochs / 5);
                hlns_cfg.record_history = true;
                hlns_cfg.seed = seed + 1;

                const auto hl_t0 = std::chrono::steady_clock::now();
                const auto hl_res =
                    TraceGuidedHLNS::solve_permutation(k, eval_order, hlns_cfg);
                const double hl_ms = detail::elapsed_ms(hl_t0);

                auto push_heur = [&](const std::string &name,
                                     const OptimizationResult<std::vector<int>, int> &res,
                                     double ms_val) {
                    web_json::Value item = web_json::Value::object();
                    item["solver"] = name;
                    item["cost"] = res.best_score;
                    item["time_ms"] = ms_val;
                    item["path"] = detail::coords_to_json(build_full_path(res.best_solution));
                    web_json::Value hist = web_json::Value::array();
                    for (int h : res.history) {
                        hist.push_back(h);
                    }
                    item["history"] = std::move(hist);
                    comp.push_back(std::move(item));
                };
                push_heur("Perm-GA", ga_res, ga_ms);
                push_heur("Trace-HLNS", hl_res, hl_ms);
            } else {
                std::vector<int> trivial_perm;
                if (k == 1) {
                    trivial_perm.push_back(0);
                }
                const auto fp = build_full_path(trivial_perm);
                web_json::Value item = web_json::Value::object();
                item["solver"] = "BFS Shortest";
                item["cost"] = static_cast<int>(fp.size());
                item["time_ms"] = 0.0;
                item["path"] = detail::coords_to_json(fp);
                item["history"] = web_json::Value::array();
                comp.push_back(std::move(item));
            }
            out["comparisons"] = std::move(comp);
        }

        detail::emit_progress(on_progress, "Done", 1.0,
                              moa_res.solutions.empty() ? 0.0 : moa_res.solutions[0].objectives[0]);
        return web_json::dump(out);
    } catch (const std::exception &e) {
        return web_json::dump(detail::err_json(e.what()));
    }
}

inline std::string solve_tsp(const std::string &req_str, const ProgressFn &on_progress = {}) {
    try {
        const auto req = web_json::parse(req_str);
        const auto &cities_arr = req.get("cities").arr_val;
        const int n = static_cast<int>(cities_arr.size());
        gacha::detail::require(n >= 3, "At least 3 cities are required for TSP");

        std::vector<svg::SvgPoint2D> cities;
        cities.reserve(n);
        for (const auto &pt : cities_arr) {
            gacha::detail::require(pt.arr_val.size() >= 2, "Each city must be [x, y]");
            cities.push_back({pt.arr_val[0].as_double(), pt.arr_val[1].as_double()});
        }

        std::vector<std::vector<double>> dist(n, std::vector<double>(n, 0.0));
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                const double dx = cities[i].x - cities[j].x;
                const double dy = cities[i].y - cities[j].y;
                const double d = std::hypot(dx, dy);
                dist[i][j] = d;
                dist[j][i] = d;
            }
        }

        const int epochs = std::max(10, req.get("epochs").as_int(120));
        const int pop_size = std::max(8, req.get("population_size").as_int(40));
        const std::uint32_t seed = req.get("seed").as_u32(42u);

        std::vector<std::string> solvers;
        for (const auto &s : req.get("solvers").arr_val) {
            solvers.push_back(s.as_string());
        }
        if (solvers.empty()) {
            solvers = {"aco", "hlns", "ga", "sa", "tabu"};
        }

        web_json::Value results = web_json::Value::array();
        const int total_solvers = static_cast<int>(solvers.size());

        for (int s_idx = 0; s_idx < total_solvers; ++s_idx) {
            const std::string &key = solvers[s_idx];
            std::vector<detail::TourFrame> frames;
            const int total_steps_est =
                (key == "sa") ? (epochs * 40) : ((key == "alns") ? (epochs * 10) : epochs);
            const int frame_stride = std::max(1, total_steps_est / 75);
            const int notify_stride = std::max(1, total_steps_est / 18);

            auto eval_tour = [&](const std::vector<int> &perm) -> double {
                return detail::tsp_tour_length(perm, dist);
            };
            auto observer = [&](const EpochSnapshot<std::vector<int>, double> &snap) {
                if (snap.epoch == 1 || snap.epoch % frame_stride == 0) {
                    frames.push_back({snap.epoch, snap.best_score, snap.best_solution});
                }
                if (on_progress && (snap.epoch % notify_stride == 0)) {
                    const double local_p = std::min(0.99, static_cast<double>(snap.epoch) /
                                                              static_cast<double>(total_steps_est));
                    const double global_p =
                        (static_cast<double>(s_idx) + local_p) / static_cast<double>(total_solvers);
                    detail::emit_progress(on_progress, key, global_p, snap.best_score);
                }
            };

            OptimizationResult<std::vector<int>, double> res;
            std::string display_name;

            if (key == "aco") {
                display_name = "ACO";
                ACOConfig cfg;
                cfg.population_size = pop_size;
                cfg.max_epochs = epochs;
                cfg.patience = 0;
                cfg.record_history = true;
                cfg.seed = seed;
                const auto eta = AntColony::heuristic_from_costs(dist);
                res = AntColony::solve_permutation(
                    n, eval_tour, concepts::LessComparator{}, cfg, eta, observer);
            } else if (key == "hlns") {
                display_name = "Trace-HLNS";
                HLNSConfig cfg;
                cfg.population_size = pop_size;
                cfg.elite_size = std::max(2, pop_size / 8);
                cfg.max_epochs = epochs;
                cfg.patience = 0;
                cfg.record_history = true;
                cfg.seed = seed + 1;
                res = TraceGuidedHLNS::solve_permutation(
                    n, eval_tour, concepts::LessComparator{}, cfg, observer);
            } else if (key == "ga") {
                display_name = "Perm-GA";
                GAConfig cfg;
                cfg.population_size = pop_size;
                cfg.max_epochs = epochs;
                cfg.patience = 0;
                cfg.record_history = true;
                cfg.seed = seed + 2;
                res = GeneticAlgorithm::solve_permutation(
                    n, eval_tour, concepts::LessComparator{}, cfg, observer);
            } else if (key == "sa") {
                display_name = "SA (2-opt)";
                SAConfig cfg;
                cfg.initial_temp = 120.0;
                cfg.min_temp = 1e-6;
                cfg.max_epochs = epochs * 40;
                cfg.record_history = true;
                cfg.seed = seed + 3;
                const double alpha = std::pow(1e-4, 1.0 / static_cast<double>(cfg.max_epochs));
                res = SimulatedAnnealing::solve_permutation(
                    n, eval_tour, concepts::LessComparator{}, cfg,
                    cooling::exponential(alpha), observer);
            } else if (key == "tabu") {
                display_name = "Tabu Search";
                TabuConfig cfg;
                cfg.max_epochs = epochs;
                cfg.patience = 0;
                cfg.tabu_tenure = std::max(5, n / 2);
                cfg.record_history = true;
                cfg.seed = seed + 4;
                res = TabuSearch::solve_permutation(
                    n, eval_tour, concepts::LessComparator{}, cfg, observer);
            } else if (key == "alns") {
                display_name = "ALNS";
                ALNSConfig cfg;
                cfg.max_epochs = epochs * 10;
                cfg.patience = 0;
                cfg.record_history = true;
                cfg.seed = seed + 5;
                res = ALNS::solve_permutation(
                    n, eval_tour, concepts::LessComparator{}, cfg, observer);
            } else if (key == "ils") {
                display_name = "ILS (2-opt/Or-opt)";
                ILSConfig cfg;
                cfg.max_epochs = epochs;
                cfg.patience = 0;
                cfg.record_history = true;
                cfg.seed = seed + 6;
                res = IteratedLocalSearch::solve_permutation(
                    n, eval_tour, concepts::LessComparator{}, cfg, observer);
            } else {
                throw std::invalid_argument("Unknown TSP solver: " + key);
            }

            const double ms = res.elapsed_ms;
            if (frames.empty() || frames.back().best_tour != res.best_solution) {
                frames.push_back(
                    {std::max(1, res.total_steps), res.best_score, res.best_solution});
            }

            web_json::Value item = web_json::Value::object();
            item["id"] = key;
            item["name"] = display_name;
            item["best_score"] = res.best_score;
            item["converged_step"] = res.converged_step;
            item["total_steps"] = res.total_steps;
            item["eval_count"] = static_cast<int>(res.eval_count);
            item["time_ms"] = ms;

            web_json::Value tour_arr = web_json::Value::array();
            for (int city_idx : res.best_solution) {
                tour_arr.push_back(city_idx);
            }
            item["best_tour"] = std::move(tour_arr);

            web_json::Value hist_arr = web_json::Value::array();
            for (double v : detail::downsample_history(res.history, 240)) {
                hist_arr.push_back(v);
            }
            item["history"] = std::move(hist_arr);

            web_json::Value frames_json = web_json::Value::array();
            for (const auto &fr : detail::downsample_items(frames, 75)) {
                web_json::Value fj = web_json::Value::object();
                fj["step"] = fr.step;
                fj["score"] = fr.best_score;
                web_json::Value t = web_json::Value::array();
                for (int c : fr.best_tour) {
                    t.push_back(c);
                }
                fj["tour"] = std::move(t);
                frames_json.push_back(std::move(fj));
            }
            item["frames"] = std::move(frames_json);
            results.push_back(std::move(item));

            detail::emit_progress(on_progress, display_name,
                                  static_cast<double>(s_idx + 1) / static_cast<double>(total_solvers),
                                  res.best_score);
        }

        web_json::Value out = web_json::Value::object();
        out["ok"] = true;
        out["solvers"] = std::move(results);
        return web_json::dump(out);
    } catch (const std::exception &e) {
        return web_json::dump(detail::err_json(e.what()));
    }
}

inline std::string solve_continuous(const std::string &req_str,
                                    const ProgressFn &on_progress = {}) {
    try {
        const auto req = web_json::parse(req_str);
        const std::string func_name = req.get("func").as_string().empty() ? "rastrigin"
                                                                           : req.get("func").as_string();
        const auto spec = detail::get_continuous_func(func_name);
        const int dim = std::max(2, std::min(30, req.get("dim").as_int(2)));
        const int epochs = std::max(10, req.get("epochs").as_int(150));
        const int pop_size = std::max(8, req.get("population_size").as_int(35));
        const std::string boundary_str =
            req.get("boundary").as_string().empty() ? "clamp" : req.get("boundary").as_string();
        const std::uint32_t seed = req.get("seed").as_u32(42u);

        const ContinuousBounds bounds{
            spec.low, spec.high,
            boundary_str == "reflect" ? BoundaryMode::Reflect : BoundaryMode::Clamp};

        std::vector<std::string> solvers;
        for (const auto &s : req.get("solvers").arr_val) {
            solvers.push_back(s.as_string());
        }
        if (solvers.empty()) {
            solvers = {"pso", "woa", "de_rand1", "de_best1", "ga", "sa"};
        }

        web_json::Value results = web_json::Value::array();
        const int total_solvers = static_cast<int>(solvers.size());

        for (int s_idx = 0; s_idx < total_solvers; ++s_idx) {
            const std::string &key = solvers[s_idx];
            const int total_steps_est = (key == "sa") ? (epochs * 20) : epochs;
            const int frame_stride = std::max(1, total_steps_est / 70);
            const int notify_stride = std::max(1, total_steps_est / 18);

            std::vector<detail::ContinuousFrame> frames;
            auto observer = [&](const EpochSnapshot<std::vector<double>, double> &snap) {
                if (dim == 2 && (snap.epoch == 1 || snap.epoch % frame_stride == 0)) {
                    std::vector<std::vector<double>> agents;
                    agents.reserve(snap.population.size());
                    for (const auto &pt : snap.population) {
                        agents.push_back({pt[0], pt[1]});
                    }
                    frames.push_back({snap.epoch, snap.best_score,
                                      {snap.best_solution[0], snap.best_solution[1]},
                                      std::move(agents)});
                }
                if (on_progress && (snap.epoch % notify_stride == 0)) {
                    const double local_p = std::min(0.99, static_cast<double>(snap.epoch) /
                                                              static_cast<double>(total_steps_est));
                    const double global_p =
                        (static_cast<double>(s_idx) + local_p) / static_cast<double>(total_solvers);
                    detail::emit_progress(on_progress, key, global_p, snap.best_score);
                }
            };

            OptimizationResult<std::vector<double>, double> res;
            std::string display_name;

            if (key == "pso") {
                display_name = "PSO";
                PSOConfig cfg;
                cfg.population_size = pop_size;
                cfg.max_epochs = epochs;
                cfg.patience = 0;
                cfg.record_history = true;
                cfg.seed = seed;
                res = ParticleSwarm::solve_continuous(dim, bounds, spec.fn, cfg, observer);
            } else if (key == "woa") {
                display_name = "WOA";
                WOAConfig cfg;
                cfg.population_size = pop_size;
                cfg.max_epochs = epochs;
                cfg.patience = 0;
                cfg.record_history = true;
                cfg.seed = seed + 1;
                res = WhaleOptimization::solve_continuous(dim, bounds, spec.fn, cfg, observer);
            } else if (key == "de_rand1") {
                display_name = "DE/rand/1";
                DEConfig cfg;
                cfg.population_size = pop_size;
                cfg.max_epochs = epochs;
                cfg.patience = 0;
                cfg.strategy = DEStrategy::Rand1Bin;
                cfg.record_history = true;
                cfg.seed = seed + 2;
                res = DifferentialEvolution::solve_continuous(dim, bounds, spec.fn, cfg, observer);
            } else if (key == "de_best1") {
                display_name = "DE/best/1";
                DEConfig cfg;
                cfg.population_size = pop_size;
                cfg.max_epochs = epochs;
                cfg.patience = 0;
                cfg.strategy = DEStrategy::Best1Bin;
                cfg.record_history = true;
                cfg.seed = seed + 3;
                res = DifferentialEvolution::solve_continuous(dim, bounds, spec.fn, cfg, observer);
            } else if (key == "ga") {
                display_name = "GA (SBX)";
                GAConfig cfg;
                cfg.population_size = pop_size;
                cfg.max_epochs = epochs;
                cfg.patience = 0;
                cfg.record_history = true;
                cfg.seed = seed + 4;
                res = GeneticAlgorithm::solve_continuous(dim, bounds, spec.fn, cfg, observer);
            } else if (key == "sa") {
                display_name = "SA";
                SAConfig cfg;
                cfg.initial_temp = 50.0;
                cfg.min_temp = 1e-8;
                cfg.max_epochs = epochs * 20;
                cfg.step_scale = (spec.high - spec.low) * 0.08;
                cfg.record_history = true;
                cfg.seed = seed + 5;
                res = SimulatedAnnealing::solve_continuous(
                    dim, bounds, spec.fn, cfg, cooling::exponential(0.9985), observer);
            } else if (key == "cmaes") {
                display_name = "CMA-ES";
                CMAESConfig cfg;
                cfg.population_size = pop_size;
                cfg.max_epochs = epochs;
                cfg.patience = 0;
                cfg.record_history = true;
                cfg.seed = seed + 6;
                res = CMAES::solve_continuous(dim, bounds, spec.fn, cfg, observer);
            } else if (key == "lshade") {
                display_name = "L-SHADE";
                LSHADEConfig cfg;
                cfg.population_size = pop_size;
                cfg.min_population_size = 4;
                cfg.max_epochs = epochs;
                cfg.patience = 0;
                cfg.record_history = true;
                cfg.seed = seed + 7;
                res = LSHADE::solve_continuous(dim, bounds, spec.fn, cfg, observer);
            } else {
                throw std::invalid_argument("Unknown continuous solver: " + key);
            }

            const double ms = res.elapsed_ms;

            web_json::Value item = web_json::Value::object();
            item["id"] = key;
            item["name"] = display_name;
            item["best_score"] = res.best_score;
            item["converged_step"] = res.converged_step;
            item["total_steps"] = res.total_steps;
            item["eval_count"] = static_cast<int>(res.eval_count);
            item["time_ms"] = ms;

            web_json::Value sol_arr = web_json::Value::array();
            for (double v : res.best_solution) {
                sol_arr.push_back(v);
            }
            item["best_solution"] = std::move(sol_arr);

            web_json::Value hist_arr = web_json::Value::array();
            for (double v : detail::downsample_history(res.history, 240)) {
                hist_arr.push_back(v);
            }
            item["history"] = std::move(hist_arr);

            if (dim == 2) {
                if (frames.empty() || frames.back().step != res.total_steps) {
                    frames.push_back({res.total_steps, res.best_score,
                                      {res.best_solution[0], res.best_solution[1]},
                                      frames.empty() ? std::vector<std::vector<double>>{}
                                                     : frames.back().agents});
                }
                web_json::Value frames_json = web_json::Value::array();
                for (const auto &fr : detail::downsample_items(frames, 70)) {
                    web_json::Value fj = web_json::Value::object();
                    fj["step"] = fr.step;
                    fj["score"] = fr.best_score;
                    web_json::Value bp = web_json::Value::array();
                    bp.push_back(fr.best_pos[0]);
                    bp.push_back(fr.best_pos[1]);
                    fj["best"] = std::move(bp);
                    web_json::Value agents = web_json::Value::array();
                    for (const auto &a : fr.agents) {
                        web_json::Value xy = web_json::Value::array();
                        xy.push_back(a[0]);
                        xy.push_back(a[1]);
                        agents.push_back(std::move(xy));
                    }
                    fj["agents"] = std::move(agents);
                    frames_json.push_back(std::move(fj));
                }
                item["frames"] = std::move(frames_json);
            }
            results.push_back(std::move(item));

            detail::emit_progress(on_progress, display_name,
                                  static_cast<double>(s_idx + 1) / static_cast<double>(total_solvers),
                                  res.best_score);
        }

        web_json::Value out = web_json::Value::object();
        out["ok"] = true;
        out["func"] = func_name;
        out["func_label"] = spec.name;
        out["low"] = spec.low;
        out["high"] = spec.high;
        out["dim"] = dim;
        out["solvers"] = std::move(results);
        return web_json::dump(out);
    } catch (const std::exception &e) {
        return web_json::dump(detail::err_json(e.what()));
    }
}

inline std::string solve_nsga2(const std::string &req_str, const ProgressFn &on_progress = {}) {
    try {
        const auto req = web_json::parse(req_str);
        const std::string problem = req.get("problem").as_string().empty() ? "zdt3"
                                                                           : req.get("problem").as_string();
        std::vector<std::string> solvers;
        for (const auto &s : req.get("solvers").arr_val) {
            solvers.push_back(s.as_string());
        }
        if (solvers.empty()) {
            const std::string single_solver = req.get("solver").as_string().empty()
                                                  ? "nsga2"
                                                  : req.get("solver").as_string();
            solvers.push_back(single_solver);
        }
        const int dim = std::max(problem == "dtlz2" ? 3 : 2, std::min(30, req.get("dim").as_int(10)));
        const int pop_size = std::max(20, std::min(200, req.get("population_size").as_int(80)));
        const int epochs = std::max(10, std::min(500, req.get("epochs").as_int(200)));
        const std::uint32_t seed = req.get("seed").as_u32(42u);

        const bool is_zdt1 = (problem == "zdt1");
        const bool is_zdt3 = (problem == "zdt3");
        const bool is_dtlz2 = (problem == "dtlz2");
        if (!is_zdt1 && !is_zdt3 && !is_dtlz2) {
            throw std::invalid_argument("Unknown multi-objective problem: " + problem);
        }

        auto eval_problem = [&](const std::vector<double> &x) -> std::vector<double> {
            if (is_zdt1) {
                return benchmarks::zdt1(x);
            }
            if (is_zdt3) {
                return benchmarks::zdt3(x);
            }
            return benchmarks::dtlz2_3d(x);
        };

        std::vector<pareto::CostVector> ref_filtered;
        if (is_zdt1) {
            ref_filtered = benchmarks::zdt1_reference_front(250);
        } else if (is_zdt3) {
            ref_filtered = benchmarks::zdt3_reference_front(400);
        } else {
            ref_filtered = benchmarks::dtlz2_reference_front(3, 10);
        }

        web_json::Value ref_json = web_json::Value::array();
        for (const auto &v : ref_filtered) {
            web_json::Value pt = web_json::Value::array();
            for (double ov : v) {
                pt.push_back(ov);
            }
            ref_json.push_back(std::move(pt));
        }

        const std::vector<double> hv_ref = is_dtlz2 ? std::vector<double>{1.1, 1.1, 1.1}
                                                    : std::vector<double>{1.1, 1.1};
        constexpr double kTenPi = 31.4159265358979323846;

        web_json::Value solver_results = web_json::Value::array();
        const int total_solvers = static_cast<int>(solvers.size());

        std::string first_label = "NSGA-II";
        int first_front_size = 0;
        double first_mean_err = 0.0;
        double first_hv = 0.0;
        double first_igd_plus = 0.0;
        double first_spacing = 0.0;
        double first_ms = 0.0;
        web_json::Value first_front = web_json::Value::array();
        web_json::Value first_frames = web_json::Value::array();

        for (int s_idx = 0; s_idx < total_solvers; ++s_idx) {
            const std::string &solver = solvers[static_cast<std::size_t>(s_idx)];
            std::string solver_label = "NSGA-II";
            if (solver == "moead") {
                solver_label = "MOEA/D";
            } else if (solver == "nsga3") {
                solver_label = "NSGA-III";
            } else if (solver != "nsga2") {
                throw std::invalid_argument("Unknown multi-objective solver: " + solver);
            }

            detail::emit_progress(on_progress, solver_label,
                                  (static_cast<double>(s_idx) + 0.1) /
                                      static_cast<double>(total_solvers),
                                  0.0);

            const auto t0 = std::chrono::steady_clock::now();
            MultiObjectiveResult<std::vector<double>> res;
            if (solver == "nsga2") {
                NSGA2Config cfg;
                cfg.population_size = pop_size;
                cfg.max_epochs = epochs;
                cfg.record_history = true;
                cfg.seed = seed;
                res = NSGA2::solve_continuous(dim, 0.0, 1.0, eval_problem, cfg);
            } else if (solver == "moead") {
                MOEADConfig cfg;
                cfg.population_size = pop_size;
                cfg.neighbor_size = std::max(4, std::min(20, pop_size / 4));
                cfg.method = is_dtlz2 ? DecompositionMethod::PBI
                                      : DecompositionMethod::Tchebycheff;
                cfg.max_epochs = epochs;
                cfg.record_history = true;
                cfg.seed = seed;
                res = MOEAD::solve_continuous(dim, 0.0, 1.0, eval_problem, cfg);
            } else {
                NSGA3Config cfg;
                cfg.population_size = pop_size;
                cfg.max_epochs = epochs;
                cfg.record_history = true;
                cfg.seed = seed;
                res = NSGA3::solve_continuous(dim, 0.0, 1.0, eval_problem, cfg);
            }
            const double ms = detail::elapsed_ms(t0);

            double mean_err = 0.0;
            web_json::Value front_json = web_json::Value::array();
            for (const auto &sol : res.pareto_front) {
                const double f1 = sol.objectives[0];
                const double f2 = sol.objectives[1];
                if (is_dtlz2) {
                    const double f3 = sol.objectives.size() > 2 ? sol.objectives[2] : 0.0;
                    const double r2 = f1 * f1 + f2 * f2 + f3 * f3;
                    mean_err += std::abs(std::sqrt(std::max(0.0, r2)) - 1.0);
                } else {
                    const double true_f2 =
                        is_zdt1 ? (1.0 - std::sqrt(std::max(0.0, f1)))
                                : (1.0 - std::sqrt(std::max(0.0, f1)) - f1 * std::sin(kTenPi * f1));
                    mean_err += std::abs(f2 - true_f2);
                }
                web_json::Value pt = web_json::Value::array();
                for (double ov : sol.objectives) {
                    pt.push_back(ov);
                }
                front_json.push_back(std::move(pt));
            }
            mean_err /= static_cast<double>(std::max<std::size_t>(1, res.pareto_front.size()));

            const auto front_objs = metrics::extract_objectives(res.pareto_front);
            const double hv =
                front_objs.empty() ? 0.0 : metrics::hypervolume(front_objs, hv_ref, 20000, seed);
            const double igd_plus =
                front_objs.empty() ? 0.0 : metrics::igd_plus(front_objs, ref_filtered);
            const double spacing = metrics::spacing(front_objs);

            web_json::Value frames_json = web_json::Value::array();
            const auto &sampled_hist = detail::downsample_items(res.history, 65);
            for (std::size_t i = 0; i < sampled_hist.size(); ++i) {
                web_json::Value fj = web_json::Value::object();
                const int step = sampled_hist.size() > 1
                                     ? static_cast<int>(1 + (i * (res.history.size() - 1)) /
                                                                (sampled_hist.size() - 1))
                                     : 1;
                fj["step"] = step;
                web_json::Value pts = web_json::Value::array();
                for (const auto &v : sampled_hist[i]) {
                    web_json::Value p = web_json::Value::array();
                    for (double ov : v) {
                        p.push_back(ov);
                    }
                    pts.push_back(std::move(p));
                }
                fj["front"] = std::move(pts);
                frames_json.push_back(std::move(fj));
            }

            if (s_idx == 0) {
                first_label = solver_label;
                first_front_size = static_cast<int>(res.pareto_front.size());
                first_mean_err = mean_err;
                first_hv = hv;
                first_igd_plus = igd_plus;
                first_spacing = spacing;
                first_ms = ms;
                first_front = front_json;
                first_frames = frames_json;
            }

            web_json::Value s_item = web_json::Value::object();
            s_item["id"] = solver;
            s_item["name"] = solver_label;
            s_item["front_size"] = static_cast<int>(res.pareto_front.size());
            s_item["mean_error"] = mean_err;
            s_item["hv"] = hv;
            s_item["igd_plus"] = igd_plus;
            s_item["spacing"] = spacing;
            s_item["time_ms"] = ms;
            s_item["front"] = std::move(front_json);
            s_item["frames"] = std::move(frames_json);
            solver_results.push_back(std::move(s_item));

            detail::emit_progress(on_progress, solver_label,
                                  static_cast<double>(s_idx + 1) /
                                      static_cast<double>(total_solvers),
                                  igd_plus);
        }

        web_json::Value out = web_json::Value::object();
        out["ok"] = true;
        out["solver"] = first_label;
        out["problem"] = problem;
        out["dim"] = dim;
        out["front_size"] = first_front_size;
        out["mean_error"] = first_mean_err;
        out["hv"] = first_hv;
        out["igd_plus"] = first_igd_plus;
        out["spacing"] = first_spacing;
        out["time_ms"] = first_ms;
        out["front"] = std::move(first_front);
        out["reference"] = std::move(ref_json);
        out["frames"] = std::move(first_frames);
        out["solvers"] = std::move(solver_results);
        return web_json::dump(out);
    } catch (const std::exception &e) {
        return web_json::dump(detail::err_json(e.what()));
    }
}

inline std::string solve_min_ball(const std::string &req_str, const ProgressFn &on_progress = {}) {
    try {
        const auto req = web_json::parse(req_str);
        const auto &pts_arr = req.get("points").arr_val;
        gacha::detail::require(pts_arr.size() >= 2, "At least 2 points are required for Min-Ball");

        std::vector<svg::SvgPoint2D> points;
        points.reserve(pts_arr.size());
        double min_x = std::numeric_limits<double>::max();
        double max_x = std::numeric_limits<double>::lowest();
        double min_y = std::numeric_limits<double>::max();
        double max_y = std::numeric_limits<double>::lowest();
        for (const auto &p : pts_arr) {
            gacha::detail::require(p.arr_val.size() >= 2, "Each point must be [x, y]");
            const double x = p.arr_val[0].as_double();
            const double y = p.arr_val[1].as_double();
            min_x = std::min(min_x, x);
            max_x = std::max(max_x, x);
            min_y = std::min(min_y, y);
            max_y = std::max(max_y, y);
            points.push_back({x, y});
        }

        const double low = std::min(min_x, min_y) - 5.0;
        const double high = std::max(max_x, max_y) + 5.0;
        const int epochs = std::max(20, req.get("epochs").as_int(180));
        const int pop_size = std::max(10, req.get("population_size").as_int(35));
        const std::uint32_t seed = req.get("seed").as_u32(42u);

        auto eval_radius = [&](const std::vector<double> &center) {
            double max_r2 = 0.0;
            for (const auto &pt : points) {
                const double dx = center[0] - pt.x;
                const double dy = center[1] - pt.y;
                max_r2 = std::max(max_r2, dx * dx + dy * dy);
            }
            return std::sqrt(max_r2);
        };

        auto run_solver = [&](const std::string &id, const std::string &name, double prog_offset) {
            const int total_steps_est = (id == "sa") ? (epochs * 20) : epochs;
            const int frame_stride = std::max(1, total_steps_est / 70);
            std::vector<detail::ContinuousFrame> frames;
            auto observer = [&](const EpochSnapshot<std::vector<double>, double> &snap) {
                if (snap.epoch == 1 || snap.epoch % frame_stride == 0) {
                    frames.push_back({snap.epoch, snap.best_score, snap.best_solution, {}});
                }
            };

            const ContinuousBounds bounds = ContinuousBounds::clamp(low, high);
            OptimizationResult<std::vector<double>, double> res;
            if (id == "pso") {
                PSOConfig cfg;
                cfg.population_size = pop_size;
                cfg.max_epochs = epochs;
                cfg.patience = 0;
                cfg.record_history = true;
                cfg.seed = seed;
                res = ParticleSwarm::solve_continuous(2, bounds, eval_radius, cfg, observer);
            } else {
                SAConfig cfg;
                cfg.initial_temp = 20.0;
                cfg.min_temp = 1e-8;
                cfg.max_epochs = epochs * 20;
                cfg.step_scale = std::max(1.0, (high - low) * 0.06);
                cfg.record_history = true;
                cfg.seed = seed + 1;
                res = SimulatedAnnealing::solve_continuous(
                    2, bounds, eval_radius, cfg, cooling::exponential(0.998), observer);
            }
            const double ms = res.elapsed_ms;
            detail::emit_progress(on_progress, name, prog_offset, res.best_score);

            web_json::Value obj = web_json::Value::object();
            obj["id"] = id;
            obj["name"] = name;
            obj["radius"] = res.best_score;
            obj["center"] = web_json::Value::array();
            obj["center"].push_back(res.best_solution[0]);
            obj["center"].push_back(res.best_solution[1]);
            obj["time_ms"] = ms;

            web_json::Value hist = web_json::Value::array();
            for (double v : detail::downsample_history(res.history, 240)) {
                hist.push_back(v);
            }
            obj["history"] = std::move(hist);

            if (frames.empty() || frames.back().step != res.total_steps) {
                frames.push_back({res.total_steps, res.best_score, res.best_solution, {}});
            }
            web_json::Value fj = web_json::Value::array();
            for (const auto &fr : detail::downsample_items(frames, 70)) {
                web_json::Value item = web_json::Value::object();
                item["step"] = fr.step;
                item["radius"] = fr.best_score;
                item["center"] = web_json::Value::array();
                item["center"].push_back(fr.best_pos[0]);
                item["center"].push_back(fr.best_pos[1]);
                fj.push_back(std::move(item));
            }
            obj["frames"] = std::move(fj);
            return obj;
        };

        web_json::Value solvers = web_json::Value::array();
        solvers.push_back(run_solver("pso", "PSO (Clamp)", 0.5));
        solvers.push_back(run_solver("sa", "SA (Clamp)", 1.0));

        web_json::Value out = web_json::Value::object();
        out["ok"] = true;
        out["solvers"] = std::move(solvers);
        return web_json::dump(out);
    } catch (const std::exception &e) {
        return web_json::dump(detail::err_json(e.what()));
    }
}

inline std::string export_svg(const std::string &req_str) {
    try {
        const auto req = web_json::parse(req_str);
        const std::string kind = req.get("kind").as_string();
        std::string svg_out;

        if (kind == "grid") {
            const int rows = req.get("rows").as_int(11);
            const int cols = req.get("cols").as_int(11);
            const auto &grid_arr = req.get("grid").arr_val;
            gacha::detail::require(rows > 0 && cols > 0, "Grid dimensions must be > 0");
            gacha::detail::require(static_cast<int>(grid_arr.size()) == rows,
                                   "Grid row count mismatch");
            std::vector<std::vector<bool>> passable(rows, std::vector<bool>(cols, true));
            std::vector<std::vector<bool>> hazards(rows, std::vector<bool>(cols, false));
            for (int r = 0; r < rows; ++r) {
                const std::string &row_str = grid_arr[r].as_string();
                gacha::detail::require(static_cast<int>(row_str.size()) == cols,
                                       "Grid column count mismatch");
                for (int c = 0; c < cols; ++c) {
                    passable[r][c] = (row_str[c] != '#');
                    hazards[r][c] = (row_str[c] == 'H');
                }
            }
            const auto &st = req.get("start").arr_val;
            const auto &gl = req.get("goal").arr_val;
            gacha::detail::require(st.size() >= 2 && gl.size() >= 2,
                                   "Start and goal must be [row, col]");
            std::vector<std::pair<int, int>> kps;
            for (const auto &kp : req.get("keypoints").arr_val) {
                gacha::detail::require(kp.arr_val.size() >= 2, "Keypoint must be [row, col]");
                kps.emplace_back(kp.arr_val[0].as_int(), kp.arr_val[1].as_int());
            }
            std::vector<svg::SvgGridPath> paths;
            for (const auto &p : req.get("paths").arr_val) {
                svg::SvgGridPath gp;
                gp.label = p.get("label").as_string();
                gp.color = p.get("color").as_string();
                for (const auto &cell : p.get("cells").arr_val) {
                    gacha::detail::require(cell.arr_val.size() >= 2,
                                           "Path cell must be [row, col]");
                    gp.cells.emplace_back(cell.arr_val[0].as_int(), cell.arr_val[1].as_int());
                }
                paths.push_back(std::move(gp));
            }
            const std::string title = req.get("title").as_string().empty()
                                          ? "Gacha GridMOAStar Export"
                                          : req.get("title").as_string();
            svg_out = svg::render_grid_paths(rows, cols, passable,
                                             {st[0].as_int(), st[1].as_int()},
                                             {gl[0].as_int(), gl[1].as_int()}, kps, paths, hazards,
                                             title);
        } else if (kind == "tsp") {
            std::vector<svg::SvgPoint2D> cities;
            for (const auto &c : req.get("cities").arr_val) {
                gacha::detail::require(c.arr_val.size() >= 2, "City must be [x, y]");
                cities.push_back({c.arr_val[0].as_double(), c.arr_val[1].as_double()});
            }
            std::vector<int> tour;
            for (const auto &idx : req.get("tour").arr_val) {
                tour.push_back(idx.as_int());
            }
            const std::string title = req.get("title").as_string().empty()
                                          ? "Gacha TSP Tour"
                                          : req.get("title").as_string();
            svg_out = svg::render_tsp_tour(cities, tour, title);
        } else if (kind == "convergence") {
            std::vector<svg::SvgSeries> series;
            for (const auto &s : req.get("series").arr_val) {
                svg::SvgSeries item;
                item.label = s.get("label").as_string();
                item.color = s.get("color").as_string();
                for (const auto &v : s.get("values").arr_val) {
                    item.values.push_back(v.as_double());
                }
                series.push_back(std::move(item));
            }
            svg::SvgPlotOptions opts;
            opts.title = req.get("title").as_string().empty() ? "Convergence Comparison"
                                                              : req.get("title").as_string();
            opts.x_label = req.get("x_label").as_string().empty() ? "Epoch"
                                                                  : req.get("x_label").as_string();
            opts.y_label = req.get("y_label").as_string().empty() ? "Best Objective"
                                                                  : req.get("y_label").as_string();
            opts.log_y = req.get("log_y").as_bool(false);
            svg_out = svg::render_convergence(series, opts);
        } else if (kind == "pareto") {
            std::vector<svg::SvgPoint2D> pts;
            std::vector<svg::SvgPoint2D> ref;
            for (const auto &p : req.get("points").arr_val) {
                gacha::detail::require(p.arr_val.size() >= 2, "Pareto point must be [f1, f2]");
                pts.push_back({p.arr_val[0].as_double(), p.arr_val[1].as_double()});
            }
            for (const auto &p : req.get("reference").arr_val) {
                gacha::detail::require(p.arr_val.size() >= 2, "Reference point must be [f1, f2]");
                ref.push_back({p.arr_val[0].as_double(), p.arr_val[1].as_double()});
            }
            svg::SvgPlotOptions opts;
            opts.title = req.get("title").as_string().empty() ? "NSGA-II Pareto Front"
                                                              : req.get("title").as_string();
            opts.x_label = "f1";
            opts.y_label = "f2";
            const std::string solver_label = req.get("solver_label").as_string().empty()
                                                 ? "NSGA-II"
                                                 : req.get("solver_label").as_string();
            svg_out = svg::render_pareto_front(pts, ref, opts, solver_label, "Analytical PF*");
        } else if (kind == "min_ball") {
            std::vector<svg::SvgPoint2D> pts;
            for (const auto &p : req.get("points").arr_val) {
                gacha::detail::require(p.arr_val.size() >= 2, "Point must be [x, y]");
                pts.push_back({p.arr_val[0].as_double(), p.arr_val[1].as_double()});
            }
            const auto &c = req.get("center").arr_val;
            gacha::detail::require(c.size() >= 2, "Center must be [x, y]");
            const double radius = req.get("radius").as_double(1.0);
            const std::string title = req.get("title").as_string().empty()
                                          ? "Minimum Enclosing Ball"
                                          : req.get("title").as_string();
            svg_out = svg::render_enclosing_ball(pts, {c[0].as_double(), c[1].as_double()}, radius,
                                                 title);
        } else {
            throw std::invalid_argument("Unknown SVG export kind: " + kind);
        }

        web_json::Value out = web_json::Value::object();
        out["ok"] = true;
        out["svg"] = std::move(svg_out);
        return web_json::dump(out);
    } catch (const std::exception &e) {
        return web_json::dump(detail::err_json(e.what()));
    }
}

} // namespace gacha::web
