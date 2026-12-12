#include "gene_gym/metaheuristics/pso.hpp"
#include "gene_gym/metaheuristics/sa.hpp"
#include "gene_gym/utilities/svg.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

double max_dist_sq(const std::vector<std::vector<double>> &points, const std::vector<double> &center) {
    const int dim = static_cast<int>(center.size());
    double worst = 0.0;
    for (const auto &pt : points) {
        double d2 = 0.0;
        for (int j = 0; j < dim; ++j) {
            const double diff = pt[j] - center[j];
            d2 += diff * diff;
        }
        worst = std::max(worst, d2);
    }
    return worst;
}

// Nested ternary search baseline for 3D minimum enclosing ball (exact within eps).
double exact_3d_min_ball(const std::vector<std::vector<double>> &points) {
    constexpr double eps = 1e-4;
    auto eval_z = [&](double a, double b, double c) {
        double ans = 0.0;
        for (const auto &pt : points) {
            const double dx = pt[0] - a;
            const double dy = pt[1] - b;
            const double dz = pt[2] - c;
            ans = std::max(ans, dx * dx + dy * dy + dz * dz);
        }
        return ans;
    };
    auto eval_y = [&](double a, double b) {
        double l = 0.0, r = 1000.0;
        while (r - l >= eps) {
            double rmid = (l + r) * 0.5;
            double lmid = (l + rmid) * 0.5;
            if (eval_z(a, b, lmid) < eval_z(a, b, rmid)) {
                r = rmid;
            } else {
                l = lmid;
            }
        }
        return eval_z(a, b, l);
    };
    auto eval_x = [&](double a) {
        double l = 0.0, r = 1000.0;
        while (r - l >= eps) {
            double rmid = (l + r) * 0.5;
            double lmid = (l + rmid) * 0.5;
            if (eval_y(a, lmid) < eval_y(a, rmid)) {
                r = rmid;
            } else {
                l = lmid;
            }
        }
        return eval_y(a, l);
    };

    double l = 0.0, r = 1000.0;
    while (r - l >= eps) {
        double rmid = (l + r) * 0.5;
        double lmid = (l + rmid) * 0.5;
        if (eval_x(lmid) < eval_x(rmid)) {
            r = rmid;
        } else {
            l = lmid;
        }
    }
    return std::sqrt(eval_x(l));
}

} // namespace

int main(int argc, char **argv) {
    int min_dim = 3;
    int max_dim = 30;
    int num_points = 100;
    std::uint32_t seed = 42;
    std::string csv_path;
    std::string svg_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--min-dim" && i + 1 < argc) {
            min_dim = std::stoi(argv[++i]);
        } else if (arg == "--max-dim" && i + 1 < argc) {
            max_dim = std::stoi(argv[++i]);
        } else if (arg == "--points" && i + 1 < argc) {
            num_points = std::stoi(argv[++i]);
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
        csv << "dim,pso_radius,sa_radius,pso_ms,sa_ms,exact_3d\n";
    }

    gene_gym::svg::SvgXYSeries pso_r_pts{"PSO", {}, "", true};
    gene_gym::svg::SvgXYSeries sa_r_pts{"SA", {}, "", true};
    gene_gym::svg::SvgXYSeries exact_pts{"3D Exact", {}, "", true};
    gene_gym::svg::SvgXYSeries pso_ms_pts{"PSO", {}, "", true};
    gene_gym::svg::SvgXYSeries sa_ms_pts{"SA", {}, "", true};

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> coord_dist(0, 999);

    std::cout << std::left << std::setw(6) << "Dim" << std::setw(14) << "PSO Radius" << std::setw(14)
              << "SA Radius" << std::setw(10) << "PSO(ms)" << std::setw(10) << "SA(ms)"
              << std::setw(14) << "3D Exact" << "\n";
    std::cout << std::string(68, '-') << "\n";

    for (int dim = min_dim; dim <= max_dim; ++dim) {
        std::vector<std::vector<double>> points(num_points, std::vector<double>(dim, 0.0));
        std::vector<double> centroid(dim, 0.0);
        for (int i = 0; i < num_points; ++i) {
            for (int j = 0; j < dim; ++j) {
                points[i][j] = static_cast<double>(coord_dist(rng));
                centroid[j] += points[i][j];
            }
        }
        for (double &c : centroid) {
            c /= static_cast<double>(num_points);
        }

        // Continuous PSO
        auto t1 = std::chrono::steady_clock::now();
        gene_gym::PSOConfig pso_cfg;
        pso_cfg.num_particles = 200;
        pso_cfg.max_epochs = 400;
        pso_cfg.patience = 20;
        pso_cfg.seed = rng();
        auto pso_res = gene_gym::ParticleSwarm::solve_continuous(
            dim,
            0.0,
            1000.0,
            [&](const std::vector<double> &center) {
                return std::sqrt(max_dist_sq(points, center));
            },
            pso_cfg);
        auto t2 = std::chrono::steady_clock::now();
        const auto pso_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();

        // Simulated Annealing (starting from centroid, scale step proportionally to T/T0)
        auto t3 = std::chrono::steady_clock::now();
        gene_gym::SAConfig sa_cfg;
        sa_cfg.initial_temp = 3000.0;
        sa_cfg.min_temp = 1e-4;
        sa_cfg.seed = rng();
        auto sa_res = gene_gym::SimulatedAnnealing::solve<std::vector<double>, double>(
            centroid,
            [&](const std::vector<double> &center) { return max_dist_sq(points, center); },
            [](double a, double b) { return a < b; },
            [&](const std::vector<double> &center, double temp, std::mt19937 &sa_rng) {
                std::vector<double> next = center;
                const double scale = 0.05 * temp;
                std::uniform_real_distribution<double> step_dist(-scale, scale);
                for (double &x : next) {
                    x += step_dist(sa_rng);
                }
                return next;
            },
            gene_gym::cooling::exponential(0.998),
            sa_cfg);
        auto t4 = std::chrono::steady_clock::now();
        const auto sa_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t4 - t3).count();
        const double sa_radius = std::sqrt(sa_res.best_score);

        const double exact_3d = (dim == 3) ? exact_3d_min_ball(points) : -1.0;

        std::cout << std::left << std::setw(6) << dim << std::setw(14) << std::fixed
                  << std::setprecision(3) << pso_res.best_score << std::setw(14) << sa_radius
                  << std::setw(10) << pso_ms << std::setw(10) << sa_ms;
        if (dim == 3) {
            std::cout << std::setw(14) << exact_3d;
        } else {
            std::cout << std::setw(14) << "-";
        }
        std::cout << "\n";

        if (csv.is_open()) {
            csv << dim << "," << pso_res.best_score << "," << sa_radius << "," << pso_ms << ","
                << sa_ms << "," << exact_3d << "\n";
        }
        if (!svg_path.empty()) {
            const double x = static_cast<double>(dim);
            pso_r_pts.points.push_back({x, pso_res.best_score});
            sa_r_pts.points.push_back({x, sa_radius});
            if (dim == 3) {
                exact_pts.points.push_back({x, exact_3d});
            }
            pso_ms_pts.points.push_back({x, static_cast<double>(pso_ms)});
            sa_ms_pts.points.push_back({x, static_cast<double>(sa_ms)});
        }
    }

    if (!svg_path.empty()) {
        std::vector<gene_gym::svg::SvgXYSeries> left_series = {pso_r_pts, sa_r_pts};
        if (!exact_pts.points.empty()) {
            left_series.push_back(exact_pts);
        }
        gene_gym::svg::SvgXYPanel left{"Enclosing Radius vs Dimension", "Dimension", "Radius",
                                       left_series, false, true};
        gene_gym::svg::SvgXYPanel right{"Runtime Scaling", "Dimension", "Runtime (ms)",
                                        {pso_ms_pts, sa_ms_pts}, false, true};
        if (gene_gym::svg::save_svg(
                svg_path,
                gene_gym::svg::render_dual_xy_chart(left, right, "Minimum Enclosing Ball Scaling"))) {
            std::cout << "Saved Min-Ball scaling SVG to " << svg_path << "\n";
        }
    }

    return 0;
}
