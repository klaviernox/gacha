#pragma once

#include "validation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace gene_gym::svg {

struct SvgSeries {
    std::string label;
    std::vector<double> values;
    std::string color; // Optional hex color override (e.g., "#2563eb")
};

struct SvgPoint2D {
    double x = 0.0;
    double y = 0.0;
};

struct SvgGridPath {
    std::string label;
    std::vector<std::pair<int, int>> cells;
    std::string color;
};

struct SvgPlotOptions {
    int width = 780;
    int height = 430;
    std::string title;
    std::string x_label = "Epoch";
    std::string y_label = "Objective";
    bool log_y = false;
};

namespace detail {

inline const std::array<const char *, 7> &palette() {
    static const std::array<const char *, 7> kColors = {
        "#2563eb", // blue
        "#dc2626", // red
        "#059669", // emerald
        "#d97706", // amber
        "#7c3aed", // violet
        "#0891b2", // cyan
        "#db2777", // pink
    };
    return kColors;
}

inline std::string pick_color(const std::string &override_color, std::size_t idx) {
    if (!override_color.empty()) {
        return override_color;
    }
    const auto &pal = palette();
    return pal[idx % pal.size()];
}

inline std::string escape_xml(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        switch (c) {
        case '&': out += "&amp;"; break;
        case '<': out += "&lt;"; break;
        case '>': out += "&gt;"; break;
        case '"': out += "&quot;"; break;
        case '\'': out += "&apos;"; break;
        default: out += c; break;
        }
    }
    return out;
}

inline std::string fmt_num(double v, int precision = 2) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << v;
    return oss.str();
}

inline std::string fmt_tick(double v) {
    std::ostringstream oss;
    const double av = std::abs(v);
    if (av == 0.0) {
        oss << "0";
    } else if (av >= 1e4 || av < 1e-2) {
        oss << std::scientific << std::setprecision(1) << v;
    } else if (std::abs(v - std::round(v)) < 1e-9) {
        oss << static_cast<long long>(std::llround(v));
    } else {
        oss << std::fixed << std::setprecision(2) << v;
    }
    return oss.str();
}

inline void write_header(std::ostringstream &out, int width, int height) {
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\""
        << height << "\" viewBox=\"0 0 " << width << " " << height
        << "\" font-family=\"-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif\">\n";
    out << "  <rect x=\"1\" y=\"1\" width=\"" << (width - 2) << "\" height=\"" << (height - 2)
        << "\" rx=\"10\" fill=\"#ffffff\" stroke=\"#e2e8f0\" stroke-width=\"1.5\"/>\n";
}

} // namespace detail

/**
 * @brief Saves an SVG string to @p file_path. Returns true on success.
 */
inline bool save_svg(const std::string &file_path, const std::string &svg_content) {
    std::ofstream ofs(file_path, std::ios::binary);
    if (!ofs) {
        return false;
    }
    ofs << svg_content;
    return static_cast<bool>(ofs);
}

/**
 * @brief Renders multi-algorithm convergence history curves (with optional log10 Y-axis).
 */
inline std::string render_convergence(const std::vector<SvgSeries> &series,
                                      const SvgPlotOptions &opts = {}) {
    gene_gym::detail::require(!series.empty(), "svg::render_convergence: series cannot be empty");
    gene_gym::detail::require(opts.width >= 300 && opts.height >= 200,
                              "svg::render_convergence: invalid canvas dimensions");

    std::size_t max_len = 0;
    double min_pos = std::numeric_limits<double>::max();
    for (const auto &s : series) {
        max_len = std::max(max_len, s.values.size());
        for (double v : s.values) {
            if (v > 0.0) {
                min_pos = std::min(min_pos, v);
            }
        }
    }
    gene_gym::detail::require(max_len > 0, "svg::render_convergence: all series are empty");
    const double log_floor = (min_pos < std::numeric_limits<double>::max())
                                 ? std::max(1e-16, min_pos * 0.2)
                                 : 1e-12;

    auto transform_y = [&](double v) {
        return opts.log_y ? std::log10(std::max(v, log_floor)) : v;
    };

    double y_min = std::numeric_limits<double>::max();
    double y_max = std::numeric_limits<double>::lowest();
    for (const auto &s : series) {
        for (double v : s.values) {
            const double ty = transform_y(v);
            y_min = std::min(y_min, ty);
            y_max = std::max(y_max, ty);
        }
    }
    if (std::abs(y_max - y_min) < 1e-12) {
        y_min -= 1.0;
        y_max += 1.0;
    } else {
        const double pad = 0.06 * (y_max - y_min);
        y_min -= pad;
        y_max += pad;
    }

    const double pad_l = 78.0;
    const double pad_r = 28.0;
    const double pad_t = opts.title.empty() ? 28.0 : 50.0;
    const double pad_b = 54.0;
    const double plot_w = static_cast<double>(opts.width) - pad_l - pad_r;
    const double plot_h = static_cast<double>(opts.height) - pad_t - pad_b;

    auto map_x = [&](std::size_t idx) {
        if (max_len == 1) {
            return pad_l + 0.5 * plot_w;
        }
        return pad_l + (static_cast<double>(idx) / static_cast<double>(max_len - 1)) * plot_w;
    };
    auto map_y = [&](double ty) {
        return pad_t + plot_h - ((ty - y_min) / (y_max - y_min)) * plot_h;
    };

    std::ostringstream out;
    detail::write_header(out, opts.width, opts.height);

    if (!opts.title.empty()) {
        out << "  <text x=\"" << detail::fmt_num(opts.width * 0.5, 1)
            << "\" y=\"30\" text-anchor=\"middle\" font-size=\"16\" font-weight=\"600\" "
               "fill=\"#0f172a\">"
            << detail::escape_xml(opts.title) << "</text>\n";
    }

    out << "  <rect x=\"" << detail::fmt_num(pad_l) << "\" y=\"" << detail::fmt_num(pad_t)
        << "\" width=\"" << detail::fmt_num(plot_w) << "\" height=\"" << detail::fmt_num(plot_h)
        << "\" fill=\"#f8fafc\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\n";

    // Horizontal gridlines and Y ticks
    constexpr int kYTicks = 5;
    for (int t = 0; t <= kYTicks; ++t) {
        const double frac = static_cast<double>(t) / static_cast<double>(kYTicks);
        const double ty = y_min + frac * (y_max - y_min);
        const double py = map_y(ty);
        out << "  <line x1=\"" << detail::fmt_num(pad_l) << "\" y1=\"" << detail::fmt_num(py)
            << "\" x2=\"" << detail::fmt_num(pad_l + plot_w) << "\" y2=\"" << detail::fmt_num(py)
            << "\" stroke=\"#e2e8f0\" stroke-dasharray=\"4,4\" stroke-width=\"1\"/>\n";
        const double label_val = opts.log_y ? std::pow(10.0, ty) : ty;
        out << "  <text x=\"" << detail::fmt_num(pad_l - 8.0) << "\" y=\""
            << detail::fmt_num(py + 4.0)
            << "\" text-anchor=\"end\" font-size=\"11\" fill=\"#475569\">"
            << detail::fmt_tick(label_val) << "</text>\n";
    }

    // Vertical gridlines and X ticks
    constexpr int kXTicks = 5;
    for (int t = 0; t <= kXTicks; ++t) {
        const std::size_t idx =
            static_cast<std::size_t>(std::llround(static_cast<double>(t) / kXTicks *
                                                  static_cast<double>(max_len - 1)));
        const double px = map_x(idx);
        out << "  <line x1=\"" << detail::fmt_num(px) << "\" y1=\"" << detail::fmt_num(pad_t)
            << "\" x2=\"" << detail::fmt_num(px) << "\" y2=\"" << detail::fmt_num(pad_t + plot_h)
            << "\" stroke=\"#e2e8f0\" stroke-dasharray=\"4,4\" stroke-width=\"1\"/>\n";
        out << "  <text x=\"" << detail::fmt_num(px) << "\" y=\""
            << detail::fmt_num(pad_t + plot_h + 18.0)
            << "\" text-anchor=\"middle\" font-size=\"11\" fill=\"#475569\">" << (idx + 1)
            << "</text>\n";
    }

    // Series polylines (downsample dense histories cleanly to keep SVG compact)
    for (std::size_t s_idx = 0; s_idx < series.size(); ++s_idx) {
        const auto &s = series[s_idx];
        if (s.values.empty()) {
            continue;
        }
        const std::string color = detail::pick_color(s.color, s_idx);
        const std::size_t step = std::max<std::size_t>(1, s.values.size() / 250);
        out << "  <polyline fill=\"none\" stroke=\"" << color << "\" stroke-width=\"2.2\" "
            << "stroke-linejoin=\"round\" stroke-linecap=\"round\" points=\"";
        for (std::size_t i = 0; i < s.values.size(); i += step) {
            out << detail::fmt_num(map_x(i), 1) << ","
                << detail::fmt_num(map_y(transform_y(s.values[i])), 1) << " ";
        }
        if ((s.values.size() - 1) % step != 0) {
            const std::size_t last = s.values.size() - 1;
            out << detail::fmt_num(map_x(last), 1) << ","
                << detail::fmt_num(map_y(transform_y(s.values[last])), 1);
        }
        out << "\"/>\n";
    }

    // Axis labels
    out << "  <text x=\"" << detail::fmt_num(pad_l + 0.5 * plot_w) << "\" y=\""
        << detail::fmt_num(opts.height - 14.0)
        << "\" text-anchor=\"middle\" font-size=\"12\" font-weight=\"500\" fill=\"#334155\">"
        << detail::escape_xml(opts.x_label) << "</text>\n";
    out << "  <text x=\"18\" y=\"" << detail::fmt_num(pad_t + 0.5 * plot_h)
        << "\" text-anchor=\"middle\" font-size=\"12\" font-weight=\"500\" fill=\"#334155\" "
        << "transform=\"rotate(-90 18 " << detail::fmt_num(pad_t + 0.5 * plot_h) << ")\">"
        << detail::escape_xml(opts.y_label + (opts.log_y ? " (log10)" : "")) << "</text>\n";

    // Legend box (top-right inside plot)
    const double leg_w = 152.0;
    const double leg_h = 14.0 + 20.0 * static_cast<double>(series.size());
    const double leg_x = pad_l + plot_w - leg_w - 10.0;
    const double leg_y = pad_t + 10.0;
    out << "  <rect x=\"" << detail::fmt_num(leg_x) << "\" y=\"" << detail::fmt_num(leg_y)
        << "\" width=\"" << detail::fmt_num(leg_w) << "\" height=\"" << detail::fmt_num(leg_h)
        << "\" rx=\"6\" fill=\"#ffffff\" fill-opacity=\"0.92\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\n";
    for (std::size_t s_idx = 0; s_idx < series.size(); ++s_idx) {
        const double row_y = leg_y + 18.0 + 20.0 * static_cast<double>(s_idx);
        const std::string color = detail::pick_color(series[s_idx].color, s_idx);
        out << "  <line x1=\"" << detail::fmt_num(leg_x + 10.0) << "\" y1=\""
            << detail::fmt_num(row_y - 4.0) << "\" x2=\"" << detail::fmt_num(leg_x + 28.0)
            << "\" y2=\"" << detail::fmt_num(row_y - 4.0) << "\" stroke=\"" << color
            << "\" stroke-width=\"2.5\"/>\n";
        out << "  <text x=\"" << detail::fmt_num(leg_x + 35.0) << "\" y=\""
            << detail::fmt_num(row_y) << "\" font-size=\"11\" fill=\"#1e293b\">"
            << detail::escape_xml(series[s_idx].label) << "</text>\n";
    }

    out << "</svg>\n";
    return out.str();
}

/**
 * @brief Renders a 2D Pareto front scatter plot with an optional analytical reference curve.
 */
inline std::string render_pareto_front(const std::vector<SvgPoint2D> &points,
                                       const std::vector<SvgPoint2D> &reference_curve = {},
                                       const SvgPlotOptions &opts = {},
                                       const std::string &points_label = "Approximated Front",
                                       const std::string &ref_label = "Analytical PF*") {
    gene_gym::detail::require(!points.empty(),
                              "svg::render_pareto_front: points cannot be empty");
    gene_gym::detail::require(opts.width >= 300 && opts.height >= 200,
                              "svg::render_pareto_front: invalid canvas dimensions");

    double x_min = std::numeric_limits<double>::max();
    double x_max = std::numeric_limits<double>::lowest();
    double y_min = std::numeric_limits<double>::max();
    double y_max = std::numeric_limits<double>::lowest();

    auto expand = [&](const std::vector<SvgPoint2D> &pts) {
        for (const auto &p : pts) {
            x_min = std::min(x_min, p.x);
            x_max = std::max(x_max, p.x);
            y_min = std::min(y_min, p.y);
            y_max = std::max(y_max, p.y);
        }
    };
    expand(points);
    expand(reference_curve);

    auto pad_range = [](double &lo, double &hi) {
        if (std::abs(hi - lo) < 1e-12) {
            lo -= 1.0;
            hi += 1.0;
        } else {
            const double pad = 0.08 * (hi - lo);
            lo -= pad;
            hi += pad;
        }
    };
    pad_range(x_min, x_max);
    pad_range(y_min, y_max);

    const double pad_l = 72.0;
    const double pad_r = 28.0;
    const double pad_t = opts.title.empty() ? 28.0 : 50.0;
    const double pad_b = 54.0;
    const double plot_w = static_cast<double>(opts.width) - pad_l - pad_r;
    const double plot_h = static_cast<double>(opts.height) - pad_t - pad_b;

    auto map_x = [&](double x) { return pad_l + ((x - x_min) / (x_max - x_min)) * plot_w; };
    auto map_y = [&](double y) { return pad_t + plot_h - ((y - y_min) / (y_max - y_min)) * plot_h; };

    std::ostringstream out;
    detail::write_header(out, opts.width, opts.height);

    if (!opts.title.empty()) {
        out << "  <text x=\"" << detail::fmt_num(opts.width * 0.5, 1)
            << "\" y=\"30\" text-anchor=\"middle\" font-size=\"16\" font-weight=\"600\" "
               "fill=\"#0f172a\">"
            << detail::escape_xml(opts.title) << "</text>\n";
    }

    out << "  <rect x=\"" << detail::fmt_num(pad_l) << "\" y=\"" << detail::fmt_num(pad_t)
        << "\" width=\"" << detail::fmt_num(plot_w) << "\" height=\"" << detail::fmt_num(plot_h)
        << "\" fill=\"#f8fafc\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\n";

    constexpr int kTicks = 5;
    for (int t = 0; t <= kTicks; ++t) {
        const double frac = static_cast<double>(t) / static_cast<double>(kTicks);
        const double vx = x_min + frac * (x_max - x_min);
        const double vy = y_min + frac * (y_max - y_min);
        const double px = map_x(vx);
        const double py = map_y(vy);

        out << "  <line x1=\"" << detail::fmt_num(pad_l) << "\" y1=\"" << detail::fmt_num(py)
            << "\" x2=\"" << detail::fmt_num(pad_l + plot_w) << "\" y2=\"" << detail::fmt_num(py)
            << "\" stroke=\"#e2e8f0\" stroke-dasharray=\"4,4\"/>\n";
        out << "  <text x=\"" << detail::fmt_num(pad_l - 8.0) << "\" y=\""
            << detail::fmt_num(py + 4.0)
            << "\" text-anchor=\"end\" font-size=\"11\" fill=\"#475569\">"
            << detail::fmt_tick(vy) << "</text>\n";

        out << "  <line x1=\"" << detail::fmt_num(px) << "\" y1=\"" << detail::fmt_num(pad_t)
            << "\" x2=\"" << detail::fmt_num(px) << "\" y2=\"" << detail::fmt_num(pad_t + plot_h)
            << "\" stroke=\"#e2e8f0\" stroke-dasharray=\"4,4\"/>\n";
        out << "  <text x=\"" << detail::fmt_num(px) << "\" y=\""
            << detail::fmt_num(pad_t + plot_h + 18.0)
            << "\" text-anchor=\"middle\" font-size=\"11\" fill=\"#475569\">"
            << detail::fmt_tick(vx) << "</text>\n";
    }

    for (const auto &p : reference_curve) {
        out << "  <circle cx=\"" << detail::fmt_num(map_x(p.x), 1) << "\" cy=\""
            << detail::fmt_num(map_y(p.y), 1) << "\" r=\"2.0\" fill=\"#94a3b8\"/>\n";
    }
    for (const auto &p : points) {
        out << "  <circle cx=\"" << detail::fmt_num(map_x(p.x), 1) << "\" cy=\""
            << detail::fmt_num(map_y(p.y), 1)
            << "\" r=\"4.2\" fill=\"#2563eb\" stroke=\"#ffffff\" stroke-width=\"1\"/>\n";
    }

    out << "  <text x=\"" << detail::fmt_num(pad_l + 0.5 * plot_w) << "\" y=\""
        << detail::fmt_num(opts.height - 14.0)
        << "\" text-anchor=\"middle\" font-size=\"12\" font-weight=\"500\" fill=\"#334155\">"
        << detail::escape_xml(opts.x_label) << "</text>\n";
    out << "  <text x=\"18\" y=\"" << detail::fmt_num(pad_t + 0.5 * plot_h)
        << "\" text-anchor=\"middle\" font-size=\"12\" font-weight=\"500\" fill=\"#334155\" "
        << "transform=\"rotate(-90 18 " << detail::fmt_num(pad_t + 0.5 * plot_h) << ")\">"
        << detail::escape_xml(opts.y_label) << "</text>\n";

    const int leg_rows = reference_curve.empty() ? 1 : 2;
    const double leg_w = 165.0;
    const double leg_h = 14.0 + 20.0 * static_cast<double>(leg_rows);
    const double leg_x = pad_l + plot_w - leg_w - 10.0;
    const double leg_y = pad_t + 10.0;
    out << "  <rect x=\"" << detail::fmt_num(leg_x) << "\" y=\"" << detail::fmt_num(leg_y)
        << "\" width=\"" << detail::fmt_num(leg_w) << "\" height=\"" << detail::fmt_num(leg_h)
        << "\" rx=\"6\" fill=\"#ffffff\" fill-opacity=\"0.92\" stroke=\"#cbd5e1\"/>\n";
    out << "  <circle cx=\"" << detail::fmt_num(leg_x + 16.0) << "\" cy=\""
        << detail::fmt_num(leg_y + 15.0) << "\" r=\"4\" fill=\"#2563eb\"/>\n";
    out << "  <text x=\"" << detail::fmt_num(leg_x + 28.0) << "\" y=\""
        << detail::fmt_num(leg_y + 19.0) << "\" font-size=\"11\" fill=\"#1e293b\">"
        << detail::escape_xml(points_label) << "</text>\n";
    if (!reference_curve.empty()) {
        out << "  <circle cx=\"" << detail::fmt_num(leg_x + 16.0) << "\" cy=\""
            << detail::fmt_num(leg_y + 35.0) << "\" r=\"2.5\" fill=\"#94a3b8\"/>\n";
        out << "  <text x=\"" << detail::fmt_num(leg_x + 28.0) << "\" y=\""
            << detail::fmt_num(leg_y + 39.0) << "\" font-size=\"11\" fill=\"#1e293b\">"
            << detail::escape_xml(ref_label) << "</text>\n";
    }

    out << "</svg>\n";
    return out.str();
}

/**
 * @brief Renders an obstacle grid with start/goal, mandatory keypoints, hazards, and overlaid paths.
 */
inline std::string render_grid_paths(int rows,
                                     int cols,
                                     const std::vector<std::vector<bool>> &passable,
                                     std::pair<int, int> start,
                                     std::pair<int, int> goal,
                                     const std::vector<std::pair<int, int>> &keypoints,
                                     const std::vector<SvgGridPath> &paths,
                                     const std::vector<std::vector<bool>> &hazards = {},
                                     const std::string &title = "Multi-Objective Grid Routing") {
    gene_gym::detail::require(rows > 0 && cols > 0 && static_cast<int>(passable.size()) == rows,
                              "svg::render_grid_paths: invalid grid dimensions");

    const double cell = 36.0;
    const double pad_l = 24.0;
    const double pad_t = title.empty() ? 24.0 : 48.0;
    const double grid_w = static_cast<double>(cols) * cell;
    const double grid_h = static_cast<double>(rows) * cell;
    const double leg_w = 245.0;
    const int total_w = static_cast<int>(pad_l + grid_w + 24.0 + leg_w + 20.0);
    const double min_leg_h = 130.0 + 22.0 * static_cast<double>(paths.size());
    const int total_h =
        static_cast<int>(pad_t + std::max(grid_h, min_leg_h) + 24.0);

    std::ostringstream out;
    detail::write_header(out, total_w, total_h);

    if (!title.empty()) {
        out << "  <text x=\"" << detail::fmt_num(total_w * 0.5, 1)
            << "\" y=\"29\" text-anchor=\"middle\" font-size=\"16\" font-weight=\"600\" "
               "fill=\"#0f172a\">"
            << detail::escape_xml(title) << "</text>\n";
    }

    // Grid cells
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const double x = pad_l + static_cast<double>(c) * cell;
            const double y = pad_t + static_cast<double>(r) * cell;
            const bool is_free = passable[r][c];
            const bool is_hazard = !hazards.empty() && hazards[r][c];
            const char *fill = !is_free ? "#334155" : (is_hazard ? "#fee2e2" : "#f8fafc");
            const char *stroke = !is_free ? "#1e293b" : (is_hazard ? "#fca5a5" : "#cbd5e1");
            out << "  <rect x=\"" << detail::fmt_num(x, 1) << "\" y=\"" << detail::fmt_num(y, 1)
                << "\" width=\"" << detail::fmt_num(cell, 1) << "\" height=\""
                << detail::fmt_num(cell, 1) << "\" fill=\"" << fill << "\" stroke=\"" << stroke
                << "\" stroke-width=\"1\"/>\n";
            if (is_free && is_hazard) {
                out << "  <text x=\"" << detail::fmt_num(x + cell * 0.5, 1) << "\" y=\""
                    << detail::fmt_num(y + cell * 0.5 + 4.0, 1)
                    << "\" text-anchor=\"middle\" font-size=\"10\" font-weight=\"600\" "
                       "fill=\"#b91c1c\">H</text>\n";
            }
        }
    }

    // Paths (with subtle lane offsets so parallel routes remain distinct)
    const double n_paths = static_cast<double>(paths.size());
    for (std::size_t k = 0; k < paths.size(); ++k) {
        if (paths[k].cells.size() < 2) {
            continue;
        }
        const std::string color = detail::pick_color(paths[k].color, k);
        const double offset = (static_cast<double>(k) - 0.5 * (n_paths - 1.0)) * 3.8;
        out << "  <polyline fill=\"none\" stroke=\"" << color << "\" stroke-opacity=\"0.88\" "
            << "stroke-width=\"3.0\" stroke-linejoin=\"round\" stroke-linecap=\"round\" points=\"";
        for (const auto &[r, c] : paths[k].cells) {
            const double cx = pad_l + (static_cast<double>(c) + 0.5) * cell + offset;
            const double cy = pad_t + (static_cast<double>(r) + 0.5) * cell + offset;
            out << detail::fmt_num(cx, 1) << "," << detail::fmt_num(cy, 1) << " ";
        }
        out << "\"/>\n";
    }

    auto center_of = [&](std::pair<int, int> coord) -> SvgPoint2D {
        return {pad_l + (static_cast<double>(coord.second) + 0.5) * cell,
                pad_t + (static_cast<double>(coord.first) + 0.5) * cell};
    };

    // Mandatory keypoints (amber circle with K)
    for (const auto &kp : keypoints) {
        const auto pt = center_of(kp);
        out << "  <circle cx=\"" << detail::fmt_num(pt.x, 1) << "\" cy=\"" << detail::fmt_num(pt.y, 1)
            << "\" r=\"9.5\" fill=\"#f59e0b\" stroke=\"#ffffff\" stroke-width=\"1.5\"/>\n";
        out << "  <text x=\"" << detail::fmt_num(pt.x, 1) << "\" y=\""
            << detail::fmt_num(pt.y + 3.5, 1)
            << "\" text-anchor=\"middle\" font-size=\"10\" font-weight=\"700\" fill=\"#ffffff\">K</text>\n";
    }

    // Start & Goal markers
    const auto sp = center_of(start);
    out << "  <circle cx=\"" << detail::fmt_num(sp.x, 1) << "\" cy=\"" << detail::fmt_num(sp.y, 1)
        << "\" r=\"11\" fill=\"#10b981\" stroke=\"#ffffff\" stroke-width=\"1.8\"/>\n";
    out << "  <text x=\"" << detail::fmt_num(sp.x, 1) << "\" y=\"" << detail::fmt_num(sp.y + 4.0, 1)
        << "\" text-anchor=\"middle\" font-size=\"11\" font-weight=\"700\" fill=\"#ffffff\">S</text>\n";

    const auto gp = center_of(goal);
    out << "  <circle cx=\"" << detail::fmt_num(gp.x, 1) << "\" cy=\"" << detail::fmt_num(gp.y, 1)
        << "\" r=\"11\" fill=\"#4f46e5\" stroke=\"#ffffff\" stroke-width=\"1.8\"/>\n";
    out << "  <text x=\"" << detail::fmt_num(gp.x, 1) << "\" y=\"" << detail::fmt_num(gp.y + 4.0, 1)
        << "\" text-anchor=\"middle\" font-size=\"11\" font-weight=\"700\" fill=\"#ffffff\">G</text>\n";

    // Legend panel
    const double lx = pad_l + grid_w + 22.0;
    const double ly = pad_t;
    out << "  <rect x=\"" << detail::fmt_num(lx) << "\" y=\"" << detail::fmt_num(ly)
        << "\" width=\"" << detail::fmt_num(leg_w) << "\" height=\""
        << detail::fmt_num(min_leg_h)
        << "\" rx=\"8\" fill=\"#f8fafc\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\n";

    auto draw_badge = [&](double y, const char *fill, const char *ch, const char *text) {
        out << "  <circle cx=\"" << detail::fmt_num(lx + 20.0) << "\" cy=\"" << detail::fmt_num(y)
            << "\" r=\"8\" fill=\"" << fill << "\"/>\n";
        out << "  <text x=\"" << detail::fmt_num(lx + 20.0) << "\" y=\"" << detail::fmt_num(y + 3.5)
            << "\" text-anchor=\"middle\" font-size=\"9\" font-weight=\"700\" fill=\"#ffffff\">"
            << ch << "</text>\n";
        out << "  <text x=\"" << detail::fmt_num(lx + 36.0) << "\" y=\"" << detail::fmt_num(y + 4.0)
            << "\" font-size=\"11.5\" fill=\"#1e293b\">" << text << "</text>\n";
    };
    draw_badge(ly + 24.0, "#10b981", "S", "Start");
    draw_badge(ly + 46.0, "#4f46e5", "G", "Goal");
    draw_badge(ly + 68.0, "#f59e0b", "K", "Mandatory Keypoint");
    draw_badge(ly + 90.0, "#b91c1c", "H", "Hazard Cell / Obstacle (#)");

    for (std::size_t k = 0; k < paths.size(); ++k) {
        const double py = ly + 122.0 + 22.0 * static_cast<double>(k);
        const std::string color = detail::pick_color(paths[k].color, k);
        out << "  <line x1=\"" << detail::fmt_num(lx + 12.0) << "\" y1=\""
            << detail::fmt_num(py - 4.0) << "\" x2=\"" << detail::fmt_num(lx + 30.0)
            << "\" y2=\"" << detail::fmt_num(py - 4.0) << "\" stroke=\"" << color
            << "\" stroke-width=\"3\"/>\n";
        out << "  <text x=\"" << detail::fmt_num(lx + 38.0) << "\" y=\"" << detail::fmt_num(py)
            << "\" font-size=\"11\" fill=\"#1e293b\">" << detail::escape_xml(paths[k].label)
            << "</text>\n";
    }

    out << "</svg>\n";
    return out.str();
}

/**
 * @brief Renders a 2D Traveling Salesperson tour over city coordinates.
 */
inline std::string render_tsp_tour(const std::vector<SvgPoint2D> &cities,
                                   const std::vector<int> &tour,
                                   const std::string &title = "TSP Best Tour",
                                   int width = 560,
                                   int height = 440) {
    gene_gym::detail::require(!cities.empty() && cities.size() == tour.size(),
                              "svg::render_tsp_tour: cities and tour sizes must match and be > 0");

    double x_min = cities[0].x, x_max = cities[0].x;
    double y_min = cities[0].y, y_max = cities[0].y;
    for (const auto &pt : cities) {
        x_min = std::min(x_min, pt.x);
        x_max = std::max(x_max, pt.x);
        y_min = std::min(y_min, pt.y);
        y_max = std::max(y_max, pt.y);
    }
    const double span = std::max({1.0, x_max - x_min, y_max - y_min});
    const double pad = 48.0;
    const double top_pad = title.empty() ? 32.0 : 54.0;
    const double scale =
        std::min((static_cast<double>(width) - 2.0 * pad) / span,
                 (static_cast<double>(height) - top_pad - pad) / span);
    const double ox = 0.5 * (static_cast<double>(width) - (x_max - x_min) * scale);
    const double oy = top_pad + 0.5 * (static_cast<double>(height) - top_pad - pad - (y_max - y_min) * scale);

    auto map_pt = [&](const SvgPoint2D &p) -> SvgPoint2D {
        return {ox + (p.x - x_min) * scale, oy + (y_max - p.y) * scale};
    };

    std::ostringstream out;
    detail::write_header(out, width, height);
    if (!title.empty()) {
        out << "  <text x=\"" << detail::fmt_num(width * 0.5, 1)
            << "\" y=\"30\" text-anchor=\"middle\" font-size=\"15\" font-weight=\"600\" "
               "fill=\"#0f172a\">"
            << detail::escape_xml(title) << "</text>\n";
    }

    out << "  <polygon fill=\"none\" stroke=\"#2563eb\" stroke-width=\"2.2\" "
        << "stroke-linejoin=\"round\" points=\"";
    for (int idx : tour) {
        const auto mp = map_pt(cities[idx]);
        out << detail::fmt_num(mp.x, 1) << "," << detail::fmt_num(mp.y, 1) << " ";
    }
    out << "\"/>\n";

    for (std::size_t i = 0; i < cities.size(); ++i) {
        const auto mp = map_pt(cities[i]);
        const char *fill = (i == 0) ? "#10b981" : "#1e293b";
        const double r = (i == 0) ? 6.0 : 4.5;
        out << "  <circle cx=\"" << detail::fmt_num(mp.x, 1) << "\" cy=\"" << detail::fmt_num(mp.y, 1)
            << "\" r=\"" << r << "\" fill=\"" << fill
            << "\" stroke=\"#ffffff\" stroke-width=\"1.2\"/>\n";
    }

    out << "</svg>\n";
    return out.str();
}

/**
 * @brief Renders a 2D point cloud and its Minimum Enclosing Ball circle.
 */
inline std::string render_enclosing_ball(const std::vector<SvgPoint2D> &points,
                                         SvgPoint2D center,
                                         double radius,
                                         const std::string &title = "Minimum Enclosing Ball",
                                         int width = 520,
                                         int height = 460) {
    gene_gym::detail::require(!points.empty() && radius >= 0.0,
                              "svg::render_enclosing_ball: invalid points or negative radius");

    double x_min = center.x - radius;
    double x_max = center.x + radius;
    double y_min = center.y - radius;
    double y_max = center.y + radius;
    for (const auto &p : points) {
        x_min = std::min(x_min, p.x);
        x_max = std::max(x_max, p.x);
        y_min = std::min(y_min, p.y);
        y_max = std::max(y_max, p.y);
    }
    const double span = std::max({1.0, x_max - x_min, y_max - y_min});
    const double pad = 42.0;
    const double top_pad = title.empty() ? 28.0 : 50.0;
    const double scale =
        std::min((static_cast<double>(width) - 2.0 * pad) / span,
                 (static_cast<double>(height) - top_pad - pad) / span);
    const double cx = 0.5 * static_cast<double>(width);
    const double cy = top_pad + 0.5 * (static_cast<double>(height) - top_pad - pad);

    auto map_pt = [&](const SvgPoint2D &p) -> SvgPoint2D {
        return {cx + (p.x - 0.5 * (x_min + x_max)) * scale,
                cy - (p.y - 0.5 * (y_min + y_max)) * scale};
    };

    std::ostringstream out;
    detail::write_header(out, width, height);
    if (!title.empty()) {
        out << "  <text x=\"" << detail::fmt_num(width * 0.5, 1)
            << "\" y=\"29\" text-anchor=\"middle\" font-size=\"15\" font-weight=\"600\" "
               "fill=\"#0f172a\">"
            << detail::escape_xml(title) << "</text>\n";
    }

    const auto c_px = map_pt(center);
    const double r_px = radius * scale;
    out << "  <circle cx=\"" << detail::fmt_num(c_px.x, 1) << "\" cy=\""
        << detail::fmt_num(c_px.y, 1) << "\" r=\"" << detail::fmt_num(r_px, 1)
        << "\" fill=\"#2563eb\" fill-opacity=\"0.08\" stroke=\"#2563eb\" stroke-width=\"2\"/>\n";
    out << "  <line x1=\"" << detail::fmt_num(c_px.x, 1) << "\" y1=\"" << detail::fmt_num(c_px.y, 1)
        << "\" x2=\"" << detail::fmt_num(c_px.x + r_px, 1) << "\" y2=\""
        << detail::fmt_num(c_px.y, 1)
        << "\" stroke=\"#2563eb\" stroke-dasharray=\"5,4\" stroke-width=\"1.5\"/>\n";

    for (const auto &p : points) {
        const auto mp = map_pt(p);
        out << "  <circle cx=\"" << detail::fmt_num(mp.x, 1) << "\" cy=\""
            << detail::fmt_num(mp.y, 1) << "\" r=\"3.4\" fill=\"#475569\"/>\n";
    }
    out << "  <circle cx=\"" << detail::fmt_num(c_px.x, 1) << "\" cy=\""
        << detail::fmt_num(c_px.y, 1)
        << "\" r=\"4.5\" fill=\"#dc2626\" stroke=\"#ffffff\" stroke-width=\"1.2\"/>\n";

    out << "</svg>\n";
    return out.str();
}

} // namespace gene_gym::svg
