#pragma once

#include "../core/result.hpp"
#include "../core/validation.hpp"
#include "single_objective.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <numbers>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace gacha::metrics {

/**
 * @brief NFE-aligned convergence statistics across multiple independent solver runs.
 */
struct BandCurve {
    std::vector<double> eval_grid;
    std::vector<double> median;
    std::vector<double> q25;
    std::vector<double> q75;
    std::vector<double> mean;
    std::vector<double> std_dev;
};

/**
 * @brief Result of a two-sample Mann-Whitney U (Wilcoxon rank-sum) significance test.
 */
struct RankTestResult {
    double u_stat = 0.0;
    double z_score = 0.0;
    double p_value = 1.0;
    int outcome = 0; // +1 = sample A significantly better, -1 = B better, 0 = statistically tied
};

/**
 * @brief Complete benchmark record for one solver on one problem across multiple seeds.
 */
template <typename Solution, typename Score>
struct SolverBenchmarkRecord {
    std::string solver_name;
    std::string problem_name;
    std::vector<OptimizationResult<Solution, Score>> runs;
    SummaryStats stats{};
    BandCurve nfe_curve{};
    std::optional<RankTestResult> vs_baseline{};
};

/**
 * @brief Resamples a single solver's `(history, history_evals)` trace onto a uniform @p eval_grid
 *        using right-continuous step interpolation (last known best at or before `grid[i]`).
 */
[[nodiscard]] inline std::vector<double> resample_history_nfe(
    std::span<const double> history,
    std::span<const std::size_t> history_evals,
    std::span<const double> eval_grid) {
    gacha::detail::require(!history.empty() && history.size() == history_evals.size(),
                           "metrics::resample_history_nfe: matched non-empty history required");
    std::vector<double> out(eval_grid.size());
    std::size_t k = 0;
    for (std::size_t i = 0; i < eval_grid.size(); ++i) {
        const double target_e = eval_grid[i];
        while (k + 1 < history.size() &&
               static_cast<double>(history_evals[k + 1]) <= target_e) {
            ++k;
        }
        out[i] = history[k];
    }
    return out;
}

/**
 * @brief Aggregates multi-seed `OptimizationResult` histories onto a common NFE grid.
 */
template <std::ranges::sized_range Range>
    requires requires(const std::ranges::range_value_t<Range> &r) {
        r.history;
        r.history_evals;
        r.eval_count;
    }
[[nodiscard]] BandCurve aggregate_nfe_curves(const Range &runs,
                                             int num_points = 50,
                                             std::size_t budget = 0) {
    gacha::detail::require(!std::ranges::empty(runs),
                           "metrics::aggregate_nfe_curves: runs must not be empty");
    gacha::detail::require(num_points >= 2,
                           "metrics::aggregate_nfe_curves: num_points must be >= 2");

    std::size_t max_e = budget;
    if (max_e == 0) {
        for (const auto &r : runs) {
            max_e = std::max(max_e, r.eval_count);
            if (!r.history_evals.empty()) {
                max_e = std::max(max_e, r.history_evals.back());
            }
        }
    }
    gacha::detail::require(max_e > 0, "metrics::aggregate_nfe_curves: max evaluations must be > 0");

    BandCurve curve;
    curve.eval_grid.resize(static_cast<std::size_t>(num_points));
    for (int i = 0; i < num_points; ++i) {
        curve.eval_grid[static_cast<std::size_t>(i)] =
            static_cast<double>(max_e) * static_cast<double>(i + 1) / static_cast<double>(num_points);
    }

    std::vector<std::vector<double>> aligned;
    for (const auto &r : runs) {
        if (r.history.empty() || r.history_evals.size() != r.history.size()) {
            continue;
        }
        std::vector<double> hist_d(r.history.size());
        for (std::size_t i = 0; i < r.history.size(); ++i) {
            hist_d[i] = static_cast<double>(r.history[i]);
        }
        aligned.push_back(resample_history_nfe(hist_d, r.history_evals, curve.eval_grid));
    }

    if (aligned.empty()) {
        return curve;
    }

    const std::size_t m = curve.eval_grid.size();
    const std::size_t n_runs = aligned.size();
    curve.median.resize(m);
    curve.q25.resize(m);
    curve.q75.resize(m);
    curve.mean.resize(m);
    curve.std_dev.resize(m);

    std::vector<double> col(n_runs);
    for (std::size_t i = 0; i < m; ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < n_runs; ++j) {
            col[j] = aligned[j][i];
            sum += col[j];
        }
        const double mean = sum / static_cast<double>(n_runs);
        curve.mean[i] = mean;
        double var = 0.0;
        for (double v : col) {
            var += (v - mean) * (v - mean);
        }
        curve.std_dev[i] =
            (n_runs > 1) ? std::sqrt(var / static_cast<double>(n_runs - 1)) : 0.0;

        std::ranges::sort(col);
        curve.q25[i] = detail::sorted_quantile(col, 0.25);
        curve.median[i] = detail::sorted_quantile(col, 0.50);
        curve.q75[i] = detail::sorted_quantile(col, 0.75);
    }
    return curve;
}

/**
 * @brief Two-sided Mann-Whitney U (Wilcoxon rank-sum) non-parametric test with tie correction.
 */
[[nodiscard]] inline RankTestResult mann_whitney_u(std::span<const double> sample_a,
                                                   std::span<const double> sample_b,
                                                   double alpha = 0.05,
                                                   bool maximize = false) {
    gacha::detail::require(!sample_a.empty() && !sample_b.empty(),
                           "metrics::mann_whitney_u: samples must not be empty");
    gacha::detail::require(alpha > 0.0 && alpha < 1.0,
                           "metrics::mann_whitney_u: alpha must be in (0, 1)");

    struct Item {
        double val;
        int group; // 0 = A, 1 = B
    };
    const std::size_t n1 = sample_a.size();
    const std::size_t n2 = sample_b.size();
    const std::size_t total_n = n1 + n2;

    std::vector<Item> items;
    items.reserve(total_n);
    for (double v : sample_a) items.push_back({v, 0});
    for (double v : sample_b) items.push_back({v, 1});
    std::ranges::sort(items, [](const Item &x, const Item &y) { return x.val < y.val; });

    double rank_sum_a = 0.0;
    double tie_correction = 0.0;
    std::size_t idx = 0;
    while (idx < total_n) {
        std::size_t end = idx + 1;
        while (end < total_n && std::abs(items[end].val - items[idx].val) <= 1e-14) {
            ++end;
        }
        const double avg_rank = 0.5 * (static_cast<double>(idx + 1) + static_cast<double>(end));
        const std::size_t t = end - idx;
        if (t > 1) {
            const double td = static_cast<double>(t);
            tie_correction += td * td * td - td;
        }
        for (std::size_t k = idx; k < end; ++k) {
            if (items[k].group == 0) {
                rank_sum_a += avg_rank;
            }
        }
        idx = end;
    }

    const double dn1 = static_cast<double>(n1);
    const double dn2 = static_cast<double>(n2);
    const double dN = static_cast<double>(total_n);
    const double u_a = rank_sum_a - dn1 * (dn1 + 1.0) * 0.5;
    const double u_b = dn1 * dn2 - u_a;
    const double u_min = std::min(u_a, u_b);

    const double mu_u = 0.5 * dn1 * dn2;
    const double tie_term = (dN > 1.0) ? (tie_correction / (dN * (dN - 1.0))) : 0.0;
    const double var_u = std::max(0.0, (dn1 * dn2 / 12.0) * ((dN + 1.0) - tie_term));

    RankTestResult res;
    res.u_stat = u_min;
    if (var_u <= 1e-15) {
        res.z_score = 0.0;
        res.p_value = 1.0;
        res.outcome = 0;
        return res;
    }

    const double sigma_u = std::sqrt(var_u);
    const double diff = std::abs(u_a - mu_u);
    const double z = (diff > 0.5 ? (diff - 0.5) : 0.0) / sigma_u;
    res.z_score = z;
    res.p_value = std::clamp(std::erfc(z / std::numbers::sqrt2), 0.0, 1.0);

    if (res.p_value < alpha) {
        std::vector<double> sa(sample_a.begin(), sample_a.end());
        std::vector<double> sb(sample_b.begin(), sample_b.end());
        std::ranges::sort(sa);
        std::ranges::sort(sb);
        const double med_a = detail::sorted_quantile(sa, 0.5);
        const double med_b = detail::sorted_quantile(sb, 0.5);
        const double mean_a = std::accumulate(sa.begin(), sa.end(), 0.0) / dn1;
        const double mean_b = std::accumulate(sb.begin(), sb.end(), 0.0) / dn2;
        const bool a_better = (med_a != med_b) ? (maximize ? (med_a > med_b) : (med_a < med_b))
                                               : (maximize ? (mean_a > mean_b) : (mean_a < mean_b));
        res.outcome = a_better ? 1 : -1;
    }
    return res;
}

/**
 * @brief Executes @p num_runs seeded runs for a solver and summarizes both final metrics and
 *        NFE-aligned convergence bands.
 */
template <typename RunFn>
    requires std::invocable<RunFn &, std::uint32_t>
[[nodiscard]] auto run_solver_benchmark(std::string solver_name,
                                        std::string problem_name,
                                        int num_runs,
                                        std::uint32_t base_seed,
                                        RunFn &&run_fn,
                                        std::optional<double> target_score = std::nullopt,
                                        bool maximize = false,
                                        int curve_points = 50,
                                        std::size_t budget = 0) {
    auto runs = run_multi_seed(num_runs, base_seed, std::forward<RunFn>(run_fn));
    using ResT = typename decltype(runs)::value_type;
    using SolutionT = decltype(ResT::best_solution);
    using ScoreT = decltype(ResT::best_score);

    SolverBenchmarkRecord<SolutionT, ScoreT> rec;
    rec.solver_name = std::move(solver_name);
    rec.problem_name = std::move(problem_name);
    rec.stats = summarize_runs(runs, target_score, maximize);
    rec.nfe_curve = aggregate_nfe_curves(runs, curve_points, budget);
    rec.runs = std::move(runs);
    return rec;
}

/**
 * @brief Populates `vs_baseline` Mann-Whitney U test results comparing each record against @p baseline.
 */
template <typename Solution, typename Score>
    requires std::convertible_to<Score, double>
inline void compare_against_baseline(
    std::span<SolverBenchmarkRecord<Solution, Score>> records,
    std::size_t baseline_idx,
    double alpha = 0.05,
    bool maximize = false) {
    gacha::detail::require(baseline_idx < records.size(),
                           "metrics::compare_against_baseline: baseline_idx out of range");

    auto extract_scores = [](const auto &runs) {
        std::vector<double> out;
        out.reserve(runs.size());
        for (const auto &r : runs) {
            out.push_back(static_cast<double>(r.best_score));
        }
        return out;
    };

    const auto base_scores = extract_scores(records[baseline_idx].runs);
    for (std::size_t i = 0; i < records.size(); ++i) {
        if (i == baseline_idx) {
            records[i].vs_baseline = RankTestResult{0.0, 0.0, 1.0, 0};
            continue;
        }
        const auto cur_scores = extract_scores(records[i].runs);
        records[i].vs_baseline = mann_whitney_u(cur_scores, base_scores, alpha, maximize);
    }
}

/**
 * @brief Formats multi-solver benchmark records into a clean Markdown comparison table.
 */
template <typename Solution, typename Score>
[[nodiscard]] std::string format_markdown_table(
    std::span<const SolverBenchmarkRecord<Solution, Score>> records) {
    std::ostringstream out;
    out << "| Problem | Solver | Mean ± Std | Median [Q25, Q75] | Best | Mean Evals | Time (ms) | Sig |\n";
    out << "|---|---|---|---|---|---|---|---|\n";
    for (const auto &rec : records) {
        std::string sig = "-";
        if (rec.vs_baseline.has_value()) {
            if (rec.vs_baseline->outcome > 0) sig = "+";
            else if (rec.vs_baseline->outcome < 0) sig = "-";
            else sig = "=";
        }
        out << "| " << rec.problem_name << " | " << rec.solver_name << " | "
            << std::scientific << std::setprecision(2) << rec.stats.mean << " ± " << rec.stats.std_dev
            << " | " << rec.stats.median << " [" << rec.stats.q25 << ", " << rec.stats.q75 << "] | "
            << rec.stats.best << " | " << std::fixed << std::setprecision(0) << rec.stats.mean_evals
            << " | " << std::setprecision(2) << rec.stats.mean_ms << " | " << sig << " |\n";
    }
    return out.str();
}

/**
 * @brief Formats multi-solver benchmark records into CSV format.
 */
template <typename Solution, typename Score>
[[nodiscard]] std::string format_csv_table(
    std::span<const SolverBenchmarkRecord<Solution, Score>> records) {
    std::ostringstream out;
    out << "problem,solver,runs,mean,std_dev,median,q25,q75,best,worst,success_rate,mean_evals,mean_ms,p_value,outcome\n";
    for (const auto &rec : records) {
        const double p_val = rec.vs_baseline.has_value() ? rec.vs_baseline->p_value : 1.0;
        const int outcome = rec.vs_baseline.has_value() ? rec.vs_baseline->outcome : 0;
        out << rec.problem_name << "," << rec.solver_name << "," << rec.stats.runs << ","
            << std::scientific << std::setprecision(6) << rec.stats.mean << "," << rec.stats.std_dev
            << "," << rec.stats.median << "," << rec.stats.q25 << "," << rec.stats.q75 << ","
            << rec.stats.best << "," << rec.stats.worst << "," << std::fixed << std::setprecision(4)
            << rec.stats.success_rate << "," << std::setprecision(1) << rec.stats.mean_evals << ","
            << std::setprecision(3) << rec.stats.mean_ms << "," << std::scientific << p_val << ","
            << outcome << "\n";
    }
    return out.str();
}

} // namespace gacha::metrics
