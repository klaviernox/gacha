#pragma once

#include "../core/result.hpp"
#include "../core/validation.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <vector>

namespace gacha::metrics {

/**
 * @brief Aggregated summary statistics across multiple independent solver runs.
 */
struct SummaryStats {
    std::size_t runs = 0;
    double best = 0.0;
    double worst = 0.0;
    double mean = 0.0;
    double std_dev = 0.0;
    double median = 0.0;
    double q25 = 0.0;
    double q75 = 0.0;
    double success_rate = 0.0;
    double mean_evals = 0.0;
    double mean_ms = 0.0;
    double ert = std::numeric_limits<double>::infinity(); // Expected Running Time (NFE / successes)
};

namespace detail {

[[nodiscard]] inline double sorted_quantile(std::span<const double> sorted, double q) {
    if (sorted.empty()) {
        return 0.0;
    }
    if (sorted.size() == 1) {
        return sorted.front();
    }
    const double pos = q * static_cast<double>(sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

} // namespace detail

/**
 * @brief Computes distribution, runtime, NFE, success rate, and ERT over repeated runs.
 */
template <std::ranges::sized_range Range>
    requires requires(const std::ranges::range_value_t<Range> &r) {
        r.best_score;
        r.eval_count;
        r.elapsed_ms;
        requires std::convertible_to<decltype(r.best_score), double>;
    }
[[nodiscard]] SummaryStats summarize_runs(const Range &results,
                                          std::optional<double> target_score = std::nullopt,
                                          bool maximize = false) {
    gacha::detail::require(!std::ranges::empty(results),
                           "metrics::summarize_runs: results must not be empty");

    SummaryStats stats;
    stats.runs = std::ranges::size(results);

    std::vector<double> scores;
    scores.reserve(results.size());
    double sum_score = 0.0;
    double sum_evals = 0.0;
    double sum_ms = 0.0;
    std::size_t total_evals = 0;
    std::size_t successes = 0;

    for (const auto &r : results) {
        const double s = static_cast<double>(r.best_score);
        scores.push_back(s);
        sum_score += s;
        sum_evals += static_cast<double>(r.eval_count);
        sum_ms += r.elapsed_ms;
        total_evals += r.eval_count;
        if (target_score.has_value()) {
            const bool ok = maximize ? (s >= *target_score) : (s <= *target_score);
            if (ok) {
                ++successes;
            }
        }
    }

    const double n = static_cast<double>(stats.runs);
    stats.mean = sum_score / n;
    stats.mean_evals = sum_evals / n;
    stats.mean_ms = sum_ms / n;

    double var_acc = 0.0;
    for (double s : scores) {
        const double d = s - stats.mean;
        var_acc += d * d;
    }
    stats.std_dev = (stats.runs > 1) ? std::sqrt(var_acc / static_cast<double>(stats.runs - 1))
                                     : 0.0;

    std::ranges::sort(scores);
    stats.best = maximize ? scores.back() : scores.front();
    stats.worst = maximize ? scores.front() : scores.back();
    stats.q25 = detail::sorted_quantile(scores, 0.25);
    stats.median = detail::sorted_quantile(scores, 0.50);
    stats.q75 = detail::sorted_quantile(scores, 0.75);

    if (target_score.has_value()) {
        stats.success_rate = static_cast<double>(successes) / n;
        if (successes > 0) {
            stats.ert = static_cast<double>(total_evals) / static_cast<double>(successes);
        }
    }
    return stats;
}

/**
 * @brief Area Over Convergence Curve (AOC) over epoch history (smaller is faster/better for min).
 */
[[nodiscard]] inline double area_over_convergence(std::span<const double> history,
                                                  double target_best = 0.0) {
    gacha::detail::require(!history.empty(),
                           "metrics::area_over_convergence: history must not be empty");
    double acc = 0.0;
    for (double v : history) {
        acc += std::max(0.0, v - target_best);
    }
    return acc / static_cast<double>(history.size());
}

/**
 * @brief NFE-weighted Area Over Convergence Curve over `[0, budget]`.
 */
[[nodiscard]] inline double area_over_convergence_nfe(std::span<const double> history,
                                                      std::span<const std::size_t> history_evals,
                                                      std::size_t budget,
                                                      double target_best = 0.0) {
    gacha::detail::require(!history.empty() && history.size() == history_evals.size(),
                           "metrics::area_over_convergence_nfe: non-empty matched history required");
    gacha::detail::require(budget > 0, "metrics::area_over_convergence_nfe: budget must be > 0");

    double area = 0.0;
    std::size_t prev_eval = 0;

    for (std::size_t i = 0; i < history.size(); ++i) {
        const std::size_t cur_eval = std::min(history_evals[i], budget);
        const double gap = std::max(0.0, history[i] - target_best);
        if (cur_eval > prev_eval) {
            area += gap * static_cast<double>(cur_eval - prev_eval);
            prev_eval = cur_eval;
        }
        if (cur_eval >= budget) {
            break;
        }
    }
    if (prev_eval < budget) {
        const double last_gap = std::max(0.0, history.back() - target_best);
        area += last_gap * static_cast<double>(budget - prev_eval);
    }
    return area / static_cast<double>(budget);
}

/**
 * @brief Executes @p num_runs independent runs with consecutive deterministic seeds.
 */
template <typename RunFn>
    requires std::invocable<RunFn &, std::uint32_t>
[[nodiscard]] auto run_multi_seed(int num_runs, std::uint32_t base_seed, RunFn &&run_fn) {
    gacha::detail::require(num_runs > 0, "metrics::run_multi_seed: num_runs must be > 0");
    using ResultT = std::decay_t<std::invoke_result_t<RunFn &, std::uint32_t>>;
    std::vector<ResultT> results;
    results.reserve(static_cast<std::size_t>(num_runs));
    for (int i = 0; i < num_runs; ++i) {
        results.push_back(run_fn(base_seed + static_cast<std::uint32_t>(i)));
    }
    return results;
}

} // namespace gacha::metrics
