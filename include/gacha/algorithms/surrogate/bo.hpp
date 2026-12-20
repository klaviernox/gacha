#pragma once

#include "../../core/bounds.hpp"
#include "../../core/concepts.hpp"
#include "../../core/observer.hpp"
#include "../../core/result.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/continuous.hpp"
#include "../../utilities/sampling/normal.hpp"
#include "../../utilities/sampling/quasi_random.hpp"
#include "gp.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace gacha {

namespace concepts {

/**
 * @brief Acquisition function policy mapping `(GPPrediction, best_observed_y) -> acquisition_score`.
 *
 * Higher acquisition scores are preferred by BayesianOptimization's acquisition maximizer.
 */
template <typename Fn>
concept AcquisitionFunction =
    std::invocable<const Fn &, const GPPrediction &, double> &&
    std::convertible_to<std::invoke_result_t<const Fn &, const GPPrediction &, double>, double>;

} // namespace concepts

namespace acquisition {

/**
 * @brief Expected Improvement (EI) acquisition policy for minimization.
 */
struct EI {
    double xi = 0.01;

    [[nodiscard]] double operator()(const GPPrediction &pred, double best_y) const noexcept {
        const double sigma = pred.std_dev();
        if (sigma <= 1e-12) {
            return 0.0;
        }
        const double z = (best_y - pred.mean - xi) / sigma;
        return sigma * sampling::standard_ei_factor(z);
    }
};

/**
 * @brief Lower Confidence Bound (UCB/LCB) acquisition policy negated for maximization:
 *        `kappa * std_dev - mean`.
 */
struct UCB {
    double kappa = 2.0;

    [[nodiscard]] double operator()(const GPPrediction &pred, double) const noexcept {
        return kappa * pred.std_dev() - pred.mean;
    }
};

/**
 * @brief Probability of Improvement (PI) acquisition policy for minimization.
 */
struct PI {
    double xi = 0.01;

    [[nodiscard]] double operator()(const GPPrediction &pred, double best_y) const noexcept {
        const double sigma = pred.std_dev();
        if (sigma <= 1e-12) {
            return 0.0;
        }
        const double z = (best_y - pred.mean - xi) / sigma;
        return sampling::normal_cdf(z);
    }
};

[[nodiscard]] constexpr EI ei(double xi = 0.01) noexcept { return {xi}; }
[[nodiscard]] constexpr UCB ucb(double kappa = 2.0) noexcept { return {kappa}; }
[[nodiscard]] constexpr PI pi(double xi = 0.01) noexcept { return {xi}; }

} // namespace acquisition

enum class AcquisitionType {
    EI,  // Expected Improvement (minimization)
    UCB, // Lower Confidence Bound negated: kappa * std - mean
    PI,  // Probability of Improvement (minimization)
};

enum class BOInitMethod {
    LatinHypercube,
    Halton,
    RandomizedHalton,
    Random,
};

struct BOConfig : RunOptions {
    int init_samples = 0; // <= 0 auto-selects max(4, 2 * dim)
    BOInitMethod init_method = BOInitMethod::LatinHypercube;
    KernelType kernel = KernelType::Matern52;
    AcquisitionType acquisition = AcquisitionType::EI;
    bool use_ard = false;
    double lengthscale = 0.5;
    double signal_variance = 1.0;
    double noise_variance = 1e-6;
    bool optimize_noise = false;
    bool optimize_hyperparams = true;
    int hyperparam_opt_interval = 5;
    int hyperparam_restarts = 4;
    int hyperparam_local_iters = 30;
    double xi = 0.01;
    double kappa = 2.0;
    std::size_t acq_candidates = 1024;
    int acq_restarts = 8;
    int acq_local_iters = 25;
    double duplicate_tol = 1e-6;
    ContinuousBounds bounds{};

    BOConfig() noexcept {
        max_epochs = 40;
        patience = 0;
    }
};

namespace detail::bo {

inline void validate_config(const BOConfig &cfg) {
    detail::require(cfg.init_samples >= 0, "BOConfig: init_samples must be >= 0");
    detail::require(cfg.lengthscale > 0.0 && std::isfinite(cfg.lengthscale),
                    "BOConfig: lengthscale must be finite and > 0");
    detail::require(cfg.signal_variance > 0.0 && std::isfinite(cfg.signal_variance),
                    "BOConfig: signal_variance must be finite and > 0");
    detail::require(cfg.noise_variance >= 0.0 && std::isfinite(cfg.noise_variance),
                    "BOConfig: noise_variance must be finite and >= 0");
    detail::require(cfg.hyperparam_opt_interval >= 1,
                    "BOConfig: hyperparam_opt_interval must be >= 1");
    detail::require(cfg.hyperparam_restarts >= 1, "BOConfig: hyperparam_restarts must be >= 1");
    detail::require(cfg.hyperparam_local_iters >= 0,
                    "BOConfig: hyperparam_local_iters must be >= 0");
    detail::require(cfg.xi >= 0.0 && std::isfinite(cfg.xi), "BOConfig: xi must be finite and >= 0");
    detail::require(cfg.kappa >= 0.0 && std::isfinite(cfg.kappa),
                    "BOConfig: kappa must be finite and >= 0");
    detail::require(cfg.acq_candidates >= 1, "BOConfig: acq_candidates must be >= 1");
    detail::require(cfg.acq_restarts >= 1, "BOConfig: acq_restarts must be >= 1");
    detail::require(cfg.acq_local_iters >= 0, "BOConfig: acq_local_iters must be >= 0");
    detail::require(cfg.duplicate_tol >= 0.0 && std::isfinite(cfg.duplicate_tol),
                    "BOConfig: duplicate_tol must be finite and >= 0");
}

[[nodiscard]] inline std::vector<double> decode_unit_point(std::span<const double> u,
                                                           const encoding::ContinuousSpace &space) {
    const std::size_t dim = static_cast<std::size_t>(space.dimension);
    std::vector<double> x(dim);
    for (std::size_t d = 0; d < dim; ++d) {
        const double lo = space.low_at(d);
        const double hi = space.high_at(d);
        x[d] = lo + std::clamp(u[d], 0.0, 1.0) * (hi - lo);
    }
    apply_bounds(x, space.bounds);
    return x;
}

[[nodiscard]] inline bool is_too_close(std::span<const double> u,
                                       const std::vector<std::vector<double>> &evaluated_u,
                                       double tol) noexcept {
    if (tol <= 0.0) {
        return false;
    }
    const double tol2 = tol * tol;
    for (const auto &prev : evaluated_u) {
        double dist2 = 0.0;
        for (std::size_t d = 0; d < u.size(); ++d) {
            const double diff = u[d] - prev[d];
            dist2 += diff * diff;
        }
        if (dist2 <= tol2) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline std::vector<std::vector<double>> generate_initial_unit_design(
    std::size_t n_init,
    std::size_t dim,
    BOInitMethod method,
    std::mt19937 &rng) {
    switch (method) {
    case BOInitMethod::LatinHypercube:
        return sampling::latin_hypercube(n_init, dim, rng);
    case BOInitMethod::Halton:
        return sampling::halton_sequence(n_init, dim, 1);
    case BOInitMethod::RandomizedHalton:
        return sampling::randomized_halton_sequence(n_init, dim, rng, 1);
    case BOInitMethod::Random: {
        std::vector<std::vector<double>> pts(n_init, std::vector<double>(dim, 0.0));
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        for (auto &pt : pts) {
            for (double &v : pt) {
                v = unit(rng);
            }
        }
        return pts;
    }
    }
    return sampling::latin_hypercube(n_init, dim, rng);
}

template <concepts::AcquisitionFunction AcqFn>
[[nodiscard]] inline std::vector<double> maximize_acquisition(
    const GaussianProcess &gp,
    std::size_t dim,
    double best_y,
    const std::vector<std::vector<double>> &evaluated_u,
    const AcqFn &acq_fn,
    const BOConfig &cfg,
    std::mt19937 &rng) {
    std::vector<double> k_star;
    std::vector<double> v_scratch;
    auto eval_acq = [&](std::span<const double> u) -> double {
        const auto pred = gp.predict_with_scratch(u, k_star, v_scratch);
        return static_cast<double>(acq_fn(pred, best_y));
    };

    // 1. Global screening via randomized Halton + local perturbations around incumbent.
    auto candidates = sampling::randomized_halton_sequence(cfg.acq_candidates, dim, rng, 1);

    std::size_t best_idx = 0;
    if (!evaluated_u.empty()) {
        std::normal_distribution<double> local_noise(0.0, 0.05);
        const std::size_t local_count = std::min<std::size_t>(64, cfg.acq_candidates / 4 + 1);
        double best_mu = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < evaluated_u.size(); ++i) {
            const double mu = gp.predict_with_scratch(evaluated_u[i], k_star, v_scratch).mean;
            if (mu < best_mu) {
                best_mu = mu;
                best_idx = i;
            }
        }
        const auto &anchor = evaluated_u[best_idx];
        candidates.reserve(candidates.size() + local_count);
        for (std::size_t i = 0; i < local_count; ++i) {
            std::vector<double> pt(dim);
            for (std::size_t d = 0; d < dim; ++d) {
                pt[d] = std::clamp(anchor[d] + local_noise(rng), 0.0, 1.0);
            }
            candidates.push_back(std::move(pt));
        }
    }

    const std::size_t n_cand = candidates.size();
    std::vector<double> scores(n_cand);
    for (std::size_t i = 0; i < n_cand; ++i) {
        scores[i] = eval_acq(candidates[i]);
    }

    std::vector<std::size_t> order(n_cand);
    std::iota(order.begin(), order.end(), std::size_t{0});
    const std::size_t k_restarts =
        std::min<std::size_t>(static_cast<std::size_t>(cfg.acq_restarts), n_cand);
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k_restarts),
                      order.end(), [&](std::size_t a, std::size_t b) {
                          return scores[a] > scores[b];
                      });

    // 2. Coordinate pattern search refinement from top-K candidates.
    std::vector<double> best_u = candidates[order[0]];
    double best_acq = -std::numeric_limits<double>::infinity();
    bool has_valid_best = false;

    for (std::size_t r = 0; r < k_restarts; ++r) {
        std::vector<double> u = candidates[order[r]];
        double val = scores[order[r]];
        double step = 0.1;

        for (int iter = 0; iter < cfg.acq_local_iters; ++iter) {
            bool improved = false;
            for (std::size_t d = 0; d < dim; ++d) {
                const double orig = u[d];
                const double plus = std::min(1.0, orig + step);
                if (plus != orig) {
                    u[d] = plus;
                    const double v_plus = eval_acq(u);
                    if (v_plus > val) {
                        val = v_plus;
                        improved = true;
                        continue;
                    }
                }
                const double minus = std::max(0.0, orig - step);
                if (minus != orig) {
                    u[d] = minus;
                    const double v_minus = eval_acq(u);
                    if (v_minus > val) {
                        val = v_minus;
                        improved = true;
                        continue;
                    }
                }
                u[d] = orig;
            }
            if (!improved) {
                step *= 0.5;
                if (step < 1e-4) {
                    break;
                }
            }
        }

        if ((!has_valid_best || val > best_acq) && !is_too_close(u, evaluated_u, cfg.duplicate_tol)) {
            best_acq = val;
            best_u = std::move(u);
            has_valid_best = true;
        }
    }

    // 3. Duplicate guard: if acquisition is flat or collides with an existing sample,
    //    select the unvisited candidate with highest posterior uncertainty.
    if (!has_valid_best || is_too_close(best_u, evaluated_u, cfg.duplicate_tol)) {
        double max_var = -1.0;
        std::size_t fallback_idx = 0;
        bool found = false;
        for (std::size_t i = 0; i < n_cand; ++i) {
            if (is_too_close(candidates[i], evaluated_u, cfg.duplicate_tol)) {
                continue;
            }
            const double var = gp.predict_with_scratch(candidates[i], k_star, v_scratch).variance;
            if (var > max_var) {
                max_var = var;
                fallback_idx = i;
                found = true;
            }
        }
        if (found) {
            best_u = candidates[fallback_idx];
        } else {
            std::uniform_real_distribution<double> unit(0.0, 1.0);
            for (double &v : best_u) {
                v = unit(rng);
            }
        }
    }

    return best_u;
}

} // namespace detail::bo

/**
 * @brief Gaussian Process Bayesian Optimization for low-NFE continuous black-box minimization.
 *
 * Supports both runtime-selected built-in acquisitions via `BOConfig::acquisition` (dispatched
 * once at entry) and zero-overhead compile-time acquisition policy functors (`acquisition::ei()`,
 * `acquisition::ucb()`, `acquisition::pi()`, or any custom callable satisfying
 * `concepts::AcquisitionFunction`).
 */
class BayesianOptimization {
  public:
    /**
     * @brief Continuous BO using a compile-time acquisition policy functor over [init_low, init_high]^dim.
     */
    template <typename EvalFn, typename AcqFn, typename ObserverFn = NoopObserver>
        requires concepts::ContinuousObjective<EvalFn> &&
                 concepts::AcquisitionFunction<AcqFn> &&
                 concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<double>, double>>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        double init_low,
        double init_high,
        EvalFn &&fitness,
        AcqFn &&acq_fn,
        const BOConfig &config = {},
        ObserverFn &&observer = {}) {
        const encoding::ContinuousSpace space{dimension, init_low, init_high, config.bounds};
        space.validate();
        return solve_continuous_impl(space, std::forward<EvalFn>(fitness),
                                     std::forward<AcqFn>(acq_fn), config,
                                     std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Continuous BO using a compile-time acquisition policy functor over @p bounds.
     */
    template <typename EvalFn, typename AcqFn, typename ObserverFn = NoopObserver>
        requires concepts::ContinuousObjective<EvalFn> &&
                 concepts::AcquisitionFunction<AcqFn> &&
                 concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<double>, double>>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        const ContinuousBounds &bounds,
        EvalFn &&fitness,
        AcqFn &&acq_fn,
        const BOConfig &config = {},
        ObserverFn &&observer = {}) {
        detail::require(dimension > 0, "BayesianOptimization: dimension must be > 0");
        detail::require(bounds.mode != BoundaryMode::Unconstrained || bounds.is_per_dimension(),
                        "BayesianOptimization: ContinuousBounds must define a bounded search box");
        BOConfig cfg = config;
        cfg.bounds = bounds;
        const encoding::ContinuousSpace space =
            encoding::ContinuousSpace::from_bounds(dimension, bounds);
        space.validate();
        return solve_continuous_impl(space, std::forward<EvalFn>(fitness),
                                     std::forward<AcqFn>(acq_fn), cfg,
                                     std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Continuous BO using `config.acquisition` over [init_low, init_high]^dim.
     */
    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::ContinuousObjective<EvalFn> &&
                 concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<double>, double>>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        double init_low,
        double init_high,
        EvalFn &&fitness,
        const BOConfig &config = {},
        ObserverFn &&observer = {}) {
        const encoding::ContinuousSpace space{dimension, init_low, init_high, config.bounds};
        space.validate();
        return dispatch_acquisition_and_solve(space, std::forward<EvalFn>(fitness), config,
                                              std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Continuous BO using `config.acquisition` over @p bounds.
     */
    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::ContinuousObjective<EvalFn> &&
                 concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<double>, double>>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        const ContinuousBounds &bounds,
        EvalFn &&fitness,
        const BOConfig &config = {},
        ObserverFn &&observer = {}) {
        detail::require(dimension > 0, "BayesianOptimization: dimension must be > 0");
        detail::require(bounds.mode != BoundaryMode::Unconstrained || bounds.is_per_dimension(),
                        "BayesianOptimization: ContinuousBounds must define a bounded search box");
        BOConfig cfg = config;
        cfg.bounds = bounds;
        const encoding::ContinuousSpace space =
            encoding::ContinuousSpace::from_bounds(dimension, bounds);
        space.validate();
        return dispatch_acquisition_and_solve(space, std::forward<EvalFn>(fitness), cfg,
                                              std::forward<ObserverFn>(observer));
    }

  private:
    template <typename EvalFn, typename ObserverFn>
    static OptimizationResult<std::vector<double>, double> dispatch_acquisition_and_solve(
        const encoding::ContinuousSpace &space,
        EvalFn &&fitness,
        const BOConfig &config,
        ObserverFn &&observer) {
        switch (config.acquisition) {
        case AcquisitionType::EI:
            return solve_continuous_impl(space, std::forward<EvalFn>(fitness),
                                         acquisition::ei(config.xi), config,
                                         std::forward<ObserverFn>(observer));
        case AcquisitionType::UCB:
            return solve_continuous_impl(space, std::forward<EvalFn>(fitness),
                                         acquisition::ucb(config.kappa), config,
                                         std::forward<ObserverFn>(observer));
        case AcquisitionType::PI:
            return solve_continuous_impl(space, std::forward<EvalFn>(fitness),
                                         acquisition::pi(config.xi), config,
                                         std::forward<ObserverFn>(observer));
        }
        return solve_continuous_impl(space, std::forward<EvalFn>(fitness),
                                     acquisition::ei(config.xi), config,
                                     std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn, typename AcqFn, typename ObserverFn>
    static OptimizationResult<std::vector<double>, double> solve_continuous_impl(
        const encoding::ContinuousSpace &space,
        EvalFn &&fitness,
        const AcqFn &acq_fn,
        const BOConfig &config,
        ObserverFn &&observer) {
        detail::bo::validate_config(config);
        detail::StopTracker tracker(config);

        const std::size_t dim = static_cast<std::size_t>(space.dimension);
        std::mt19937 rng(config.seed);

        std::size_t n_init = (config.init_samples > 0)
                                 ? static_cast<std::size_t>(config.init_samples)
                                 : std::max<std::size_t>(4, 2 * dim);
        n_init = tracker.remaining_budget(n_init);
        detail::require(n_init >= 1,
                        "BayesianOptimization: max_evals must allow at least 1 initial evaluation");

        std::vector<std::vector<double>> X_unit;
        std::vector<std::vector<double>> X_phys;
        std::vector<double> y_obs;
        X_unit.reserve(n_init + static_cast<std::size_t>(std::max(0, config.max_epochs)));
        X_phys.reserve(X_unit.capacity());
        y_obs.reserve(X_unit.capacity());

        OptimizationResult<std::vector<double>, double> result;
        result.best_score = std::numeric_limits<double>::infinity();

        const auto init_u =
            detail::bo::generate_initial_unit_design(n_init, dim, config.init_method, rng);

        for (std::size_t i = 0; i < n_init; ++i) {
            auto x = detail::bo::decode_unit_point(init_u[i], space);
            const double score = static_cast<double>(tracker.evaluate(fitness, x));
            detail::require(std::isfinite(score),
                            "BayesianOptimization: objective returned non-finite value");

            if (score < result.best_score) {
                result.best_score = score;
                result.best_solution = x;
                tracker.mark_improved(0);
            }
            X_unit.push_back(init_u[i]);
            X_phys.push_back(std::move(x));
            y_obs.push_back(score);
        }

        if (config.record_history) {
            result.history.push_back(result.best_score);
            result.history_evals.push_back(tracker.eval_count());
        }
        if constexpr (!is_noop_observer_v<ObserverFn>) {
            observer(EpochSnapshot<std::vector<double>, double>{
                0, tracker.eval_count(), result.best_score, result.best_solution, X_phys});
        }

        concepts::LessComparator is_better{};
        if (detail::is_target_reached(result.best_score, config.target_score, is_better)) {
            tracker.set_stop_reason(StopReason::TargetReached);
            result.converged_step = tracker.converged_step();
            result.total_steps = 0;
            result.eval_count = tracker.eval_count();
            result.elapsed_ms = tracker.elapsed_ms();
            result.stop_reason = tracker.stop_reason();
            return result;
        }
        if (tracker.budget_exhausted()) {
            tracker.set_stop_reason(StopReason::MaxEvals);
            result.converged_step = tracker.converged_step();
            result.total_steps = 0;
            result.eval_count = tracker.eval_count();
            result.elapsed_ms = tracker.elapsed_ms();
            result.stop_reason = tracker.stop_reason();
            return result;
        }

        GPConfig gp_cfg;
        gp_cfg.kernel = config.kernel;
        gp_cfg.lengthscale = config.lengthscale;
        gp_cfg.signal_variance = config.signal_variance;
        gp_cfg.noise_variance = config.noise_variance;
        gp_cfg.use_ard = config.use_ard;
        gp_cfg.optimize_noise = config.optimize_noise;
        GaussianProcess gp(gp_cfg);

        int epoch = 0;
        while (true) {
            if (tracker.epoch_limit_reached(epoch)) {
                tracker.set_stop_reason(StopReason::MaxEpochs);
                break;
            }
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            ++epoch;

            gp.fit(X_unit, y_obs);
            const bool should_opt_hp =
                config.optimize_hyperparams && X_unit.size() >= 3 &&
                (epoch == 1 || ((epoch - 1) % config.hyperparam_opt_interval == 0));
            if (should_opt_hp) {
                gp.optimize_hyperparameters(rng, config.hyperparam_restarts,
                                            config.hyperparam_local_iters);
            }

            auto next_u = detail::bo::maximize_acquisition(gp, dim, result.best_score, X_unit,
                                                           acq_fn, config, rng);
            auto next_x = detail::bo::decode_unit_point(next_u, space);

            const double prev_best = result.best_score;
            const double next_score = static_cast<double>(tracker.evaluate(fitness, next_x));
            detail::require(std::isfinite(next_score),
                            "BayesianOptimization: objective returned non-finite value");

            if (next_score < result.best_score) {
                result.best_score = next_score;
                result.best_solution = next_x;
            }
            X_unit.push_back(std::move(next_u));
            X_phys.push_back(std::move(next_x));
            y_obs.push_back(next_score);

            if (config.record_history) {
                result.history.push_back(result.best_score);
                result.history_evals.push_back(tracker.eval_count());
            }
            if constexpr (!is_noop_observer_v<ObserverFn>) {
                observer(EpochSnapshot<std::vector<double>, double>{
                    epoch, tracker.eval_count(), result.best_score, result.best_solution, X_phys});
            }

            if (tracker.update_epoch(epoch, result.best_score, prev_best, is_better)) {
                break;
            }
        }

        result.converged_step = tracker.converged_step();
        result.total_steps = epoch;
        result.eval_count = tracker.eval_count();
        result.elapsed_ms = tracker.elapsed_ms();
        result.stop_reason = tracker.stop_reason();
        return result;
    }
};

} // namespace gacha
