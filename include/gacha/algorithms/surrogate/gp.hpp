#pragma once

#include "../../core/validation.hpp"
#include "../../utilities/linalg/cholesky.hpp"
#include "../../utilities/sampling/normal.hpp"
#include "../../utilities/sampling/quasi_random.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace gacha {

namespace concepts {

/**
 * @brief Stationary kernel functor mapping `(scaled_sq_dist, signal_variance) -> covariance`.
 */
template <typename Fn>
concept StationaryKernel =
    std::invocable<const Fn &, double, double> &&
    std::convertible_to<std::invoke_result_t<const Fn &, double, double>, double>;

} // namespace concepts

namespace kernel {

/**
 * @brief Squared-exponential (RBF) stationary kernel: sigma_f^2 * exp(-0.5 * r^2).
 */
struct RBF {
    [[nodiscard]] double operator()(double r2, double signal_variance) const noexcept {
        return signal_variance * std::exp(-0.5 * r2);
    }
};

/**
 * @brief Matern-3/2 stationary kernel: sigma_f^2 * (1 + sqrt(3)*r) * exp(-sqrt(3)*r).
 */
struct Matern32 {
    static constexpr double kSqrt3 = 1.7320508075688772935274463415059;

    [[nodiscard]] double operator()(double r2, double signal_variance) const noexcept {
        const double s = kSqrt3 * std::sqrt(r2);
        return signal_variance * (1.0 + s) * std::exp(-s);
    }
};

/**
 * @brief Matern-5/2 stationary kernel: sigma_f^2 * (1 + sqrt(5)*r + 5/3*r^2) * exp(-sqrt(5)*r).
 */
struct Matern52 {
    static constexpr double kSqrt5 = 2.2360679774997896964091736687313;

    [[nodiscard]] double operator()(double r2, double signal_variance) const noexcept {
        const double s = kSqrt5 * std::sqrt(r2);
        return signal_variance * (1.0 + s + (5.0 / 3.0) * r2) * std::exp(-s);
    }
};

[[nodiscard]] constexpr RBF rbf() noexcept { return {}; }
[[nodiscard]] constexpr Matern32 matern32() noexcept { return {}; }
[[nodiscard]] constexpr Matern52 matern52() noexcept { return {}; }

} // namespace kernel

enum class KernelType {
    RBF,
    Matern32,
    Matern52,
};

struct GPKernelParams {
    KernelType type = KernelType::Matern52;
    std::vector<double> lengthscales{}; // size 1 (isotropic) or size == dim (ARD)
    double signal_variance = 1.0;
    double noise_variance = 1e-6;
};

struct GPPrediction {
    double mean = 0.0;
    double variance = 0.0;

    [[nodiscard]] double std_dev() const noexcept {
        return std::sqrt(variance > 0.0 ? variance : 0.0);
    }
};

struct GPConfig {
    KernelType kernel = KernelType::Matern52;
    double lengthscale = 0.5;
    double signal_variance = 1.0;
    double noise_variance = 1e-6; // Applied in standardized y space when normalize_y == true
    bool normalize_y = true;
    bool use_ard = false;
    bool optimize_noise = false;
    double jitter = 1e-10;
    double min_lengthscale = 1e-2;
    double max_lengthscale = 10.0;
    double min_signal_variance = 1e-3;
    double max_signal_variance = 100.0;
    double min_noise_variance = 1e-8;
    double max_noise_variance = 1.0;
};

namespace detail::gp {

inline constexpr double kLog2Pi = 1.8378770664093454835606594728112;

template <typename Fn>
[[nodiscard]] inline decltype(auto) dispatch_kernel(KernelType type, Fn &&fn) {
    switch (type) {
    case KernelType::RBF:
        return std::forward<Fn>(fn)(kernel::RBF{});
    case KernelType::Matern32:
        return std::forward<Fn>(fn)(kernel::Matern32{});
    case KernelType::Matern52:
        return std::forward<Fn>(fn)(kernel::Matern52{});
    }
    return std::forward<Fn>(fn)(kernel::Matern52{});
}

[[nodiscard]] inline double scaled_sq_dist_iso(std::span<const double> a,
                                               std::span<const double> b,
                                               double inv_l2) noexcept {
    double d2 = 0.0;
    const std::size_t dim = a.size();
    for (std::size_t d = 0; d < dim; ++d) {
        const double diff = a[d] - b[d];
        d2 += diff * diff;
    }
    return d2 * inv_l2;
}

[[nodiscard]] inline double scaled_sq_dist_ard(std::span<const double> a,
                                               std::span<const double> b,
                                               std::span<const double> inv_l2) noexcept {
    double r2 = 0.0;
    const std::size_t dim = a.size();
    for (std::size_t d = 0; d < dim; ++d) {
        const double diff = a[d] - b[d];
        r2 += (diff * diff) * inv_l2[d];
    }
    return r2;
}

template <concepts::StationaryKernel KernelFn>
[[nodiscard]] inline std::vector<double> build_gram_matrix_with_kernel(
    const std::vector<std::vector<double>> &X,
    const GPKernelParams &p,
    const KernelFn &kern) {
    const std::size_t n = X.size();
    const std::size_t dim = X[0].size();
    std::vector<double> K(n * n, 0.0);
    const double diag_val = p.signal_variance + p.noise_variance;
    const bool ard = p.lengthscales.size() == dim;

    if (ard) {
        std::vector<double> inv_l2(dim);
        for (std::size_t d = 0; d < dim; ++d) {
            inv_l2[d] = 1.0 / (p.lengthscales[d] * p.lengthscales[d]);
        }
        for (std::size_t i = 0; i < n; ++i) {
            K[i * n + i] = diag_val;
            for (std::size_t j = 0; j < i; ++j) {
                const double r2 = scaled_sq_dist_ard(X[i], X[j], inv_l2);
                const double k_ij = kern(r2, p.signal_variance);
                K[i * n + j] = k_ij;
                K[j * n + i] = k_ij;
            }
        }
    } else {
        const double inv_l2 = 1.0 / (p.lengthscales[0] * p.lengthscales[0]);
        for (std::size_t i = 0; i < n; ++i) {
            K[i * n + i] = diag_val;
            for (std::size_t j = 0; j < i; ++j) {
                const double r2 = scaled_sq_dist_iso(X[i], X[j], inv_l2);
                const double k_ij = kern(r2, p.signal_variance);
                K[i * n + j] = k_ij;
                K[j * n + i] = k_ij;
            }
        }
    }
    return K;
}

template <concepts::StationaryKernel KernelFn>
[[nodiscard]] inline double fill_cross_covariance(const std::vector<std::vector<double>> &X,
                                                  std::span<const double> x,
                                                  const GPKernelParams &p,
                                                  std::span<const double> inv_l2_cache,
                                                  std::span<const double> alpha,
                                                  std::vector<double> &k_star,
                                                  const KernelFn &kern) noexcept {
    const std::size_t n = X.size();
    k_star.resize(n);
    double norm_mean = 0.0;
    if (inv_l2_cache.size() == x.size()) {
        for (std::size_t i = 0; i < n; ++i) {
            const double r2 = scaled_sq_dist_ard(X[i], x, inv_l2_cache);
            const double k_i = kern(r2, p.signal_variance);
            k_star[i] = k_i;
            norm_mean += k_i * alpha[i];
        }
    } else {
        const double inv_l2 = inv_l2_cache[0];
        for (std::size_t i = 0; i < n; ++i) {
            const double r2 = scaled_sq_dist_iso(X[i], x, inv_l2);
            const double k_i = kern(r2, p.signal_variance);
            k_star[i] = k_i;
            norm_mean += k_i * alpha[i];
        }
    }
    return norm_mean;
}

} // namespace detail::gp

/**
 * @brief Exact Gaussian Process regression surrogate with Cholesky inference,
 *        branch-free dispatched stationary kernels, and LML hyperparameter optimization.
 */
class GaussianProcess {
  public:
    explicit GaussianProcess(const GPConfig &config = {}) : config_(config) {
        validate_config(config_);
        state_.params.type = config_.kernel;
        state_.params.lengthscales = {config_.lengthscale};
        state_.params.signal_variance = config_.signal_variance;
        state_.params.noise_variance = config_.noise_variance;
    }

    static void validate_config(const GPConfig &cfg) {
        detail::require(cfg.lengthscale > 0.0 && std::isfinite(cfg.lengthscale),
                        "GPConfig: lengthscale must be finite and > 0");
        detail::require(cfg.signal_variance > 0.0 && std::isfinite(cfg.signal_variance),
                        "GPConfig: signal_variance must be finite and > 0");
        detail::require(cfg.noise_variance >= 0.0 && std::isfinite(cfg.noise_variance),
                        "GPConfig: noise_variance must be finite and >= 0");
        detail::require(cfg.jitter >= 0.0 && std::isfinite(cfg.jitter),
                        "GPConfig: jitter must be finite and >= 0");
        detail::require(cfg.min_lengthscale > 0.0 && cfg.min_lengthscale <= cfg.max_lengthscale,
                        "GPConfig: invalid lengthscale bounds");
        detail::require(cfg.min_signal_variance > 0.0 &&
                            cfg.min_signal_variance <= cfg.max_signal_variance,
                        "GPConfig: invalid signal_variance bounds");
        detail::require(cfg.min_noise_variance > 0.0 &&
                            cfg.min_noise_variance <= cfg.max_noise_variance,
                        "GPConfig: invalid noise_variance bounds");
    }

    /**
     * @brief Fits the Gaussian Process to training inputs @p X and scalar targets @p y.
     *
     * Provides the strong exception guarantee: if validation or Cholesky factorization fails,
     * the previous fitted state (if any) remains completely unchanged.
     */
    void fit(std::vector<std::vector<double>> X, std::vector<double> y) {
        detail::require(!X.empty(), "GaussianProcess::fit: X must be non-empty");
        detail::require(X.size() == y.size(),
                        "GaussianProcess::fit: X and y must have the same size");
        const std::size_t dim = X[0].size();
        detail::require(dim > 0, "GaussianProcess::fit: input dimension must be > 0");
        for (const auto &pt : X) {
            detail::require(pt.size() == dim,
                            "GaussianProcess::fit: all input points must share the same dimension");
            for (double coord : pt) {
                detail::require(std::isfinite(coord),
                                "GaussianProcess::fit: X coordinates must be finite");
            }
        }
        for (double val : y) {
            detail::require(std::isfinite(val), "GaussianProcess::fit: y values must be finite");
        }

        FittedState next;
        next.params = state_.params;
        next.X = std::move(X);
        next.y_raw = std::move(y);
        next.dim = dim;

        if (config_.use_ard) {
            if (next.params.lengthscales.size() != next.dim) {
                next.params.lengthscales.assign(next.dim, config_.lengthscale);
            }
        } else {
            if (next.params.lengthscales.empty()) {
                next.params.lengthscales = {config_.lengthscale};
            } else {
                next.params.lengthscales.resize(1);
            }
        }

        // Standardize targets for numerical stability across arbitrary objective scales.
        const std::size_t n = next.y_raw.size();
        next.y_norm.resize(n);
        if (config_.normalize_y) {
            double sum = 0.0;
            for (double v : next.y_raw) {
                sum += v;
            }
            next.y_mean = sum / static_cast<double>(n);

            double sq_sum = 0.0;
            for (double v : next.y_raw) {
                const double d = v - next.y_mean;
                sq_sum += d * d;
            }
            const double var = sq_sum / static_cast<double>(n);
            next.y_std = (var > 1e-24) ? std::sqrt(var) : 1.0;

            for (std::size_t i = 0; i < n; ++i) {
                next.y_norm[i] = (next.y_raw[i] - next.y_mean) / next.y_std;
            }
        } else {
            next.y_mean = 0.0;
            next.y_std = 1.0;
            next.y_norm = next.y_raw;
        }

        auto factor_opt = factorize(next.X, next.y_norm, next.params);
        detail::require(factor_opt.has_value(),
                        "GaussianProcess::fit: Cholesky factorization failed");

        next.chol = std::move(factor_opt->chol);
        next.alpha = std::move(factor_opt->alpha);
        next.inv_l2 = std::move(factor_opt->inv_l2);
        next.lml = factor_opt->lml;
        state_ = std::move(next);
    }

    /**
     * @brief Fits kernel hyperparameters by maximizing the log marginal likelihood (LML)
     *        in log-parameter space via multi-start coordinate pattern search.
     */
    void optimize_hyperparameters(std::mt19937 &rng, int n_restarts = 4, int local_iters = 35) {
        detail::require(is_fitted(), "GaussianProcess::optimize_hyperparameters: GP not fitted");
        detail::require(n_restarts >= 1,
                        "GaussianProcess::optimize_hyperparameters: n_restarts must be >= 1");
        detail::require(local_iters >= 0,
                        "GaussianProcess::optimize_hyperparameters: local_iters must be >= 0");

        const std::size_t n_len = config_.use_ard ? state_.dim : std::size_t{1};
        const std::size_t n_theta =
            n_len + 1 + (config_.optimize_noise ? std::size_t{1} : std::size_t{0});

        std::vector<double> lo(n_theta);
        std::vector<double> hi(n_theta);
        for (std::size_t i = 0; i < n_len; ++i) {
            lo[i] = std::log(config_.min_lengthscale);
            hi[i] = std::log(config_.max_lengthscale);
        }
        lo[n_len] = std::log(config_.min_signal_variance);
        hi[n_len] = std::log(config_.max_signal_variance);
        if (config_.optimize_noise) {
            lo[n_len + 1] = std::log(config_.min_noise_variance);
            hi[n_len + 1] = std::log(config_.max_noise_variance);
        }

        auto decode_params = [&](std::span<const double> theta) {
            GPKernelParams p;
            p.type = config_.kernel;
            p.lengthscales.resize(n_len);
            for (std::size_t i = 0; i < n_len; ++i) {
                p.lengthscales[i] = std::exp(std::clamp(theta[i], lo[i], hi[i]));
            }
            p.signal_variance = std::exp(std::clamp(theta[n_len], lo[n_len], hi[n_len]));
            p.noise_variance =
                config_.optimize_noise
                    ? std::exp(std::clamp(theta[n_len + 1], lo[n_len + 1], hi[n_len + 1]))
                    : state_.params.noise_variance;
            return p;
        };

        // Start 0: current parameters; remaining starts: LHS in log-hyperparameter box.
        std::vector<std::vector<double>> starts;
        starts.reserve(static_cast<std::size_t>(n_restarts));

        std::vector<double> current(n_theta);
        for (std::size_t i = 0; i < n_len; ++i) {
            const double l = (i < state_.params.lengthscales.size())
                                 ? state_.params.lengthscales[i]
                                 : state_.params.lengthscales[0];
            current[i] = std::clamp(std::log(l), lo[i], hi[i]);
        }
        current[n_len] = std::clamp(std::log(state_.params.signal_variance), lo[n_len], hi[n_len]);
        if (config_.optimize_noise) {
            current[n_len + 1] = std::clamp(
                std::log(std::max(state_.params.noise_variance, config_.min_noise_variance)),
                lo[n_len + 1], hi[n_len + 1]);
        }
        starts.push_back(current);

        if (n_restarts > 1) {
            const auto lhs = sampling::latin_hypercube(static_cast<std::size_t>(n_restarts - 1),
                                                       n_theta, rng);
            for (const auto &u : lhs) {
                std::vector<double> pt(n_theta);
                for (std::size_t j = 0; j < n_theta; ++j) {
                    pt[j] = lo[j] + u[j] * (hi[j] - lo[j]);
                }
                starts.push_back(std::move(pt));
            }
        }

        std::vector<double> best_theta = current;
        detail::gp::dispatch_kernel(config_.kernel, [&](const auto &kern) {
            auto eval_lml = [&](std::span<const double> theta) -> double {
                return compute_lml_with_kernel(decode_params(theta), kern);
            };

            double best_lml = eval_lml(best_theta);

            for (auto theta : starts) {
                double val = eval_lml(theta);
                std::vector<double> step(n_theta);
                for (std::size_t j = 0; j < n_theta; ++j) {
                    step[j] = 0.25 * (hi[j] - lo[j]);
                }

                for (int iter = 0; iter < local_iters; ++iter) {
                    bool improved = false;
                    for (std::size_t j = 0; j < n_theta; ++j) {
                        if (step[j] <= 1e-3) {
                            continue;
                        }
                        const double orig = theta[j];
                        const double plus = std::min(hi[j], orig + step[j]);
                        if (plus != orig) {
                            theta[j] = plus;
                            const double v_plus = eval_lml(theta);
                            if (v_plus > val) {
                                val = v_plus;
                                improved = true;
                                continue;
                            }
                        }
                        const double minus = std::max(lo[j], orig - step[j]);
                        if (minus != orig) {
                            theta[j] = minus;
                            const double v_minus = eval_lml(theta);
                            if (v_minus > val) {
                                val = v_minus;
                                improved = true;
                                continue;
                            }
                        }
                        theta[j] = orig;
                    }
                    if (!improved) {
                        double max_step = 0.0;
                        for (double &s : step) {
                            s *= 0.5;
                            max_step = std::max(max_step, s);
                        }
                        if (max_step <= 1e-3) {
                            break;
                        }
                    }
                }

                if (val > best_lml) {
                    best_lml = val;
                    best_theta = std::move(theta);
                }
            }
        });

        GPKernelParams optimized = decode_params(best_theta);
        if (auto factor_opt = factorize(state_.X, state_.y_norm, optimized);
            factor_opt.has_value()) {
            state_.params = std::move(optimized);
            state_.chol = std::move(factor_opt->chol);
            state_.alpha = std::move(factor_opt->alpha);
            state_.inv_l2 = std::move(factor_opt->inv_l2);
            state_.lml = factor_opt->lml;
        }
    }

    /**
     * @brief Zero-allocation posterior prediction using caller-owned scratch buffers.
     */
    [[nodiscard]] GPPrediction predict_with_scratch(std::span<const double> x,
                                                    std::vector<double> &k_star,
                                                    std::vector<double> &v_scratch) const {
        detail::require(is_fitted(), "GaussianProcess::predict: GP is not fitted");
        detail::require(x.size() == state_.dim, "GaussianProcess::predict: input dimension mismatch");

        const std::size_t n = state_.X.size();
        const double norm_mean =
            detail::gp::dispatch_kernel(state_.params.type, [&](const auto &kern) {
                return detail::gp::fill_cross_covariance(state_.X, x, state_.params, state_.inv_l2,
                                                         state_.alpha, k_star, kern);
            });

        linalg::solve_lower_triangular(n, state_.chol.L, k_star, v_scratch);
        double v_sq = 0.0;
        for (double vi : v_scratch) {
            v_sq += vi * vi;
        }

        const double norm_var = std::max(0.0, state_.params.signal_variance - v_sq);
        return GPPrediction{
            state_.y_mean + state_.y_std * norm_mean,
            (state_.y_std * state_.y_std) * norm_var,
        };
    }

    /**
     * @brief Posterior predictive mean and variance at query point @p x.
     */
    [[nodiscard]] GPPrediction predict(std::span<const double> x) const {
        std::vector<double> k_star;
        std::vector<double> v_scratch;
        return predict_with_scratch(x, k_star, v_scratch);
    }

    [[nodiscard]] bool is_fitted() const noexcept { return !state_.chol.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return state_.X.size(); }
    [[nodiscard]] std::size_t dimension() const noexcept { return state_.dim; }
    [[nodiscard]] double log_marginal_likelihood() const noexcept { return state_.lml; }
    [[nodiscard]] const GPKernelParams &params() const noexcept { return state_.params; }
    [[nodiscard]] const GPConfig &config() const noexcept { return config_; }

  private:
    struct Factorization {
        linalg::CholeskyFactor chol{};
        std::vector<double> alpha{};
        std::vector<double> inv_l2{};
        double lml = -std::numeric_limits<double>::infinity();
    };

    struct FittedState {
        GPKernelParams params{};
        std::vector<std::vector<double>> X{};
        std::vector<double> y_raw{};
        std::vector<double> y_norm{};
        std::size_t dim = 0;
        double y_mean = 0.0;
        double y_std = 1.0;
        linalg::CholeskyFactor chol{};
        std::vector<double> alpha{};
        std::vector<double> inv_l2{};
        double lml = -std::numeric_limits<double>::infinity();
    };

    template <concepts::StationaryKernel KernelFn>
    [[nodiscard]] double compute_lml_with_kernel(const GPKernelParams &p,
                                                 const KernelFn &kern) const {
        const std::size_t n = state_.X.size();
        const auto K = detail::gp::build_gram_matrix_with_kernel(state_.X, p, kern);
        const auto chol_opt = linalg::cholesky_decompose_with_jitter(n, K, config_.jitter);
        if (!chol_opt.has_value()) {
            return -std::numeric_limits<double>::infinity();
        }
        const auto alpha = linalg::cholesky_solve(*chol_opt, state_.y_norm);
        double data_fit = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            data_fit += state_.y_norm[i] * alpha[i];
        }
        const double log_det = linalg::cholesky_log_determinant(*chol_opt);
        const double lml =
            -0.5 * data_fit - 0.5 * log_det - 0.5 * static_cast<double>(n) * detail::gp::kLog2Pi;
        return std::isfinite(lml) ? lml : -std::numeric_limits<double>::infinity();
    }

    [[nodiscard]] std::optional<Factorization> factorize(
        const std::vector<std::vector<double>> &X,
        const std::vector<double> &y_norm,
        const GPKernelParams &p) const {
        const std::size_t n = X.size();
        const auto K = detail::gp::dispatch_kernel(p.type, [&](const auto &kern) {
            return detail::gp::build_gram_matrix_with_kernel(X, p, kern);
        });
        auto chol_opt = linalg::cholesky_decompose_with_jitter(n, K, config_.jitter);
        if (!chol_opt.has_value()) {
            return std::nullopt;
        }
        Factorization out;
        out.chol = std::move(*chol_opt);
        out.alpha = linalg::cholesky_solve(out.chol, y_norm);
        out.inv_l2.resize(p.lengthscales.size());
        for (std::size_t i = 0; i < p.lengthscales.size(); ++i) {
            out.inv_l2[i] = 1.0 / (p.lengthscales[i] * p.lengthscales[i]);
        }
        double data_fit = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            data_fit += y_norm[i] * out.alpha[i];
        }
        const double log_det = linalg::cholesky_log_determinant(out.chol);
        out.lml =
            -0.5 * data_fit - 0.5 * log_det - 0.5 * static_cast<double>(n) * detail::gp::kLog2Pi;
        return out;
    }

    GPConfig config_{};
    FittedState state_{};
};

} // namespace gacha
