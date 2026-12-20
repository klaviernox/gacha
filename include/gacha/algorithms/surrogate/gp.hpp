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
    double noise_variance = 1e-6;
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
        params_.type = config_.kernel;
        params_.lengthscales = {config_.lengthscale};
        params_.signal_variance = config_.signal_variance;
        params_.noise_variance = config_.noise_variance;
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
        }
        for (double val : y) {
            detail::require(std::isfinite(val), "GaussianProcess::fit: y values must be finite");
        }

        X_ = std::move(X);
        y_raw_ = std::move(y);
        dim_ = dim;

        if (config_.use_ard) {
            if (params_.lengthscales.size() != dim_) {
                params_.lengthscales.assign(dim_, config_.lengthscale);
            }
        } else {
            if (params_.lengthscales.empty()) {
                params_.lengthscales = {config_.lengthscale};
            } else {
                params_.lengthscales.resize(1);
            }
        }

        // Standardize targets for numerical stability across arbitrary objective scales.
        const std::size_t n = y_raw_.size();
        y_norm_.resize(n);
        if (config_.normalize_y) {
            double sum = 0.0;
            for (double v : y_raw_) {
                sum += v;
            }
            y_mean_ = sum / static_cast<double>(n);

            double sq_sum = 0.0;
            for (double v : y_raw_) {
                const double d = v - y_mean_;
                sq_sum += d * d;
            }
            const double var = sq_sum / static_cast<double>(n);
            y_std_ = (var > 1e-24) ? std::sqrt(var) : 1.0;

            for (std::size_t i = 0; i < n; ++i) {
                y_norm_[i] = (y_raw_[i] - y_mean_) / y_std_;
            }
        } else {
            y_mean_ = 0.0;
            y_std_ = 1.0;
            y_norm_ = y_raw_;
        }

        const bool ok = rebuild_cholesky(params_);
        detail::require(ok, "GaussianProcess::fit: Cholesky factorization failed");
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

        const std::size_t n_len = config_.use_ard ? dim_ : std::size_t{1};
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
                    : params_.noise_variance;
            return p;
        };

        // Start 0: current parameters; remaining starts: LHS in log-hyperparameter box.
        std::vector<std::vector<double>> starts;
        starts.reserve(static_cast<std::size_t>(n_restarts));

        std::vector<double> current(n_theta);
        for (std::size_t i = 0; i < n_len; ++i) {
            const double l = (i < params_.lengthscales.size()) ? params_.lengthscales[i]
                                                               : params_.lengthscales[0];
            current[i] = std::clamp(std::log(l), lo[i], hi[i]);
        }
        current[n_len] = std::clamp(std::log(params_.signal_variance), lo[n_len], hi[n_len]);
        if (config_.optimize_noise) {
            current[n_len + 1] =
                std::clamp(std::log(std::max(params_.noise_variance, config_.min_noise_variance)),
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

        const GPKernelParams optimized = decode_params(best_theta);
        if (rebuild_cholesky(optimized)) {
            params_ = optimized;
        }
    }

    /**
     * @brief Zero-allocation posterior prediction using caller-owned scratch buffers.
     */
    [[nodiscard]] GPPrediction predict_with_scratch(std::span<const double> x,
                                                    std::vector<double> &k_star,
                                                    std::vector<double> &v_scratch) const {
        detail::require(is_fitted(), "GaussianProcess::predict: GP is not fitted");
        detail::require(x.size() == dim_, "GaussianProcess::predict: input dimension mismatch");

        const std::size_t n = X_.size();
        const double norm_mean = detail::gp::dispatch_kernel(params_.type, [&](const auto &kern) {
            return detail::gp::fill_cross_covariance(X_, x, params_, inv_l2_, alpha_, k_star, kern);
        });

        linalg::solve_lower_triangular(n, chol_.L, k_star, v_scratch);
        double v_sq = 0.0;
        for (double vi : v_scratch) {
            v_sq += vi * vi;
        }

        const double norm_var = std::max(0.0, params_.signal_variance - v_sq);
        return GPPrediction{
            y_mean_ + y_std_ * norm_mean,
            (y_std_ * y_std_) * norm_var,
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

    [[nodiscard]] bool is_fitted() const noexcept { return !chol_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return X_.size(); }
    [[nodiscard]] std::size_t dimension() const noexcept { return dim_; }
    [[nodiscard]] double log_marginal_likelihood() const noexcept { return lml_; }
    [[nodiscard]] const GPKernelParams &params() const noexcept { return params_; }
    [[nodiscard]] const GPConfig &config() const noexcept { return config_; }

  private:
    template <concepts::StationaryKernel KernelFn>
    [[nodiscard]] double compute_lml_with_kernel(const GPKernelParams &p,
                                                 const KernelFn &kern) const {
        const std::size_t n = X_.size();
        const auto K = detail::gp::build_gram_matrix_with_kernel(X_, p, kern);
        const auto chol_opt = linalg::cholesky_decompose_with_jitter(n, K, config_.jitter);
        if (!chol_opt.has_value()) {
            return -std::numeric_limits<double>::infinity();
        }
        const auto alpha = linalg::cholesky_solve(*chol_opt, y_norm_);
        double data_fit = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            data_fit += y_norm_[i] * alpha[i];
        }
        const double log_det = linalg::cholesky_log_determinant(*chol_opt);
        const double lml =
            -0.5 * data_fit - 0.5 * log_det - 0.5 * static_cast<double>(n) * detail::gp::kLog2Pi;
        return std::isfinite(lml) ? lml : -std::numeric_limits<double>::infinity();
    }

    [[nodiscard]] bool rebuild_cholesky(const GPKernelParams &p) {
        const std::size_t n = X_.size();
        const auto K = detail::gp::dispatch_kernel(p.type, [&](const auto &kern) {
            return detail::gp::build_gram_matrix_with_kernel(X_, p, kern);
        });
        const auto chol_opt = linalg::cholesky_decompose_with_jitter(n, K, config_.jitter);
        if (!chol_opt.has_value()) {
            return false;
        }
        chol_ = *chol_opt;
        alpha_ = linalg::cholesky_solve(chol_, y_norm_);
        inv_l2_.resize(p.lengthscales.size());
        for (std::size_t i = 0; i < p.lengthscales.size(); ++i) {
            inv_l2_[i] = 1.0 / (p.lengthscales[i] * p.lengthscales[i]);
        }
        double data_fit = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            data_fit += y_norm_[i] * alpha_[i];
        }
        const double log_det = linalg::cholesky_log_determinant(chol_);
        lml_ = -0.5 * data_fit - 0.5 * log_det - 0.5 * static_cast<double>(n) * detail::gp::kLog2Pi;
        return true;
    }

    GPConfig config_{};
    GPKernelParams params_{};
    std::vector<std::vector<double>> X_{};
    std::vector<double> y_raw_{};
    std::vector<double> y_norm_{};
    std::size_t dim_ = 0;
    double y_mean_ = 0.0;
    double y_std_ = 1.0;
    linalg::CholeskyFactor chol_{};
    std::vector<double> alpha_{};
    std::vector<double> inv_l2_{};
    double lml_ = -std::numeric_limits<double>::infinity();
};

} // namespace gacha
