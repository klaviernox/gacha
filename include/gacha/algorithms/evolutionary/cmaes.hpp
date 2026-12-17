#pragma once

#include "../../core/batch_eval.hpp"
#include "../../core/bounds.hpp"
#include "../../core/concepts.hpp"
#include "../../core/observer.hpp"
#include "../../core/result.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/continuous.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace gacha {

struct CMAESConfig : RunOptions {
    int population_size = 0;   // <= 0 auto-selects 4 + floor(3 * ln(dim))
    double initial_sigma = 0.0; // <= 0 auto-selects 0.3 * average coordinate span
    double min_sigma = 1e-12;
    ContinuousBounds bounds{};

    CMAESConfig() noexcept {
        max_epochs = 400;
        patience = 50;
    }
};

namespace detail::cmaes {

/**
 * @brief Cyclic Jacobi eigendecomposition for an n x n real symmetric matrix A.
 *        Produces eigenvalues d and orthonormal eigenvector columns B (A = B * diag(d) * B^T).
 */
inline void symmetric_eigen_jacobi(int n,
                                   std::vector<double> a,
                                   std::vector<double> &eigenvalues,
                                   std::vector<double> &eigenvectors) {
    const std::size_t sn = static_cast<std::size_t>(n);
    eigenvectors.assign(sn * sn, 0.0);
    for (int i = 0; i < n; ++i) {
        eigenvectors[static_cast<std::size_t>(i) * sn + static_cast<std::size_t>(i)] = 1.0;
    }

    const int max_sweeps = std::max(30, n * 10);
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off_diag_max = 0.0;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const std::size_t sp = static_cast<std::size_t>(p);
                const std::size_t sq = static_cast<std::size_t>(q);
                const double apq = a[sp * sn + sq];
                off_diag_max = std::max(off_diag_max, std::abs(apq));
                if (std::abs(apq) <= 1e-15) {
                    continue;
                }

                const double app = a[sp * sn + sp];
                const double aqq = a[sq * sn + sq];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                                     ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                     : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                a[sp * sn + sp] = app - t * apq;
                a[sq * sn + sq] = aqq + t * apq;
                a[sp * sn + sq] = 0.0;
                a[sq * sn + sp] = 0.0;

                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) {
                        continue;
                    }
                    const std::size_t sr = static_cast<std::size_t>(r);
                    const double arp = a[sr * sn + sp];
                    const double arq = a[sr * sn + sq];
                    const double new_rp = c * arp - s * arq;
                    const double new_rq = s * arp + c * arq;
                    a[sr * sn + sp] = new_rp;
                    a[sp * sn + sr] = new_rp;
                    a[sr * sn + sq] = new_rq;
                    a[sq * sn + sr] = new_rq;
                }

                for (int r = 0; r < n; ++r) {
                    const std::size_t sr = static_cast<std::size_t>(r);
                    const double vrp = eigenvectors[sr * sn + sp];
                    const double vrq = eigenvectors[sr * sn + sq];
                    eigenvectors[sr * sn + sp] = c * vrp - s * vrq;
                    eigenvectors[sr * sn + sq] = s * vrp + c * vrq;
                }
            }
        }
        if (off_diag_max <= 1e-13) {
            break;
        }
    }

    eigenvalues.resize(sn);
    for (int i = 0; i < n; ++i) {
        const std::size_t si = static_cast<std::size_t>(i);
        eigenvalues[si] = a[si * sn + si];
    }
}

} // namespace detail::cmaes

/**
 * @brief Covariance Matrix Adaptation Evolution Strategy ((mu/mu_W, lambda)-CMA-ES)
 *        for continuous black-box minimization.
 */
class CMAES {
  public:
    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires (concepts::ContinuousObjective<EvalFn> ||
                  concepts::BatchEvaluator<EvalFn, std::vector<double>>) &&
                 concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<double>, double>>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        double init_low,
        double init_high,
        EvalFn &&fitness,
        const CMAESConfig &config = {},
        ObserverFn &&observer = {}) {
        const encoding::ContinuousSpace space{dimension, init_low, init_high, config.bounds};
        space.validate();

        const int n = dimension;
        const std::size_t sn = static_cast<std::size_t>(n);
        const int lambda = (config.population_size > 0)
                               ? config.population_size
                               : (4 + static_cast<int>(std::floor(3.0 * std::log(static_cast<double>(n)))));
        detail::require(lambda >= 4, "CMAES: population_size (lambda) must be >= 4");
        detail::require(config.min_sigma > 0.0, "CMAES: min_sigma must be > 0");

        const int mu = std::max(1, lambda / 2);
        std::vector<double> weights(static_cast<std::size_t>(mu));
        double w_sum = 0.0;
        for (int i = 0; i < mu; ++i) {
            weights[static_cast<std::size_t>(i)] =
                std::log(static_cast<double>(mu) + 0.5) - std::log(static_cast<double>(i + 1));
            w_sum += weights[static_cast<std::size_t>(i)];
        }
        double w_sq_sum = 0.0;
        for (double &w : weights) {
            w /= w_sum;
            w_sq_sum += w * w;
        }
        const double mu_eff = 1.0 / w_sq_sum;

        // Strategy parameter settings (Hansen)
        const double dn = static_cast<double>(n);
        const double cc = (4.0 + mu_eff / dn) / (dn + 4.0 + 2.0 * mu_eff / dn);
        const double cs = (mu_eff + 2.0) / (dn + mu_eff + 5.0);
        const double c1 = 2.0 / ((dn + 1.3) * (dn + 1.3) + mu_eff);
        const double cmu = std::min(
            1.0 - c1,
            2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((dn + 2.0) * (dn + 2.0) + mu_eff));
        const double damps =
            1.0 + 2.0 * std::max(0.0, std::sqrt((mu_eff - 1.0) / (dn + 1.0)) - 1.0) + cs;
        const double chi_n = std::sqrt(dn) * (1.0 - 1.0 / (4.0 * dn) + 1.0 / (21.0 * dn * dn));

        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);
        std::normal_distribution<double> norm_dist(0.0, 1.0);

        // Initialize mean in search space and initial step size sigma
        std::vector<double> mean(sn);
        double avg_span = 0.0;
        for (int d = 0; d < n; ++d) {
            const std::size_t sd = static_cast<std::size_t>(d);
            const double lo = space.low_at(sd);
            const double hi = space.high_at(sd);
            std::uniform_real_distribution<double> udist(lo, hi);
            mean[sd] = udist(rng);
            avg_span += (hi - lo);
        }
        apply_bounds(mean, space.bounds);
        avg_span /= dn;
        double sigma = (config.initial_sigma > 0.0) ? config.initial_sigma
                                                    : std::max(1e-6, 0.3 * avg_span);

        std::vector<double> pc(sn, 0.0);
        std::vector<double> ps(sn, 0.0);
        std::vector<double> B(sn * sn, 0.0);
        std::vector<double> C(sn * sn, 0.0);
        std::vector<double> D(sn, 1.0);
        std::vector<double> inv_sqrt_C(sn * sn, 0.0);
        for (int i = 0; i < n; ++i) {
            const std::size_t si = static_cast<std::size_t>(i);
            B[si * sn + si] = 1.0;
            C[si * sn + si] = 1.0;
            inv_sqrt_C[si * sn + si] = 1.0;
        }

        const int eig_period =
            std::max(1, static_cast<int>(std::floor(1.0 / ((c1 + cmu) * dn * 10.0))));

        std::vector<std::vector<double>> arx(static_cast<std::size_t>(lambda),
                                             std::vector<double>(sn));
        std::vector<double> z_vec(sn);
        std::vector<double> y_mat(static_cast<std::size_t>(mu) * sn);
        std::vector<double> norm_w(static_cast<std::size_t>(mu));
        std::vector<double> inv_D(sn);
        std::vector<double> scores(static_cast<std::size_t>(lambda));
        std::vector<int> order(static_cast<std::size_t>(lambda));

        double best_score = std::numeric_limits<double>::infinity();
        std::vector<double> best_pos = mean;

        int total_epochs = 0;
        std::vector<double> history;
        std::vector<std::size_t> history_evals;
        if (config.record_history && config.max_epochs > 0) {
            history.reserve(static_cast<std::size_t>(config.max_epochs));
            history_evals.reserve(static_cast<std::size_t>(config.max_epochs));
        }

        std::vector<double> old_mean(sn);
        std::vector<double> mean_shift(sn);
        std::vector<double> eigenvals;

        for (int epoch = 1; !tracker.epoch_limit_reached(epoch - 1); ++epoch) {
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            if (sigma <= 0.0 || sigma < config.min_sigma || !std::isfinite(sigma) || sigma > 1e12) {
                tracker.set_stop_reason(StopReason::ConditionMet);
                break;
            }
            total_epochs = epoch;
            const double prev_best = best_score;

            // 1. Sample lambda offspring: x_k = mean + sigma * B * (D .* z_k)
            int active_lambda = lambda;
            if (config.max_evals > 0) {
                const std::size_t rem =
                    (config.max_evals > tracker.eval_count())
                        ? (config.max_evals - tracker.eval_count())
                        : 0;
                active_lambda = std::min<int>(lambda, static_cast<int>(rem));
                if (active_lambda <= 0) {
                    tracker.set_stop_reason(StopReason::MaxEvals);
                    break;
                }
            }

            for (int k = 0; k < active_lambda; ++k) {
                const std::size_t sk = static_cast<std::size_t>(k);
                for (int d = 0; d < n; ++d) {
                    const std::size_t sd = static_cast<std::size_t>(d);
                    z_vec[sd] = D[sd] * norm_dist(rng);
                }
                for (int i = 0; i < n; ++i) {
                    const std::size_t si = static_cast<std::size_t>(i);
                    double step = 0.0;
                    for (int j = 0; j < n; ++j) {
                        const std::size_t sj = static_cast<std::size_t>(j);
                        step += B[si * sn + sj] * z_vec[sj];
                    }
                    arx[sk][si] = mean[si] + sigma * step;
                }
                detail::apply_bounds_unchecked(arx[sk], space.bounds);
            }

            // 2. Evaluate batch (single or parallel/vectorized)
            std::span<const std::vector<double>> batch_span(
                arx.data(), static_cast<std::size_t>(active_lambda));
            evaluate_batch(fitness, batch_span, scores, tracker);

            order.resize(static_cast<std::size_t>(active_lambda));
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return scores[static_cast<std::size_t>(a)] < scores[static_cast<std::size_t>(b)];
            });

            const std::size_t best_k = static_cast<std::size_t>(order.front());
            if (scores[best_k] < best_score) {
                best_score = scores[best_k];
                best_pos = arx[best_k];
            }

            if (config.record_history) {
                history.push_back(best_score);
                history_evals.push_back(tracker.eval_count());
            }
            if constexpr (!is_noop_observer_v<ObserverFn>) {
                observer(EpochSnapshot<std::vector<double>, double>{
                    epoch, tracker.eval_count(), best_score, best_pos, batch_span});
            }

            const bool is_first = (epoch == 1);
            if (is_first) {
                tracker.mark_improved(epoch);
                if (detail::is_target_reached(best_score, config.target_score,
                                              concepts::LessComparator{})) {
                    tracker.set_stop_reason(StopReason::TargetReached);
                    break;
                }
                if (tracker.budget_exhausted()) {
                    tracker.set_stop_reason(StopReason::MaxEvals);
                    break;
                }
                if (tracker.epoch_limit_reached(epoch)) {
                    tracker.set_stop_reason(StopReason::MaxEpochs);
                    break;
                }
            } else if (tracker.update_epoch(epoch, best_score, prev_best,
                                            concepts::LessComparator{})) {
                break;
            }

            // 3. Recombine weighted mean from top mu_eff individuals
            const int active_mu = std::min(mu, active_lambda);
            old_mean = mean;
            std::ranges::fill(mean, 0.0);
            double active_w_sum = 0.0;
            for (int i = 0; i < active_mu; ++i) {
                active_w_sum += weights[static_cast<std::size_t>(i)];
            }
            for (int i = 0; i < active_mu; ++i) {
                const std::size_t idx = static_cast<std::size_t>(order[static_cast<std::size_t>(i)]);
                const double w = weights[static_cast<std::size_t>(i)] / active_w_sum;
                for (int d = 0; d < n; ++d) {
                    const std::size_t sd = static_cast<std::size_t>(d);
                    mean[sd] += w * arx[idx][sd];
                }
            }

            for (int d = 0; d < n; ++d) {
                const std::size_t sd = static_cast<std::size_t>(d);
                mean_shift[sd] = (mean[sd] - old_mean[sd]) / sigma;
            }

            // 4. Update evolution paths p_sigma and p_c
            const double cs_scale = std::sqrt(cs * (2.0 - cs) * mu_eff);
            double ps_norm2 = 0.0;
            for (int i = 0; i < n; ++i) {
                const std::size_t si = static_cast<std::size_t>(i);
                double inv_c_shift = 0.0;
                for (int j = 0; j < n; ++j) {
                    inv_c_shift +=
                        inv_sqrt_C[si * sn + static_cast<std::size_t>(j)] * mean_shift[static_cast<std::size_t>(j)];
                }
                ps[si] = (1.0 - cs) * ps[si] + cs_scale * inv_c_shift;
                ps_norm2 += ps[si] * ps[si];
            }
            const double ps_norm = std::sqrt(ps_norm2);
            const double expected_decay =
                std::sqrt(1.0 - std::pow(1.0 - cs, 2.0 * static_cast<double>(epoch)));
            const double hsig =
                ((ps_norm / expected_decay) / chi_n < (1.4 + 2.0 / (dn + 1.0))) ? 1.0 : 0.0;

            const double cc_scale = std::sqrt(cc * (2.0 - cc) * mu_eff);
            for (int i = 0; i < n; ++i) {
                const std::size_t si = static_cast<std::size_t>(i);
                pc[si] = (1.0 - cc) * pc[si] + hsig * cc_scale * mean_shift[si];
            }

            // 5. Adapt covariance matrix C (rank-1 + rank-mu)
            const double delta_hsig = (1.0 - hsig) * cc * (2.0 - cc);
            const double base_decay = 1.0 - c1 - cmu + c1 * delta_hsig;
            const double inv_sigma = 1.0 / sigma;
            const double inv_w_sum = 1.0 / active_w_sum;

            for (int k = 0; k < active_mu; ++k) {
                const std::size_t sk = static_cast<std::size_t>(k);
                const std::size_t idx = static_cast<std::size_t>(order[sk]);
                norm_w[sk] = weights[sk] * inv_w_sum;
                const std::size_t row = sk * sn;
                for (int d = 0; d < n; ++d) {
                    const std::size_t sd = static_cast<std::size_t>(d);
                    y_mat[row + sd] = (arx[idx][sd] - old_mean[sd]) * inv_sigma;
                }
            }

            for (int i = 0; i < n; ++i) {
                const std::size_t si = static_cast<std::size_t>(i);
                for (int j = i; j < n; ++j) {
                    const std::size_t sj = static_cast<std::size_t>(j);
                    double rank_mu_term = 0.0;
                    for (int k = 0; k < active_mu; ++k) {
                        const std::size_t sk = static_cast<std::size_t>(k);
                        const std::size_t row = sk * sn;
                        rank_mu_term += norm_w[sk] * y_mat[row + si] * y_mat[row + sj];
                    }
                    const double cij = base_decay * C[si * sn + sj] + c1 * pc[si] * pc[sj] +
                                       cmu * rank_mu_term;
                    C[si * sn + sj] = cij;
                    C[sj * sn + si] = cij;
                }
            }

            // 6. Adapt step-size sigma
            sigma *= std::exp((cs / damps) * (ps_norm / chi_n - 1.0));

            // 7. Periodically update B, D, and C^{-1/2} via Jacobi eigendecomposition
            if (epoch % eig_period == 0) {
                detail::cmaes::symmetric_eigen_jacobi(n, C, eigenvals, B);
                for (int i = 0; i < n; ++i) {
                    const std::size_t si = static_cast<std::size_t>(i);
                    D[si] = std::sqrt(std::max(1e-20, eigenvals[si]));
                    inv_D[si] = 1.0 / D[si];
                }
                for (int i = 0; i < n; ++i) {
                    const std::size_t si = static_cast<std::size_t>(i);
                    for (int j = i; j < n; ++j) {
                        const std::size_t sj = static_cast<std::size_t>(j);
                        double s = 0.0;
                        for (int k = 0; k < n; ++k) {
                            const std::size_t sk = static_cast<std::size_t>(k);
                            s += B[si * sn + sk] * inv_D[sk] * B[sj * sn + sk];
                        }
                        inv_sqrt_C[si * sn + sj] = s;
                        inv_sqrt_C[sj * sn + si] = s;
                    }
                }
            }
        }

        return OptimizationResult<std::vector<double>, double>{best_score,
                                                             std::move(best_pos),
                                                             tracker.converged_step(),
                                                             total_epochs,
                                                             tracker.eval_count(),
                                                             tracker.elapsed_ms(),
                                                             tracker.stop_reason(),
                                                             std::move(history),
                                                             std::move(history_evals)};
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires (concepts::ContinuousObjective<EvalFn> ||
                  concepts::BatchEvaluator<EvalFn, std::vector<double>>) &&
                 concepts::EpochObserver<ObserverFn, EpochSnapshot<std::vector<double>, double>>
    static OptimizationResult<std::vector<double>, double> solve_continuous(
        int dimension,
        const ContinuousBounds &bounds,
        EvalFn &&fitness,
        const CMAESConfig &config = {},
        ObserverFn &&observer = {}) {
        CMAESConfig eff = config;
        eff.bounds = bounds;
        return solve_continuous(dimension,
                                bounds.low,
                                bounds.high,
                                std::forward<EvalFn>(fitness),
                                eff,
                                std::forward<ObserverFn>(observer));
    }
};

} // namespace gacha
