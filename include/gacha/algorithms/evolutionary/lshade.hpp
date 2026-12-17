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
#include <span>
#include <utility>
#include <vector>

namespace gacha {

struct LSHADEConfig : RunOptions {
    int population_size = 0;      // Initial NP (<= 0 auto-selects 18 * dim)
    int min_population_size = 4;  // Final NP after linear population size reduction
    int memory_size = 5;          // Historical memory size H
    double archive_rate = 1.4;    // External archive capacity ratio |A| / NP
    double p_best_rate = 0.11;    // Top p fraction for current-to-pbest/1
    ContinuousBounds bounds{};

    LSHADEConfig() noexcept {
        max_epochs = 400;
        patience = 60;
    }
};

/**
 * @brief Success-History based Adaptive Differential Evolution with Linear Population Size
 *        Reduction (L-SHADE) for continuous black-box minimization.
 */
class LSHADE {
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
        const LSHADEConfig &config = {},
        ObserverFn &&observer = {}) {
        const encoding::ContinuousSpace space{dimension, init_low, init_high, config.bounds};
        space.validate();

        const int init_np = (config.population_size > 0)
                                ? config.population_size
                                : std::max(18, 18 * dimension);
        detail::require(init_np >= 4 && config.min_population_size >= 4 &&
                            config.min_population_size <= init_np,
                        "LSHADE: invalid population_size or min_population_size");
        detail::require(config.memory_size >= 1, "LSHADE: memory_size must be >= 1");
        detail::require(config.p_best_rate > 0.0 && config.p_best_rate <= 1.0,
                        "LSHADE: p_best_rate must be in (0, 1]");
        detail::require(config.archive_rate >= 0.0, "LSHADE: archive_rate must be >= 0");

        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
        std::uniform_int_distribution<int> dim_dist(0, dimension - 1);
        std::uniform_int_distribution<int> mem_dist(0, config.memory_size - 1);
        std::cauchy_distribution<double> cauchy_dist(0.0, 0.1);
        std::normal_distribution<double> norm_dist(0.0, 0.1);

        std::vector<std::vector<double>> pop(static_cast<std::size_t>(init_np),
                                             std::vector<double>(static_cast<std::size_t>(dimension)));
        for (int i = 0; i < init_np; ++i) {
            encoding::sample_continuous(pop[static_cast<std::size_t>(i)], space, rng);
        }
        const std::size_t init_eval_n =
            (config.max_evals > 0 && config.max_evals < static_cast<std::size_t>(init_np))
                ? config.max_evals
                : static_cast<std::size_t>(init_np);
        std::vector<double> scores(static_cast<std::size_t>(init_np),
                                   std::numeric_limits<double>::infinity());
        {
            std::vector<double> init_scores;
            evaluate_batch(fitness,
                           std::span<const std::vector<double>>(pop.data(), init_eval_n),
                           init_scores,
                           tracker);
            for (std::size_t i = 0; i < init_eval_n; ++i) {
                scores[i] = init_scores[i];
            }
        }

        double best_score = std::numeric_limits<double>::infinity();
        std::vector<double> best_pos = pop[0];
        for (std::size_t i = 0; i < init_eval_n; ++i) {
            if (i == 0 || scores[i] < best_score) {
                best_score = scores[i];
                best_pos = pop[i];
            }
        }

        std::vector<double> mem_f(static_cast<std::size_t>(config.memory_size), 0.5);
        std::vector<double> mem_cr(static_cast<std::size_t>(config.memory_size), 0.5);
        int mem_ptr = 0;

        std::vector<std::vector<double>> archive;
        archive.reserve(static_cast<std::size_t>(std::ceil(config.archive_rate * init_np)));

        std::vector<std::vector<double>> trials(
            static_cast<std::size_t>(init_np),
            std::vector<double>(static_cast<std::size_t>(dimension)));
        std::vector<double> trial_scores;
        std::vector<double> sf_list;
        std::vector<double> scr_list;
        std::vector<double> df_list;
        std::vector<double> f_used;
        std::vector<double> cr_used;
        std::vector<int> order;

        int total_epochs = 0;
        std::vector<double> history;
        std::vector<std::size_t> history_evals;
        if (config.record_history && config.max_epochs > 0) {
            history.reserve(static_cast<std::size_t>(config.max_epochs));
            history_evals.reserve(static_cast<std::size_t>(config.max_epochs));
        }

        auto trim_archive = [&](std::size_t cap) {
            while (archive.size() > cap) {
                std::uniform_int_distribution<std::size_t> arch_dist(0, archive.size() - 1);
                const std::size_t rm = arch_dist(rng);
                archive[rm] = std::move(archive.back());
                archive.pop_back();
            }
        };

        for (int epoch = 1; !tracker.epoch_limit_reached(epoch - 1); ++epoch) {
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            total_epochs = epoch;
            const double prev_best = best_score;

            const int cur_np = static_cast<int>(pop.size());
            order.resize(static_cast<std::size_t>(cur_np));
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return scores[static_cast<std::size_t>(a)] < scores[static_cast<std::size_t>(b)];
            });

            const int p_num = std::max(
                2, std::min(cur_np, static_cast<int>(std::round(config.p_best_rate * cur_np))));
            std::uniform_int_distribution<int> pbest_dist(0, p_num - 1);
            std::uniform_int_distribution<int> pop_dist(0, cur_np - 1);

            int active_trials = cur_np;
            if (config.max_evals > 0) {
                const std::size_t rem = (config.max_evals > tracker.eval_count())
                                            ? (config.max_evals - tracker.eval_count())
                                            : 0;
                active_trials = std::min<int>(cur_np, static_cast<int>(rem));
                if (active_trials <= 0) {
                    tracker.set_stop_reason(StopReason::MaxEvals);
                    break;
                }
            }

            const std::size_t active_n = static_cast<std::size_t>(active_trials);
            if (trials.size() < active_n) {
                trials.resize(active_n, std::vector<double>(static_cast<std::size_t>(dimension)));
            }
            f_used.resize(active_n);
            cr_used.resize(static_cast<std::size_t>(active_trials));

            for (int i = 0; i < active_trials; ++i) {
                const std::size_t si = static_cast<std::size_t>(i);
                const int r_mem = mem_dist(rng);
                const double mu_f = mem_f[static_cast<std::size_t>(r_mem)];
                const double mu_cr = mem_cr[static_cast<std::size_t>(r_mem)];

                double cr = 0.0;
                if (mu_cr >= 0.0) {
                    cr = std::clamp(mu_cr + norm_dist(rng), 0.0, 1.0);
                }

                double f = 0.0;
                for (int tries = 0; tries < 32; ++tries) {
                    f = mu_f + cauchy_dist(rng);
                    if (f > 0.0) {
                        f = std::min(1.0, f);
                        break;
                    }
                }
                if (f <= 0.0) {
                    f = std::clamp(mu_f, 0.05, 1.0);
                }
                f_used[si] = f;
                cr_used[si] = cr;

                const int pbest_idx = order[static_cast<std::size_t>(pbest_dist(rng))];
                int r1 = pop_dist(rng);
                while (r1 == i) {
                    r1 = pop_dist(rng);
                }

                const int union_size = cur_np + static_cast<int>(archive.size());
                std::uniform_int_distribution<int> union_dist(0, union_size - 1);
                int r2 = union_dist(rng);
                while (r2 == i || r2 == r1) {
                    r2 = union_dist(rng);
                }
                const auto &x_r2 = (r2 < cur_np)
                                       ? pop[static_cast<std::size_t>(r2)]
                                       : archive[static_cast<std::size_t>(r2 - cur_np)];

                const int j_rand = dim_dist(rng);
                for (int d = 0; d < dimension; ++d) {
                    const std::size_t sd = static_cast<std::size_t>(d);
                    if (d == j_rand || unit_dist(rng) < cr) {
                        trials[si][sd] =
                            pop[si][sd] +
                            f * (pop[static_cast<std::size_t>(pbest_idx)][sd] - pop[si][sd]) +
                            f * (pop[static_cast<std::size_t>(r1)][sd] - x_r2[sd]);
                    } else {
                        trials[si][sd] = pop[si][sd];
                    }
                }
                detail::apply_bounds_unchecked(trials[si], space.bounds);
            }

            evaluate_batch(fitness,
                           std::span<const std::vector<double>>(trials.data(), active_n),
                           trial_scores, tracker);

            sf_list.clear();
            scr_list.clear();
            df_list.clear();

            const std::size_t archive_cap = static_cast<std::size_t>(
                std::max<int>(0, static_cast<int>(std::round(config.archive_rate * cur_np))));

            for (int i = 0; i < active_trials; ++i) {
                const std::size_t si = static_cast<std::size_t>(i);
                if (trial_scores[si] <= scores[si]) {
                    if (trial_scores[si] < scores[si]) {
                        sf_list.push_back(f_used[si]);
                        scr_list.push_back(cr_used[si]);
                        df_list.push_back(scores[si] - trial_scores[si]);
                        if (archive_cap > 0) {
                            archive.push_back(pop[si]);
                        }
                    }
                    std::swap(pop[si], trials[si]);
                    scores[si] = trial_scores[si];
                    if (scores[si] < best_score) {
                        best_score = scores[si];
                        best_pos = pop[si];
                    }
                }
            }
            trim_archive(archive_cap);

            // Update historical memories M_F and M_CR using weighted Lehmer mean
            if (!sf_list.empty()) {
                double df_sum = 0.0;
                bool all_finite = true;
                for (double df : df_list) {
                    if (!std::isfinite(df) || df < 0.0) {
                        all_finite = false;
                        break;
                    }
                    df_sum += df;
                }
                const bool use_df_weights = all_finite && std::isfinite(df_sum) && df_sum > 0.0;
                const double uniform_w = 1.0 / static_cast<double>(sf_list.size());
                double num_f = 0.0, den_f = 0.0;
                double num_cr = 0.0, den_cr = 0.0;
                double max_cr = 0.0;
                for (std::size_t k = 0; k < sf_list.size(); ++k) {
                    const double w = use_df_weights ? (df_list[k] / df_sum) : uniform_w;
                    num_f += w * sf_list[k] * sf_list[k];
                    den_f += w * sf_list[k];
                    num_cr += w * scr_list[k] * scr_list[k];
                    den_cr += w * scr_list[k];
                    max_cr = std::max(max_cr, scr_list[k]);
                }
                if (std::isfinite(den_f) && den_f > 0.0) {
                    mem_f[static_cast<std::size_t>(mem_ptr)] =
                        std::clamp(num_f / den_f, 1e-3, 1.0);
                }
                if (max_cr <= 0.0 || !std::isfinite(den_cr) || den_cr <= 0.0) {
                    mem_cr[static_cast<std::size_t>(mem_ptr)] = -1.0;
                } else {
                    mem_cr[static_cast<std::size_t>(mem_ptr)] =
                        std::clamp(num_cr / den_cr, 0.0, 1.0);
                }
                mem_ptr = (mem_ptr + 1) % config.memory_size;
            }

            if (config.record_history) {
                history.push_back(best_score);
                history_evals.push_back(tracker.eval_count());
            }
            if constexpr (!is_noop_observer_v<ObserverFn>) {
                observer(EpochSnapshot<std::vector<double>, double>{
                    epoch, tracker.eval_count(), best_score, best_pos, pop});
            }

            if (tracker.update_epoch(epoch, best_score, prev_best, concepts::LessComparator{})) {
                break;
            }

            // Linear Population Size Reduction (LPSR)
            double progress = 0.0;
            if (config.max_evals > 0) {
                progress = std::min(1.0, static_cast<double>(tracker.eval_count()) /
                                             static_cast<double>(config.max_evals));
            } else if (config.max_epochs > 0) {
                progress = std::min(1.0, static_cast<double>(epoch) /
                                             static_cast<double>(config.max_epochs));
            }
            const int target_np = std::clamp(
                static_cast<int>(std::round(
                    static_cast<double>(config.min_population_size - init_np) * progress +
                    static_cast<double>(init_np))),
                config.min_population_size,
                cur_np);

            if (target_np < cur_np) {
                order.resize(static_cast<std::size_t>(cur_np));
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    return scores[static_cast<std::size_t>(a)] <
                           scores[static_cast<std::size_t>(b)];
                });
                std::vector<std::vector<double>> next_pop;
                std::vector<double> next_scores;
                next_pop.reserve(static_cast<std::size_t>(target_np));
                next_scores.reserve(static_cast<std::size_t>(target_np));
                for (int k = 0; k < target_np; ++k) {
                    const std::size_t idx = static_cast<std::size_t>(order[static_cast<std::size_t>(k)]);
                    next_pop.push_back(std::move(pop[idx]));
                    next_scores.push_back(scores[idx]);
                }
                pop = std::move(next_pop);
                scores = std::move(next_scores);
                trim_archive(static_cast<std::size_t>(std::max<int>(
                    0, static_cast<int>(std::round(config.archive_rate * target_np)))));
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
        const LSHADEConfig &config = {},
        ObserverFn &&observer = {}) {
        LSHADEConfig eff = config;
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
