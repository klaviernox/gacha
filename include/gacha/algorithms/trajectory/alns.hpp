#pragma once

#include "../../core/concepts.hpp"
#include "../../core/observer.hpp"
#include "../../core/result.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/discrete.hpp"
#include "../../encoding/permutation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <numeric>
#include <random>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace gacha {

enum class ALNSAcceptance {
    HillClimbing,
    SimulatedAnnealing,
    RecordToRecord,
};

struct ALNSConfig : RunOptions {
    int segment_length = 40;        // Iterations per adaptive weight update segment
    double reaction_factor = 0.25;  // Weight smoothing factor rho in (0, 1]
    double min_weight = 0.1;        // Floor weight preventing operator starvation
    double sigma_best = 33.0;       // Reward for new global best
    double sigma_better = 9.0;      // Reward for improving current solution
    double sigma_accepted = 3.0;    // Reward for non-improving accepted solution
    ALNSAcceptance acceptance = ALNSAcceptance::SimulatedAnnealing;
    double initial_temp = 0.0;      // <= 0 auto-calibrates from initial score (~0.05 * max(1, |s0|))
    double cooling_rate = 0.985;    // Per-iteration cooling factor
    double rtr_deviation = 0.05;    // Initial relative deviation threshold for RecordToRecord
    double destroy_fraction = 0.25; // Destroy fraction for built-in discrete/permutation wrappers

    ALNSConfig() noexcept {
        max_epochs = 600;
        patience = 120;
    }
};

namespace detail::alns {

class OperatorBandit {
  public:
    explicit OperatorBandit(std::size_t count, double min_weight)
        : weights_(count, 1.0),
          scores_(count, 0.0),
          counts_(count, 0),
          min_weight_(min_weight) {
        detail::require(count > 0, "ALNS: at least one operator is required");
    }

    [[nodiscard]] std::size_t select(std::mt19937 &rng) {
        double total = 0.0;
        for (double w : weights_) {
            total += w;
        }
        std::uniform_real_distribution<double> dist(0.0, total);
        const double r = dist(rng);
        double acc = 0.0;
        std::size_t chosen = weights_.size() - 1;
        for (std::size_t i = 0; i < weights_.size(); ++i) {
            acc += weights_[i];
            if (acc >= r) {
                chosen = i;
                break;
            }
        }
        ++counts_[chosen];
        return chosen;
    }

    void reward(std::size_t idx, double delta) noexcept { scores_[idx] += delta; }

    void end_segment(double reaction) noexcept {
        for (std::size_t i = 0; i < weights_.size(); ++i) {
            if (counts_[i] > 0) {
                const double avg = scores_[i] / static_cast<double>(counts_[i]);
                weights_[i] = std::max(min_weight_, (1.0 - reaction) * weights_[i] + reaction * avg);
            }
            scores_[i] = 0.0;
            counts_[i] = 0;
        }
    }

    [[nodiscard]] const std::vector<double> &weights() const noexcept { return weights_; }

  private:
    std::vector<double> weights_;
    std::vector<double> scores_;
    std::vector<int> counts_;
    double min_weight_;
};

template <typename Score, typename BetterFn>
[[nodiscard]] inline bool accept_candidate(const Score &cand,
                                           const Score &current,
                                           const Score &best,
                                           const BetterFn &is_better,
                                           ALNSAcceptance mode,
                                           double temperature,
                                           double progress,
                                           double rtr_deviation,
                                           std::mt19937 &rng) {
    if (is_better(cand, current)) {
        return true;
    }
    if (mode == ALNSAcceptance::HillClimbing) {
        return false;
    }
    if (mode == ALNSAcceptance::SimulatedAnnealing) {
        if (temperature <= 1e-12) {
            return false;
        }
        const auto diff = detail::score_distance(cand, current);
        if (!diff.has_value()) {
            return false;
        }
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
        return std::exp(-(*diff) / temperature) > unit_dist(rng);
    }

    // Record-to-Record travel
    const double tol_ratio = rtr_deviation * (1.0 - std::clamp(progress, 0.0, 1.0));
    const auto diff = detail::score_distance(cand, best);
    if (!diff.has_value()) {
        return false;
    }
    const double scale = std::max(1.0, detail::score_magnitude(best));
    return *diff <= tol_ratio * scale;
}

} // namespace detail::alns

/**
 * @brief Adaptive Large Neighborhood Search (ALNS) with roulette-wheel operator adaptation
 *        and configurable acceptance criteria.
 */
class ALNS {
  public:
    /**
     * @brief Generic ALNS kernel with separate destroy and repair operator portfolios.
     */
    template <typename State,
              typename EvalFn,
              typename BetterFn,
              typename DestroyFn,
              typename RepairFn,
              typename ObserverFn = NoopObserver>
        requires concepts::ScoreComparator<BetterFn, EvalFn, State> &&
                 std::invocable<DestroyFn &, const State &, std::mt19937 &> &&
                 std::invocable<RepairFn &,
                                std::invoke_result_t<DestroyFn &, const State &, std::mt19937 &>,
                                std::mt19937 &> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<State, concepts::EvaluatedScore<EvalFn, State>>>
    static auto solve(const State &initial_state,
                      EvalFn &&evaluate,
                      BetterFn &&is_better,
                      std::vector<DestroyFn> destroy_ops,
                      std::vector<RepairFn> repair_ops,
                      const ALNSConfig &config = {},
                      ObserverFn &&observer = {}) {
        detail::require(config.segment_length > 0, "ALNS::solve: segment_length must be > 0");
        detail::require(config.reaction_factor > 0.0 && config.reaction_factor <= 1.0,
                        "ALNS::solve: reaction_factor must be in (0, 1]");
        detail::require(config.min_weight > 0.0, "ALNS::solve: min_weight must be > 0");
        detail::require(config.sigma_best >= 0.0 && config.sigma_better >= 0.0 &&
                            config.sigma_accepted >= 0.0,
                        "ALNS::solve: operator rewards must be >= 0");
        detail::require(config.cooling_rate > 0.0 && config.cooling_rate <= 1.0,
                        "ALNS::solve: cooling_rate must be in (0, 1]");
        detail::require(config.rtr_deviation >= 0.0, "ALNS::solve: rtr_deviation must be >= 0");

        using Score = concepts::EvaluatedScore<EvalFn, State>;
        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);

        detail::alns::OperatorBandit destroy_bandit(destroy_ops.size(), config.min_weight);
        detail::alns::OperatorBandit repair_bandit(repair_ops.size(), config.min_weight);

        State current = initial_state;
        Score current_score = tracker.evaluate(evaluate, current);
        State best = current;
        Score best_score = current_score;

        double temperature =
            (config.initial_temp > 0.0)
                ? config.initial_temp
                : std::max(1e-3, 0.05 * std::max(1.0, detail::score_magnitude(current_score)));
        int total_iters = 0;
        std::vector<Score> history;
        std::vector<std::size_t> history_evals;
        if (config.record_history && config.max_epochs > 0) {
            history.reserve(static_cast<std::size_t>(config.max_epochs));
            history_evals.reserve(static_cast<std::size_t>(config.max_epochs));
        }

        for (int iter = 1; !tracker.epoch_limit_reached(iter - 1); ++iter) {
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            total_iters = iter;
            const Score prev_best = best_score;

            const std::size_t d_idx = destroy_bandit.select(rng);
            const std::size_t r_idx = repair_bandit.select(rng);

            auto partial = destroy_ops[d_idx](current, rng);
            State candidate = repair_ops[r_idx](std::move(partial), rng);
            Score candidate_score = tracker.evaluate(evaluate, candidate);

            if (is_better(candidate_score, best_score)) {
                best = candidate;
                best_score = candidate_score;
                current = std::move(candidate);
                current_score = candidate_score;
                destroy_bandit.reward(d_idx, config.sigma_best);
                repair_bandit.reward(r_idx, config.sigma_best);
            } else if (is_better(candidate_score, current_score)) {
                current = std::move(candidate);
                current_score = candidate_score;
                destroy_bandit.reward(d_idx, config.sigma_better);
                repair_bandit.reward(r_idx, config.sigma_better);
            } else if (detail::alns::accept_candidate(
                           candidate_score,
                           current_score,
                           best_score,
                           is_better,
                           config.acceptance,
                           temperature,
                           (config.max_epochs > 0)
                               ? std::min(1.0, static_cast<double>(iter) /
                                                   static_cast<double>(config.max_epochs))
                               : ((config.max_evals > 0)
                                      ? std::min(1.0, static_cast<double>(tracker.eval_count()) /
                                                          static_cast<double>(config.max_evals))
                                      : 0.0),
                           config.rtr_deviation,
                           rng)) {
                current = std::move(candidate);
                current_score = candidate_score;
                destroy_bandit.reward(d_idx, config.sigma_accepted);
                repair_bandit.reward(r_idx, config.sigma_accepted);
            }

            if (iter % config.segment_length == 0) {
                destroy_bandit.end_segment(config.reaction_factor);
                repair_bandit.end_segment(config.reaction_factor);
            }
            temperature *= config.cooling_rate;

            if (config.record_history) {
                history.push_back(best_score);
                history_evals.push_back(tracker.eval_count());
            }
            if constexpr (!is_noop_observer_v<ObserverFn>) {
                std::span<const State> cur_view(&current, 1);
                observer(EpochSnapshot<State, Score>{
                    iter, tracker.eval_count(), best_score, best, cur_view});
            }

            if (tracker.update_epoch(iter, best_score, prev_best, is_better)) {
                break;
            }
        }

        return OptimizationResult<State, Score>{best_score,
                                                std::move(best),
                                                tracker.converged_step(),
                                                total_iters,
                                                tracker.eval_count(),
                                                tracker.elapsed_ms(),
                                                tracker.stop_reason(),
                                                std::move(history),
                                                std::move(history_evals)};
    }

    /**
     * @brief Single-portfolio ALNS overload where each operator maps `(State, rng) -> State`.
     */
    template <typename State,
              typename EvalFn,
              typename BetterFn,
              typename OpFn,
              typename ObserverFn = NoopObserver>
        requires concepts::ScoreComparator<BetterFn, EvalFn, State> &&
                 std::invocable<OpFn &, const State &, std::mt19937 &> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<State, concepts::EvaluatedScore<EvalFn, State>>>
    static auto solve(const State &initial_state,
                      EvalFn &&evaluate,
                      BetterFn &&is_better,
                      std::vector<OpFn> operators,
                      const ALNSConfig &config = {},
                      ObserverFn &&observer = {}) {
        auto id_destroy = [](const State &s, std::mt19937 &) { return s; };
        return solve(initial_state,
                     std::forward<EvalFn>(evaluate),
                     std::forward<BetterFn>(is_better),
                     std::vector<decltype(id_destroy)>{id_destroy},
                     std::move(operators),
                     config,
                     std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Out-of-the-box ALNS for permutations over `{0, ..., n - 1}`.
     */
    template <typename EvalFn,
              typename BetterFn = concepts::LessComparator,
              typename ObserverFn = NoopObserver>
        requires concepts::ScoreComparator<BetterFn, EvalFn, std::vector<int>> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  BetterFn &&is_better,
                                  const ALNSConfig &config = {},
                                  ObserverFn &&observer = {}) {
        const encoding::PermutationSpace space{n};
        space.validate();

        std::mt19937 init_rng(config.seed ^ 0x6c8e9cf5U);
        const std::vector<int> initial_state = encoding::random_permutation(n, init_rng);

        const int destroy_k = std::clamp(
            static_cast<int>(std::round(config.destroy_fraction * static_cast<double>(n))),
            2, std::max(2, n - 1));

        struct PartialPerm {
            std::vector<int> kept;
            std::vector<int> removed;
        };

        auto destroy_random = [n, destroy_k](const std::vector<int> &perm,
                                             std::mt19937 &rng) -> PartialPerm {
            std::vector<int> indices(static_cast<std::size_t>(n));
            std::iota(indices.begin(), indices.end(), 0);
            std::ranges::shuffle(indices, rng);
            std::vector<bool> mask(static_cast<std::size_t>(n), false);
            PartialPerm out;
            out.removed.reserve(static_cast<std::size_t>(destroy_k));
            out.kept.reserve(static_cast<std::size_t>(n - destroy_k));
            for (int k = 0; k < destroy_k; ++k) {
                mask[static_cast<std::size_t>(indices[static_cast<std::size_t>(k)])] = true;
            }
            for (int i = 0; i < n; ++i) {
                if (mask[static_cast<std::size_t>(i)]) {
                    out.removed.push_back(perm[static_cast<std::size_t>(i)]);
                } else {
                    out.kept.push_back(perm[static_cast<std::size_t>(i)]);
                }
            }
            return out;
        };

        auto destroy_segment = [n, destroy_k](const std::vector<int> &perm,
                                              std::mt19937 &rng) -> PartialPerm {
            std::uniform_int_distribution<int> start_dist(0, n - 1);
            const int start = start_dist(rng);
            std::vector<bool> mask(static_cast<std::size_t>(n), false);
            PartialPerm out;
            out.removed.reserve(static_cast<std::size_t>(destroy_k));
            out.kept.reserve(static_cast<std::size_t>(n - destroy_k));
            for (int k = 0; k < destroy_k; ++k) {
                mask[static_cast<std::size_t>((start + k) % n)] = true;
            }
            for (int i = 0; i < n; ++i) {
                if (mask[static_cast<std::size_t>(i)]) {
                    out.removed.push_back(perm[static_cast<std::size_t>(i)]);
                } else {
                    out.kept.push_back(perm[static_cast<std::size_t>(i)]);
                }
            }
            return out;
        };

        auto destroy_two_subsegments = [n, destroy_k](const std::vector<int> &perm,
                                                      std::mt19937 &rng) -> PartialPerm {
            const int half = std::max(1, destroy_k / 2);
            std::uniform_int_distribution<int> start_dist(0, n - 1);
            const int s1 = start_dist(rng);
            const int s2 = start_dist(rng);
            std::vector<bool> mask(static_cast<std::size_t>(n), false);
            for (int k = 0; k < half; ++k) {
                mask[static_cast<std::size_t>((s1 + k) % n)] = true;
                mask[static_cast<std::size_t>((s2 + k) % n)] = true;
            }
            PartialPerm out;
            for (int i = 0; i < n; ++i) {
                if (mask[static_cast<std::size_t>(i)]) {
                    out.removed.push_back(perm[static_cast<std::size_t>(i)]);
                } else {
                    out.kept.push_back(perm[static_cast<std::size_t>(i)]);
                }
            }
            return out;
        };

        auto repair_random_insert = [](PartialPerm partial, std::mt19937 &rng) {
            std::ranges::shuffle(partial.removed, rng);
            for (int node : partial.removed) {
                std::uniform_int_distribution<std::size_t> ins(0, partial.kept.size());
                partial.kept.insert(partial.kept.begin() + static_cast<std::ptrdiff_t>(ins(rng)),
                                    node);
            }
            return partial.kept;
        };

        auto repair_insert_and_2opt = [](PartialPerm partial, std::mt19937 &rng) {
            std::ranges::shuffle(partial.removed, rng);
            for (int node : partial.removed) {
                std::uniform_int_distribution<std::size_t> ins(0, partial.kept.size());
                partial.kept.insert(partial.kept.begin() + static_cast<std::ptrdiff_t>(ins(rng)),
                                    node);
            }
            if (partial.kept.size() >= 2) {
                std::uniform_int_distribution<int> pos(0, static_cast<int>(partial.kept.size()) - 1);
                int i = pos(rng);
                int j = pos(rng);
                if (i == j) {
                    j = (i + 1) % static_cast<int>(partial.kept.size());
                }
                encoding::apply_2opt_inplace(partial.kept, i, j);
            }
            return partial.kept;
        };

        using DFn = std::function<PartialPerm(const std::vector<int> &, std::mt19937 &)>;
        using RFn = std::function<std::vector<int>(PartialPerm, std::mt19937 &)>;

        std::vector<DFn> destroys{destroy_random, destroy_segment, destroy_two_subsegments};
        std::vector<RFn> repairs{repair_random_insert, repair_insert_and_2opt};

        return solve(initial_state,
                     std::forward<EvalFn>(evaluate),
                     std::forward<BetterFn>(is_better),
                     std::move(destroys),
                     std::move(repairs),
                     config,
                     std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::Evaluator<EvalFn, std::vector<int>> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  const ALNSConfig &config = {},
                                  ObserverFn &&observer = {}) {
        return solve_permutation(n,
                                 std::forward<EvalFn>(evaluate),
                                 concepts::LessComparator{},
                                 config,
                                 std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Out-of-the-box ALNS for integer vectors over `[min_val, max_val]^dimension`.
     */
    template <typename EvalFn,
              typename BetterFn = concepts::LessComparator,
              typename ObserverFn = NoopObserver>
        requires concepts::ScoreComparator<BetterFn, EvalFn, std::vector<int>> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_discrete(int dimension,
                               int min_val,
                               int max_val,
                               EvalFn &&evaluate,
                               BetterFn &&is_better,
                               const ALNSConfig &config = {},
                               ObserverFn &&observer = {}) {
        const encoding::DiscreteSpace space{dimension, min_val, max_val};
        space.validate();

        std::mt19937 init_rng(config.seed ^ 0x4b72e19dU);
        const std::vector<int> initial_state =
            encoding::random_discrete(dimension, min_val, max_val, init_rng);

        const int destroy_k = std::clamp(
            static_cast<int>(std::round(config.destroy_fraction * static_cast<double>(dimension))),
            1, dimension);

        auto op_single = [min_val, max_val](const std::vector<int> &cur, std::mt19937 &rng) {
            return encoding::mutate_discrete(cur, min_val, max_val, rng);
        };
        auto op_multi_random = [dimension, min_val, max_val, destroy_k](
                                   const std::vector<int> &cur, std::mt19937 &rng) {
            std::vector<int> next = cur;
            if (min_val == max_val) {
                return next;
            }
            std::uniform_int_distribution<int> dim_dist(0, dimension - 1);
            std::uniform_int_distribution<int> val_dist(min_val, max_val);
            for (int t = 0; t < destroy_k; ++t) {
                const int idx = dim_dist(rng);
                next[static_cast<std::size_t>(idx)] =
                    (max_val - min_val == 1)
                        ? ((next[static_cast<std::size_t>(idx)] == min_val) ? max_val : min_val)
                        : val_dist(rng);
            }
            return next;
        };
        auto op_block_reset = [dimension, min_val, max_val, destroy_k](
                                  const std::vector<int> &cur, std::mt19937 &rng) {
            std::vector<int> next = cur;
            if (min_val == max_val) {
                return next;
            }
            std::uniform_int_distribution<int> start_dist(0, dimension - 1);
            std::uniform_int_distribution<int> val_dist(min_val, max_val);
            const int start = start_dist(rng);
            for (int t = 0; t < destroy_k; ++t) {
                const std::size_t idx = static_cast<std::size_t>((start + t) % dimension);
                next[idx] = (max_val - min_val == 1)
                                ? ((next[idx] == min_val) ? max_val : min_val)
                                : val_dist(rng);
            }
            return next;
        };

        using OpFn = std::function<std::vector<int>(const std::vector<int> &, std::mt19937 &)>;
        std::vector<OpFn> ops{op_single, op_multi_random, op_block_reset};

        return solve(initial_state,
                     std::forward<EvalFn>(evaluate),
                     std::forward<BetterFn>(is_better),
                     std::move(ops),
                     config,
                     std::forward<ObserverFn>(observer));
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::Evaluator<EvalFn, std::vector<int>> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_discrete(int dimension,
                               int min_val,
                               int max_val,
                               EvalFn &&evaluate,
                               const ALNSConfig &config = {},
                               ObserverFn &&observer = {}) {
        return solve_discrete(dimension,
                              min_val,
                              max_val,
                              std::forward<EvalFn>(evaluate),
                              concepts::LessComparator{},
                              config,
                              std::forward<ObserverFn>(observer));
    }
};

} // namespace gacha
