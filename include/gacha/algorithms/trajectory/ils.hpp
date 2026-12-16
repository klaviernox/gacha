#pragma once

#include "../../core/concepts.hpp"
#include "../../core/observer.hpp"
#include "../../core/result.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"
#include "../../encoding/discrete.hpp"
#include "../../encoding/permutation.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace gacha {

struct ILSConfig : RunOptions {
    int max_local_passes = 20;  // Max descent passes per ILS iteration (<= 0 = until local opt)
    double kick_fraction = 0.25; // Perturbation strength for discrete kick
    bool use_or_opt = true;      // Enable 1-node & 2-node Or-opt alongside 2-opt in permutations

    ILSConfig() noexcept {
        max_epochs = 100;
        patience = 25;
    }
};

namespace detail::ils {

[[nodiscard]] inline std::vector<int> double_bridge_kick(std::span<const int> perm,
                                                         std::mt19937 &rng) {
    const int n = static_cast<int>(perm.size());
    if (n < 8) {
        // Fallback: 2 random 2-opt/swap moves
        auto p = encoding::mutate_permutation(perm, rng);
        return encoding::mutate_permutation(p, rng);
    }

    std::vector<int> cuts(static_cast<std::size_t>(n - 1));
    std::iota(cuts.begin(), cuts.end(), 1);
    std::ranges::shuffle(cuts, rng);
    std::array<int, 3> c{cuts[0], cuts[1], cuts[2]};
    std::ranges::sort(c);

    // Segments: A=[0..c0), B=[c0..c1), C=[c1..c2), D=[c2..n) -> reconnect A + D + C + B
    std::vector<int> out;
    out.reserve(static_cast<std::size_t>(n));
    out.insert(out.end(), perm.begin(), perm.begin() + c[0]);
    out.insert(out.end(), perm.begin() + c[2], perm.end());
    out.insert(out.end(), perm.begin() + c[1], perm.begin() + c[2]);
    out.insert(out.end(), perm.begin() + c[0], perm.begin() + c[1]);
    return out;
}

template <typename Score, typename EvalCountedFn, typename BetterFn>
inline void permutation_local_search(std::vector<int> &perm,
                                     Score &score,
                                     EvalCountedFn &&eval_counted,
                                     const BetterFn &is_better,
                                     int max_passes,
                                     bool use_or_opt,
                                     const StopTracker &tracker) {
    const int n = static_cast<int>(perm.size());
    if (n < 2) {
        return;
    }

    int pass = 0;
    bool improved = true;
    while (improved && (max_passes <= 0 || pass < max_passes) && !tracker.budget_exhausted()) {
        improved = false;
        ++pass;

        // 1. First-improvement 2-opt sweep
        for (int i = 0; i < n - 1 && !tracker.budget_exhausted(); ++i) {
            for (int j = i + 1; j < n && !tracker.budget_exhausted(); ++j) {
                if (i == 0 && j == n - 1) {
                    continue; // Full tour reversal preserves cycle
                }
                encoding::apply_2opt_inplace(perm, i, j);
                const Score cand_score = eval_counted(perm);
                if (is_better(cand_score, score)) {
                    score = cand_score;
                    improved = true;
                } else {
                    encoding::apply_2opt_inplace(perm, i, j); // Revert
                }
            }
        }

        // 2. First-improvement Or-opt (relocate block of length 1 or 2)
        if (use_or_opt && n >= 4 && !tracker.budget_exhausted()) {
            std::vector<int> cand;
            cand.reserve(static_cast<std::size_t>(n));
            for (int blk_len : {1, 2}) {
                for (int i = 0; i + blk_len <= n && !tracker.budget_exhausted(); ++i) {
                    for (int pos = 0; pos <= n - blk_len && !tracker.budget_exhausted(); ++pos) {
                        if (pos == i) {
                            continue;
                        }
                        cand.clear();
                        // Remove block [i, i + blk_len)
                        for (int k = 0; k < i; ++k) {
                            cand.push_back(perm[static_cast<std::size_t>(k)]);
                        }
                        for (int k = i + blk_len; k < n; ++k) {
                            cand.push_back(perm[static_cast<std::size_t>(k)]);
                        }
                        cand.insert(cand.begin() + pos,
                                    perm.begin() + i,
                                    perm.begin() + i + blk_len);

                        const Score cand_score = eval_counted(cand);
                        if (is_better(cand_score, score)) {
                            perm = cand;
                            score = cand_score;
                            improved = true;
                        }
                    }
                }
            }
        }
    }
}

} // namespace detail::ils

/**
 * @brief Iterated Local Search (ILS) solver.
 *
 * Alternates between deterministic/first-improvement local search to a local optimum
 * and strong non-local perturbation (Double-Bridge 4-opt for permutations).
 */
class IteratedLocalSearch {
  public:
    /**
     * @brief Generic ILS kernel.
     *
     * @p local_search signature: `(const State &start, auto &&eval_fn, std::mt19937 &rng) -> State`
     * where calling `eval_fn(cand)` evaluates and counts NFE against `max_evals`.
     */
    template <typename State,
              typename EvalFn,
              typename BetterFn = concepts::LessComparator,
              typename LocalSearchFn,
              typename PerturbFn,
              typename ObserverFn = NoopObserver>
        requires concepts::ScoreComparator<BetterFn, EvalFn, State> &&
                 std::invocable<PerturbFn &, const State &, std::mt19937 &> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<State, concepts::EvaluatedScore<EvalFn, State>>>
    static auto solve(const State &initial_state,
                      EvalFn &&evaluate,
                      BetterFn &&is_better,
                      LocalSearchFn &&local_search,
                      PerturbFn &&perturb,
                      const ILSConfig &config = {},
                      ObserverFn &&observer = {}) {
        using Score = concepts::EvaluatedScore<EvalFn, State>;
        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);

        bool has_last_eval = false;
        State last_eval_state{};
        Score last_eval_score{};
        bool has_best_ls_eval = false;
        State best_ls_state{};
        Score best_ls_score{};

        auto eval_counted = [&](const State &s) -> Score {
            Score sc = tracker.evaluate(evaluate, s);
            if constexpr (std::equality_comparable<State>) {
                last_eval_state = s;
                last_eval_score = sc;
                has_last_eval = true;
                if (!has_best_ls_eval || is_better(sc, best_ls_score)) {
                    best_ls_state = s;
                    best_ls_score = sc;
                    has_best_ls_eval = true;
                }
            }
            return sc;
        };

        auto run_ls_scored = [&](const State &seed_state) -> std::pair<State, Score> {
            has_last_eval = false;
            has_best_ls_eval = false;
            State res = local_search(seed_state, eval_counted, rng);
            if constexpr (std::equality_comparable<State>) {
                if (has_best_ls_eval && res == best_ls_state) {
                    return {std::move(res), best_ls_score};
                }
                if (has_last_eval && res == last_eval_state) {
                    return {std::move(res), last_eval_score};
                }
            }
            Score sc = tracker.evaluate(evaluate, res);
            return {std::move(res), sc};
        };

        auto [current, current_score] = run_ls_scored(initial_state);
        State best = current;
        Score best_score = current_score;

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

            State kicked = perturb(current, rng);
            auto [cand, cand_score] = run_ls_scored(kicked);

            if (is_better(cand_score, current_score)) {
                current = std::move(cand);
                current_score = cand_score;
                if (is_better(current_score, best_score)) {
                    best = current;
                    best_score = current_score;
                }
            }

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
     * @brief Permutation ILS over `{0, ..., n - 1}` with 2-opt + Or-opt local search and
     *        Double-Bridge perturbation.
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
                                  const ILSConfig &config = {},
                                  ObserverFn &&observer = {}) {
        const encoding::PermutationSpace space{n};
        space.validate();

        using Score = concepts::EvaluatedScore<EvalFn, std::vector<int>>;
        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);

        auto eval_counted = [&](const std::vector<int> &s) -> Score {
            return tracker.evaluate(evaluate, s);
        };

        std::vector<int> current = encoding::random_permutation(n, rng);
        Score current_score = eval_counted(current);
        detail::ils::permutation_local_search(
            current, current_score, eval_counted, is_better, config.max_local_passes,
            config.use_or_opt, tracker);

        std::vector<int> best = current;
        Score best_score = current_score;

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

            std::vector<int> cand = detail::ils::double_bridge_kick(current, rng);
            Score cand_score = eval_counted(cand);
            detail::ils::permutation_local_search(
                cand, cand_score, eval_counted, is_better, config.max_local_passes,
                config.use_or_opt, tracker);

            if (is_better(cand_score, current_score)) {
                current = std::move(cand);
                current_score = cand_score;
                if (is_better(current_score, best_score)) {
                    best = current;
                    best_score = current_score;
                }
            }

            if (config.record_history) {
                history.push_back(best_score);
                history_evals.push_back(tracker.eval_count());
            }
            if constexpr (!is_noop_observer_v<ObserverFn>) {
                std::span<const std::vector<int>> cur_view(&current, 1);
                observer(EpochSnapshot<std::vector<int>, Score>{
                    iter, tracker.eval_count(), best_score, best, cur_view});
            }

            if (tracker.update_epoch(iter, best_score, prev_best, is_better)) {
                break;
            }
        }

        return OptimizationResult<std::vector<int>, Score>{best_score,
                                                           std::move(best),
                                                           tracker.converged_step(),
                                                           total_iters,
                                                           tracker.eval_count(),
                                                           tracker.elapsed_ms(),
                                                           tracker.stop_reason(),
                                                           std::move(history),
                                                           std::move(history_evals)};
    }

    template <typename EvalFn, typename ObserverFn = NoopObserver>
        requires concepts::Evaluator<EvalFn, std::vector<int>> &&
                 concepts::EpochObserver<
                     ObserverFn,
                     EpochSnapshot<std::vector<int>, concepts::EvaluatedScore<EvalFn, std::vector<int>>>>
    static auto solve_permutation(int n,
                                  EvalFn &&evaluate,
                                  const ILSConfig &config = {},
                                  ObserverFn &&observer = {}) {
        return solve_permutation(n,
                                 std::forward<EvalFn>(evaluate),
                                 concepts::LessComparator{},
                                 config,
                                 std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Discrete integer-vector ILS with coordinate descent + multi-coordinate kick.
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
                               const ILSConfig &config = {},
                               ObserverFn &&observer = {}) {
        const encoding::DiscreteSpace space{dimension, min_val, max_val};
        space.validate();

        using Score = concepts::EvaluatedScore<EvalFn, std::vector<int>>;
        detail::StopTracker tracker(config);
        std::mt19937 rng(config.seed);

        auto eval_counted = [&](const std::vector<int> &s) -> Score {
            return tracker.evaluate(evaluate, s);
        };

        auto local_descent = [&](std::vector<int> &state, Score &state_score) {
            if (min_val == max_val) {
                return;
            }
            int pass = 0;
            bool improved = true;
            while (improved && (config.max_local_passes <= 0 || pass < config.max_local_passes) &&
                   !tracker.budget_exhausted()) {
                improved = false;
                ++pass;
                for (int d = 0; d < dimension && !tracker.budget_exhausted(); ++d) {
                    const std::size_t sd = static_cast<std::size_t>(d);
                    const int orig = state[sd];
                    if (max_val - min_val == 1) {
                        state[sd] = (orig == min_val) ? max_val : min_val;
                        const Score cs = eval_counted(state);
                        if (is_better(cs, state_score)) {
                            state_score = cs;
                            improved = true;
                        } else {
                            state[sd] = orig;
                        }
                    } else {
                        int best_v = orig;
                        for (int delta : {-1, 1}) {
                            const int cand_v = orig + delta;
                            if (cand_v < min_val || cand_v > max_val || tracker.budget_exhausted()) {
                                continue;
                            }
                            state[sd] = cand_v;
                            const Score cs = eval_counted(state);
                            if (is_better(cs, state_score)) {
                                state_score = cs;
                                best_v = cand_v;
                                improved = true;
                            }
                        }
                        state[sd] = best_v;
                    }
                }
            }
        };

        const int kick_k = std::clamp(
            static_cast<int>(std::round(config.kick_fraction * static_cast<double>(dimension))),
            1, dimension);

        std::vector<int> current = encoding::random_discrete(dimension, min_val, max_val, rng);
        Score current_score = eval_counted(current);
        local_descent(current, current_score);

        std::vector<int> best = current;
        Score best_score = current_score;

        int total_iters = 0;
        std::vector<Score> history;
        std::vector<std::size_t> history_evals;
        if (config.record_history && config.max_epochs > 0) {
            history.reserve(static_cast<std::size_t>(config.max_epochs));
            history_evals.reserve(static_cast<std::size_t>(config.max_epochs));
        }

        std::uniform_int_distribution<int> dim_dist(0, dimension - 1);
        std::uniform_int_distribution<int> val_dist(min_val, max_val);

        for (int iter = 1; !tracker.epoch_limit_reached(iter - 1); ++iter) {
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            total_iters = iter;
            const Score prev_best = best_score;

            std::vector<int> cand = current;
            if (min_val < max_val) {
                for (int t = 0; t < kick_k; ++t) {
                    const std::size_t idx = static_cast<std::size_t>(dim_dist(rng));
                    cand[idx] = (max_val - min_val == 1)
                                    ? ((cand[idx] == min_val) ? max_val : min_val)
                                    : val_dist(rng);
                }
            }
            Score cand_score = eval_counted(cand);
            local_descent(cand, cand_score);

            if (is_better(cand_score, current_score)) {
                current = std::move(cand);
                current_score = cand_score;
                if (is_better(current_score, best_score)) {
                    best = current;
                    best_score = current_score;
                }
            }

            if (config.record_history) {
                history.push_back(best_score);
                history_evals.push_back(tracker.eval_count());
            }
            if constexpr (!is_noop_observer_v<ObserverFn>) {
                std::span<const std::vector<int>> cur_view(&current, 1);
                observer(EpochSnapshot<std::vector<int>, Score>{
                    iter, tracker.eval_count(), best_score, best, cur_view});
            }

            if (tracker.update_epoch(iter, best_score, prev_best, is_better)) {
                break;
            }
        }

        return OptimizationResult<std::vector<int>, Score>{best_score,
                                                           std::move(best),
                                                           tracker.converged_step(),
                                                           total_iters,
                                                           tracker.eval_count(),
                                                           tracker.elapsed_ms(),
                                                           tracker.stop_reason(),
                                                           std::move(history),
                                                           std::move(history_evals)};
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
                               const ILSConfig &config = {},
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
