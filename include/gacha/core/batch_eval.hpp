#pragma once

#include "stop.hpp"
#include "validation.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <exception>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace gacha {

namespace concepts {

/**
 * @brief Batch evaluator accepting `std::span<const Genome>` and returning a score range.
 */
template <typename Fn, typename Genome>
concept BatchEvaluator =
    std::invocable<Fn &, std::span<const Genome>> &&
    requires(Fn &fn, std::span<const Genome> batch) {
        { fn(batch).size() } -> std::convertible_to<std::size_t>;
    };

} // namespace concepts

/**
 * @brief Evaluates a batch of candidates, automatically dispatching to either a batch evaluator
 *        or sequential evaluation while recording exact NFE in @p tracker.
 */
template <typename EvalFn, typename Genome, typename OutScores>
inline void evaluate_batch(EvalFn &&eval,
                           std::span<const Genome> candidates,
                           OutScores &out_scores,
                           detail::StopTracker &tracker) {
    out_scores.resize(candidates.size());
    if (candidates.empty()) {
        return;
    }
    if constexpr (concepts::BatchEvaluator<EvalFn, Genome>) {
        auto scores = eval(candidates);
        detail::require(scores.size() == candidates.size(),
                        "evaluate_batch: batch evaluator returned mismatched score count");
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            out_scores[i] = std::move(scores[i]);
            tracker.count_eval();
        }
    } else {
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            out_scores[i] = tracker.evaluate(eval, candidates[i]);
        }
    }
}

/**
 * @brief Wraps a thread-safe scalar evaluator into a multi-threaded `BatchEvaluator`.
 *
 * Falls back to sequential execution when `threads == 1`, `candidates.size() < 2`,
 * or on single-threaded Emscripten builds without pthreads.
 */
template <typename EvalFn>
class ParallelBatchEvaluator {
  public:
    explicit ParallelBatchEvaluator(EvalFn eval, int num_threads = 0)
        : eval_(std::move(eval)), num_threads_(num_threads) {}

    template <typename Genome>
    [[nodiscard]] auto operator()(const Genome &candidate) const {
        return eval_(candidate);
    }

    template <typename Genome>
    [[nodiscard]] auto operator()(std::span<const Genome> candidates) const {
        using Score = std::decay_t<std::invoke_result_t<const EvalFn &, const Genome &>>;
        std::vector<Score> scores(candidates.size());
        if (candidates.empty()) {
            return scores;
        }

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
        const int workers = 1;
#else
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        if (hw <= 0) {
            hw = 2;
        }
        const int requested = (num_threads_ > 0) ? num_threads_ : hw;
        const int workers = std::min<int>(requested, static_cast<int>(candidates.size()));
#endif

        if (workers <= 1) {
            for (std::size_t i = 0; i < candidates.size(); ++i) {
                scores[i] = eval_(candidates[i]);
            }
            return scores;
        }

#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
        std::vector<std::jthread> threads;
        threads.reserve(static_cast<std::size_t>(workers));
        std::vector<std::exception_ptr> worker_errors(static_cast<std::size_t>(workers));
        const std::size_t total = candidates.size();
        const std::size_t chunk = (total + static_cast<std::size_t>(workers) - 1) /
                                  static_cast<std::size_t>(workers);

        for (int w = 0; w < workers; ++w) {
            const std::size_t begin = static_cast<std::size_t>(w) * chunk;
            const std::size_t end = std::min(total, begin + chunk);
            if (begin >= end) {
                break;
            }
            threads.emplace_back([&, w, begin, end]() {
                try {
                    for (std::size_t i = begin; i < end; ++i) {
                        scores[i] = eval_(candidates[i]);
                    }
                } catch (...) {
                    worker_errors[static_cast<std::size_t>(w)] = std::current_exception();
                }
            });
        }
        for (auto &t : threads) {
            t.join();
        }
        for (const auto &eptr : worker_errors) {
            if (eptr) {
                std::rethrow_exception(eptr);
            }
        }
#endif
        return scores;
    }

  private:
    EvalFn eval_;
    int num_threads_;
};

template <typename EvalFn>
[[nodiscard]] inline ParallelBatchEvaluator<std::decay_t<EvalFn>> make_parallel_evaluator(
    EvalFn &&eval, int num_threads = 0) {
    return ParallelBatchEvaluator<std::decay_t<EvalFn>>(std::forward<EvalFn>(eval), num_threads);
}

} // namespace gacha
