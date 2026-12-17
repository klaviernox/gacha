#pragma once

#include "concepts.hpp"
#include "stop.hpp"
#include "validation.hpp"

#include <algorithm>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace gacha {

namespace concepts {

/**
 * @brief Marker base for evaluators that provide both scalar and batch `operator()` overloads.
 */
struct BatchEvaluatorTag {};

/**
 * @brief Batch evaluator accepting `std::span<const Genome>` and returning a score range.
 *
 * Short-circuits before instantiating `fn(std::span<const Genome>)` on untagged scalar
 * evaluators so unconstrained generic scalar lambdas `[](const auto &x) { ... }` compile cleanly.
 */
template <typename Fn, typename Genome>
concept BatchEvaluator =
    (std::derived_from<std::decay_t<Fn>, BatchEvaluatorTag> || !Evaluator<Fn, Genome>) &&
    std::invocable<Fn &, std::span<const Genome>> &&
    requires(Fn &fn, std::span<const Genome> batch) {
        { fn(batch).size() } -> std::convertible_to<std::size_t>;
    };

template <typename EvalFn, typename Genome>
struct AnyEvaluatedScoreHelper {
    using type = std::decay_t<std::invoke_result_t<EvalFn &, const Genome &>>;
};

template <typename EvalFn, typename Genome>
    requires(!Evaluator<EvalFn, Genome> && BatchEvaluator<EvalFn, Genome>)
struct AnyEvaluatedScoreHelper<EvalFn, Genome> {
    using type = std::decay_t<decltype(std::declval<EvalFn &>()(
        std::declval<std::span<const Genome>>())[0])>;
};

template <typename EvalFn, typename Genome>
    requires(Evaluator<EvalFn, Genome> || BatchEvaluator<EvalFn, Genome>)
using AnyEvaluatedScore = typename AnyEvaluatedScoreHelper<EvalFn, Genome>::type;

template <typename BetterFn, typename EvalFn, typename Genome>
concept AnyScoreComparator =
    (Evaluator<EvalFn, Genome> || BatchEvaluator<EvalFn, Genome>) &&
    BetterPredicate<BetterFn, AnyEvaluatedScore<EvalFn, Genome>>;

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

#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
namespace detail {

class BatchThreadPool {
  public:
    explicit BatchThreadPool(int num_workers)
        : num_bg_(std::max(0, num_workers - 1)) {
        workers_.reserve(static_cast<std::size_t>(num_bg_));
        for (int w = 0; w < num_bg_; ++w) {
            workers_.emplace_back([this, w]() { worker_loop(w); });
        }
    }

    ~BatchThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            stop_ = true;
        }
        cv_work_.notify_all();
    }

    BatchThreadPool(const BatchThreadPool &) = delete;
    BatchThreadPool &operator=(const BatchThreadPool &) = delete;

    [[nodiscard]] int total_workers() const noexcept { return num_bg_ + 1; }

    void run(int active_workers, const std::function<void(int)> &task) {
        if (active_workers <= 1 || num_bg_ == 0) {
            task(0);
            return;
        }
        std::lock_guard<std::mutex> call_lock(call_mtx_);
        const int bg_to_use = std::min(num_bg_, active_workers - 1);
        std::vector<std::exception_ptr> errors(static_cast<std::size_t>(bg_to_use + 1));

        {
            std::lock_guard<std::mutex> lock(mtx_);
            current_task_ = &task;
            current_errors_ = &errors;
            active_bg_ = bg_to_use;
            remaining_ = bg_to_use;
            ++generation_;
        }
        cv_work_.notify_all();

        // Calling thread executes the last worker slot (index = bg_to_use)
        try {
            task(bg_to_use);
        } catch (...) {
            errors[static_cast<std::size_t>(bg_to_use)] = std::current_exception();
        }

        {
            std::unique_lock<std::mutex> lock(mtx_);
            cv_done_.wait(lock, [&]() { return remaining_ == 0; });
            current_task_ = nullptr;
            current_errors_ = nullptr;
        }

        for (const auto &eptr : errors) {
            if (eptr) {
                std::rethrow_exception(eptr);
            }
        }
    }

  private:
    void worker_loop(int worker_id) {
        std::size_t seen_gen = 0;
        while (true) {
            const std::function<void(int)> *task_ptr = nullptr;
            std::vector<std::exception_ptr> *errors_ptr = nullptr;
            bool run_this = false;

            {
                std::unique_lock<std::mutex> lock(mtx_);
                cv_work_.wait(lock, [&]() { return stop_ || generation_ != seen_gen; });
                if (stop_) {
                    return;
                }
                seen_gen = generation_;
                if (worker_id < active_bg_) {
                    task_ptr = current_task_;
                    errors_ptr = current_errors_;
                    run_this = true;
                }
            }

            if (run_this) {
                try {
                    (*task_ptr)(worker_id);
                } catch (...) {
                    (*errors_ptr)[static_cast<std::size_t>(worker_id)] = std::current_exception();
                }
                std::lock_guard<std::mutex> lock(mtx_);
                if (--remaining_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    int num_bg_ = 0;
    std::mutex call_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::size_t generation_ = 0;
    int active_bg_ = 0;
    int remaining_ = 0;
    bool stop_ = false;
    const std::function<void(int)> *current_task_ = nullptr;
    std::vector<std::exception_ptr> *current_errors_ = nullptr;
    std::vector<std::jthread> workers_;
};

} // namespace detail
#endif

/**
 * @brief Wraps a thread-safe scalar evaluator into a multi-threaded `BatchEvaluator`.
 *
 * Reuses a lightweight worker pool across batches (with the calling thread executing the final
 * chunk) and falls back to sequential execution when `threads == 1`, `candidates.size() < 2`,
 * or on single-threaded Emscripten builds without pthreads.
 */
template <typename EvalFn>
class ParallelBatchEvaluator : public concepts::BatchEvaluatorTag {
  public:
    explicit ParallelBatchEvaluator(EvalFn eval, int num_threads = 0)
        : eval_(std::move(eval)), num_threads_(num_threads) {
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        if (hw <= 0) {
            hw = 2;
        }
        const int requested = (num_threads_ > 0) ? num_threads_ : hw;
        if (requested > 1) {
            pool_ = std::make_shared<detail::BatchThreadPool>(requested);
        }
#endif
    }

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
        const int pool_workers = pool_ ? pool_->total_workers() : 1;
        const int workers = std::min<int>(pool_workers, static_cast<int>(candidates.size()));
#endif

        if (workers <= 1) {
            for (std::size_t i = 0; i < candidates.size(); ++i) {
                scores[i] = eval_(candidates[i]);
            }
            return scores;
        }

#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
        const std::size_t total = candidates.size();
        const std::size_t chunk = (total + static_cast<std::size_t>(workers) - 1) /
                                  static_cast<std::size_t>(workers);
        const int active_workers = static_cast<int>((total + chunk - 1) / chunk);

        pool_->run(active_workers, [&](int w) {
            const std::size_t begin = static_cast<std::size_t>(w) * chunk;
            const std::size_t end = std::min(total, begin + chunk);
            for (std::size_t i = begin; i < end; ++i) {
                scores[i] = eval_(candidates[i]);
            }
        });
#endif
        return scores;
    }

  private:
    EvalFn eval_;
    int num_threads_;
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
    std::shared_ptr<detail::BatchThreadPool> pool_;
#endif
};

template <typename EvalFn>
[[nodiscard]] inline ParallelBatchEvaluator<std::decay_t<EvalFn>> make_parallel_evaluator(
    EvalFn &&eval, int num_threads = 0) {
    return ParallelBatchEvaluator<std::decay_t<EvalFn>>(std::forward<EvalFn>(eval), num_threads);
}

} // namespace gacha
