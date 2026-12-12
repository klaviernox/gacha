#pragma once

#include <cmath>
#include <cstdint>
#include <functional>
#include <random>
#include <utility>
#include <vector>

namespace gene_gym {

struct SAConfig {
    double initial_temp = 3000.0;
    double min_temp = 1e-12;
    int max_iterations = 0; // 0 means unlimited (stop by min_temp)
    bool record_history = false;
    std::uint32_t seed = std::random_device{}();
};

template <typename State, typename Score>
struct SAResult {
    Score best_score;
    State best_state;
    int iterations = 0;
    std::vector<Score> history{};
};

namespace cooling {

using Schedule = std::function<double(double temp, int iter)>;

inline Schedule exponential(double alpha = 0.998) {
    return [alpha](double temp, int) { return temp * alpha; };
}

inline Schedule linear(double step = 0.168) {
    return [step](double temp, int) { return temp - step; };
}

inline Schedule inverse(double beta = 0.0012) {
    return [beta](double temp, int) { return temp / (beta * temp + 1.0); };
}

inline Schedule quick() {
    return [](double temp, int iter) { return temp / static_cast<double>(iter + 1); };
}

inline Schedule logarithmic(double c = 3000.0) {
    return [c](double, int iter) { return c / (std::log1p(static_cast<double>(iter)) + 1.0); };
}

} // namespace cooling

/**
 * @brief Generic Simulated Annealing solver.
 */
class SimulatedAnnealing {
  public:
    template <typename State, typename Score, typename EvalFn, typename BetterFn, typename PerturbFn>
    static SAResult<State, Score> solve(const State &initial_state,
                                        EvalFn &&evaluate,
                                        BetterFn &&is_better,
                                        PerturbFn &&perturb,
                                        const cooling::Schedule &schedule = cooling::exponential(),
                                        const SAConfig &config = {}) {
        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

        State current_state = initial_state;
        Score current_score = evaluate(current_state);

        State best_state = current_state;
        Score best_score = current_score;

        double temperature = config.initial_temp;
        int iter = 0;
        std::vector<Score> history;
        if (config.record_history && config.max_iterations > 0) {
            history.reserve(config.max_iterations);
        }

        while (temperature > config.min_temp) {
            if (config.max_iterations > 0 && iter >= config.max_iterations) {
                break;
            }

            State candidate_state = perturb(current_state, temperature, rng);
            Score candidate_score = evaluate(candidate_state);

            if (is_better(candidate_score, current_score)) {
                current_state = std::move(candidate_state);
                current_score = candidate_score;
                if (is_better(current_score, best_score)) {
                    best_state = current_state;
                    best_score = current_score;
                }
            } else {
                const double diff =
                    std::abs(static_cast<double>(candidate_score) - static_cast<double>(current_score));
                const double accept_prob = std::exp(-diff / temperature);
                if (accept_prob > unit_dist(rng)) {
                    current_state = std::move(candidate_state);
                    current_score = candidate_score;
                }
            }

            if (config.record_history) {
                history.push_back(best_score);
            }

            ++iter;
            temperature = schedule(temperature, iter);
        }

        return SAResult<State, Score>{best_score, std::move(best_state), iter, std::move(history)};
    }
};

} // namespace gene_gym
