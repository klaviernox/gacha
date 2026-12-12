#include "gene_gym/metaheuristics/sa.hpp"

#include <algorithm>
#include <iostream>
#include <random>
#include <vector>

namespace {

int exact_knapsack_dp(const std::vector<int> &weights, const std::vector<int> &values, int capacity) {
    std::vector<int> dp(capacity + 1, 0);
    for (std::size_t i = 0; i < weights.size(); ++i) {
        for (int w = capacity; w >= weights[i]; --w) {
            dp[w] = std::max(dp[w], dp[w - weights[i]] + values[i]);
        }
    }
    return dp[capacity];
}

} // namespace

int main() {
    constexpr int num_items = 40;
    constexpr int capacity = 500;

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> weight_dist(5, 60);
    std::uniform_int_distribution<int> value_dist(10, 150);

    std::vector<int> weights(num_items);
    std::vector<int> values(num_items);
    for (int i = 0; i < num_items; ++i) {
        weights[i] = weight_dist(rng);
        values[i] = value_dist(rng);
    }

    const int exact_opt = exact_knapsack_dp(weights, values, capacity);

    auto evaluate = [&](const std::vector<int> &pick) -> long long {
        int total_w = 0;
        long long total_v = 0;
        for (int i = 0; i < num_items; ++i) {
            if (pick[i]) {
                total_w += weights[i];
                total_v += values[i];
            }
        }
        if (total_w > capacity) {
            // Penalize overweight states proportionally so SA walks back into feasible region.
            return -static_cast<long long>(total_w - capacity) * 1000LL;
        }
        return total_v;
    };

    std::vector<int> initial_state(num_items, 0);
    gene_gym::SAConfig cfg;
    cfg.initial_temp = 2000.0;
    cfg.min_temp = 1e-4;
    cfg.seed = 42;

    auto res = gene_gym::SimulatedAnnealing::solve<std::vector<int>, long long>(
        initial_state,
        evaluate,
        [](long long a, long long b) { return a > b; },
        [&](const std::vector<int> &state, double, std::mt19937 &sa_rng) {
            std::vector<int> next = state;
            std::uniform_int_distribution<int> idx_dist(0, num_items - 1);
            const int idx = idx_dist(sa_rng);
            next[idx] = 1 - next[idx];
            return next;
        },
        gene_gym::cooling::exponential(0.999),
        cfg);

    int used_weight = 0;
    for (int i = 0; i < num_items; ++i) {
        if (res.best_state[i]) {
            used_weight += weights[i];
        }
    }

    std::cout << "0/1 Knapsack (" << num_items << " items, capacity=" << capacity << ")\n";
    std::cout << "  Exact DP optimal : " << exact_opt << "\n";
    std::cout << "  SA best value    : " << res.best_score << " (weight=" << used_weight << ")\n";
    std::cout << "  SA iterations    : " << res.iterations << "\n";

    return 0;
}
