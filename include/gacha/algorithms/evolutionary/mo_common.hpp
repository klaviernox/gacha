#pragma once

#include "../../core/constraints.hpp"
#include "../../core/pareto.hpp"
#include "../../core/result.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace gacha::detail::mo {

template <typename Genome>
struct MOIndividual {
    Genome genome;
    pareto::CostVector objectives;
    double violation = 0.0;
    int rank = 0;
    double crowding = 0.0;
};

template <typename Genome>
[[nodiscard]] inline bool dominates(const MOIndividual<Genome> &a,
                                    const MOIndividual<Genome> &b) noexcept {
    if (a.violation > 0.0 || b.violation > 0.0) {
        return constrained_strictly_dominates(
            ConstrainedObjectives{a.objectives, a.violation},
            ConstrainedObjectives{b.objectives, b.violation});
    }
    return pareto::strictly_dominates(a.objectives, b.objectives);
}

template <typename Genome>
inline std::vector<std::vector<int>> fast_nondominated_sort(
    std::vector<MOIndividual<Genome>> &pop) {
    const int n = static_cast<int>(pop.size());
    std::vector<std::vector<int>> dominated_list(static_cast<std::size_t>(n));
    std::vector<int> dom_count(static_cast<std::size_t>(n), 0);
    std::vector<std::vector<int>> fronts;
    fronts.emplace_back();

    for (int p = 0; p < n; ++p) {
        const std::size_t sp = static_cast<std::size_t>(p);
        for (int q = 0; q < n; ++q) {
            if (p == q) {
                continue;
            }
            const std::size_t sq = static_cast<std::size_t>(q);
            if (dominates(pop[sp], pop[sq])) {
                dominated_list[sp].push_back(q);
            } else if (dominates(pop[sq], pop[sp])) {
                ++dom_count[sp];
            }
        }
        if (dom_count[sp] == 0) {
            pop[sp].rank = 0;
            fronts[0].push_back(p);
        }
    }

    int front_idx = 0;
    while (front_idx < static_cast<int>(fronts.size()) &&
           !fronts[static_cast<std::size_t>(front_idx)].empty()) {
        std::vector<int> next_front;
        for (int p : fronts[static_cast<std::size_t>(front_idx)]) {
            for (int q : dominated_list[static_cast<std::size_t>(p)]) {
                const std::size_t sq = static_cast<std::size_t>(q);
                --dom_count[sq];
                if (dom_count[sq] == 0) {
                    pop[sq].rank = front_idx + 1;
                    next_front.push_back(q);
                }
            }
        }
        if (!next_front.empty()) {
            fronts.push_back(std::move(next_front));
        }
        ++front_idx;
    }

    return fronts;
}

inline void simplex_rec(int m,
                        int divisions,
                        int remaining,
                        int idx,
                        std::vector<double> &cur,
                        std::vector<pareto::CostVector> &out) {
    if (idx == m - 1) {
        cur[static_cast<std::size_t>(idx)] =
            static_cast<double>(remaining) / static_cast<double>(divisions);
        out.push_back(cur);
        return;
    }
    for (int v = 0; v <= remaining; ++v) {
        cur[static_cast<std::size_t>(idx)] =
            static_cast<double>(v) / static_cast<double>(divisions);
        simplex_rec(m, divisions, remaining - v, idx + 1, cur, out);
    }
}

[[nodiscard]] inline std::vector<pareto::CostVector> generate_simplex_weights(int num_obj,
                                                                              int target_pop) {
    if (num_obj == 2) {
        const int n = std::max(4, target_pop);
        std::vector<pareto::CostVector> w(static_cast<std::size_t>(n), pareto::CostVector(2));
        for (int i = 0; i < n; ++i) {
            const double alpha = static_cast<double>(i) / static_cast<double>(n - 1);
            w[static_cast<std::size_t>(i)][0] = alpha;
            w[static_cast<std::size_t>(i)][1] = 1.0 - alpha;
        }
        return w;
    }

    auto binom = [](int n, int k) -> long long {
        long long res = 1;
        for (int i = 1; i <= k; ++i) {
            res = res * (n - k + i) / i;
        }
        return res;
    };
    int best_h = 1;
    long long best_diff = std::numeric_limits<long long>::max();
    for (int h = 1; h <= 40; ++h) {
        const long long cnt = binom(h + num_obj - 1, num_obj - 1);
        const long long diff = std::abs(cnt - static_cast<long long>(target_pop));
        if (diff < best_diff) {
            best_diff = diff;
            best_h = h;
        }
        if (cnt >= target_pop && diff > best_diff) {
            break;
        }
    }

    std::vector<pareto::CostVector> weights;
    std::vector<double> cur(static_cast<std::size_t>(num_obj), 0.0);
    simplex_rec(num_obj, best_h, best_h, 0, cur, weights);
    return weights;
}

template <typename Genome>
[[nodiscard]] inline std::vector<ParetoSolution<Genome>> extract_rank0_front(
    const std::vector<MOIndividual<Genome>> &population) {
    std::vector<ParetoSolution<Genome>> front;
    for (const auto &ind : population) {
        if (ind.rank == 0) {
            front.push_back(
                ParetoSolution<Genome>{ind.genome, ind.objectives, ind.crowding, ind.violation});
        }
    }
    std::sort(front.begin(), front.end(),
              [](const ParetoSolution<Genome> &a, const ParetoSolution<Genome> &b) {
                  if (a.violation != b.violation) {
                      return a.violation < b.violation;
                  }
                  return pareto::LexCostLess{}(a.objectives, b.objectives);
              });
    return front;
}

} // namespace gacha::detail::mo
