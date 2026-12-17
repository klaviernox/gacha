#pragma once

#include "../../core/constraints.hpp"
#include "../../core/pareto.hpp"
#include "../../core/result.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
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
    const bool a_feas = a.violation <= 0.0;
    const bool b_feas = b.violation <= 0.0;
    if (a_feas && !b_feas) {
        return true;
    }
    if (!a_feas && b_feas) {
        return false;
    }
    if (!a_feas && !b_feas) {
        return a.violation < b.violation;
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
        for (int q = p + 1; q < n; ++q) {
            const std::size_t sq = static_cast<std::size_t>(q);
            if (dominates(pop[sp], pop[sq])) {
                dominated_list[sp].push_back(q);
                ++dom_count[sq];
            } else if (dominates(pop[sq], pop[sp])) {
                dominated_list[sq].push_back(p);
                ++dom_count[sp];
            }
        }
    }
    for (int p = 0; p < n; ++p) {
        const std::size_t sp = static_cast<std::size_t>(p);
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

    constexpr std::uint64_t kBinomCap = 1'000'000'000ULL;
    auto binom = [](int n, int k) -> std::uint64_t {
        k = std::min(k, n - k);
        std::uint64_t res = 1;
        for (int i = 1; i <= k; ++i) {
            const std::uint64_t num = static_cast<std::uint64_t>(n - k + i);
            const std::uint64_t den = static_cast<std::uint64_t>(i);
            const std::uint64_t g1 = std::gcd(res, den);
            const std::uint64_t r = res / g1;
            const std::uint64_t d1 = den / g1;
            const std::uint64_t g2 = std::gcd(num, d1);
            const std::uint64_t n2 = num / g2;
            const std::uint64_t d2 = d1 / g2;
            if (n2 > 0 && r > kBinomCap / n2) {
                return kBinomCap;
            }
            res = (r * n2) / d2;
            if (res >= kBinomCap) {
                return kBinomCap;
            }
        }
        return res;
    };
    const std::uint64_t target = static_cast<std::uint64_t>(std::max(1, target_pop));
    int best_h = 1;
    std::uint64_t best_diff = std::numeric_limits<std::uint64_t>::max();
    for (int h = 1; h <= 40; ++h) {
        const std::uint64_t cnt = binom(h + num_obj - 1, num_obj - 1);
        const std::uint64_t diff = (cnt >= target) ? (cnt - target) : (target - cnt);
        if (diff < best_diff) {
            best_diff = diff;
            best_h = h;
        }
        if (cnt >= target && diff > best_diff) {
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
