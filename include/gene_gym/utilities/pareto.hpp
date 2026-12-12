#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

namespace gene_gym::pareto {

using CostVector = std::vector<double>;

/**
 * @brief Strict weak ordering over multi-objective cost vectors (lexicographical).
 */
struct LexCostLess {
    static bool operator()(std::span<const double> a, std::span<const double> b) {
        return std::ranges::lexicographical_compare(a, b);
    }
};

/**
 * @brief Returns true iff a weakly dominates b in minimization (a[i] <= b[i] + eps for all i).
 */
[[nodiscard]] inline bool weakly_dominates(std::span<const double> a,
                                           std::span<const double> b,
                                           double eps = 0.0) {
    if (a.size() != b.size()) {
        return false;
    }
    return std::ranges::all_of(std::views::zip(a, b),
                               [eps](const auto &pair) { return std::get<0>(pair) <= std::get<1>(pair) + eps; });
}

/**
 * @brief Returns true iff a strictly Pareto-dominates b in minimization
 *        (a <= b + eps elementwise and a[i] < b[i] - eps for at least one objective i).
 */
[[nodiscard]] inline bool strictly_dominates(std::span<const double> a,
                                             std::span<const double> b,
                                             double eps = 0.0) {
    if (a.size() != b.size()) {
        return false;
    }
    bool better_in_one = false;
    for (auto [va, vb] : std::views::zip(a, b)) {
        if (va > vb + eps) {
            return false;
        }
        if (va < vb - eps) {
            better_in_one = true;
        }
    }
    return better_in_one;
}

/**
 * @brief Associative container maintaining an arbitrary-dimensional minimization Pareto front.
 *
 * Keys are stored ordered lexicographically and can be pruned incrementally whenever a
 * strictly better cost vector is discovered.
 */
template <typename Value>
class ParetoMap {
  public:
    using MapType = std::map<CostVector, Value, LexCostLess>;
    using iterator = typename MapType::iterator;
    using const_iterator = typename MapType::const_iterator;

    bool empty() const noexcept { return entries_.empty(); }
    std::size_t size() const noexcept { return entries_.size(); }

    const_iterator begin() const noexcept { return entries_.begin(); }
    const_iterator end() const noexcept { return entries_.end(); }
    iterator begin() noexcept { return entries_.begin(); }
    iterator end() noexcept { return entries_.end(); }

    Value *find(const CostVector &cost) {
        auto it = entries_.find(cost);
        return (it == entries_.end()) ? nullptr : &it->second;
    }

    const Value *find(const CostVector &cost) const {
        auto it = entries_.find(cost);
        return (it == entries_.end()) ? nullptr : &it->second;
    }

    /**
     * @brief Returns true if any entry in this front strictly dominates @p cost.
     */
    bool dominates(const CostVector &cost) const {
        for (const auto &[existing, _] : entries_) {
            if (strictly_dominates(existing, cost)) {
                return true;
            }
        }
        return false;
    }

    /**
     * @brief Removes every entry strictly dominated by @p cost, invoking @p on_erase(cost, value)
     *        before each erasure.
     */
    template <typename Callback>
    void erase_dominated_by(const CostVector &cost, Callback &&on_erase) {
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (strictly_dominates(cost, it->first)) {
                on_erase(it->first, it->second);
                it = entries_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void erase(const CostVector &cost) { entries_.erase(cost); }

    void insert_or_assign(const CostVector &cost, Value value) {
        entries_.insert_or_assign(cost, std::move(value));
    }

  private:
    MapType entries_;
};

/**
 * @brief Filters an arbitrary collection of objective vectors down to unique non-dominated points.
 */
[[nodiscard]] inline std::vector<CostVector> filter_nondominated(std::span<const CostVector> points,
                                                                 double eps = 0.0) {
    std::vector<CostVector> front;
    for (const auto &p : points) {
        const bool skip = std::ranges::any_of(front, [&](const CostVector &q) {
            return q == p || strictly_dominates(q, p, eps);
        });
        if (skip) {
            continue;
        }
        std::erase_if(front, [&](const CostVector &q) {
            return strictly_dominates(p, q, eps);
        });
        front.push_back(p);
    }
    std::ranges::sort(front, LexCostLess{});
    return front;
}

} // namespace gene_gym::pareto
