#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <utility>
#include <vector>

namespace gene_gym::pareto {

using CostVector = std::vector<double>;

/**
 * @brief Strict weak ordering over multi-objective cost vectors (lexicographical).
 */
struct LexCostLess {
    bool operator()(const CostVector &a, const CostVector &b) const {
        return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end());
    }
};

/**
 * @brief Returns true iff a weakly dominates b in minimization (a[i] <= b[i] + eps for all i).
 */
inline bool weakly_dominates(const CostVector &a, const CostVector &b, double eps = 0.0) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] > b[i] + eps) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Returns true iff a strictly Pareto-dominates b in minimization
 *        (a <= b + eps elementwise and a[i] < b[i] - eps for at least one objective i).
 */
inline bool strictly_dominates(const CostVector &a, const CostVector &b, double eps = 0.0) {
    if (a.size() != b.size()) {
        return false;
    }
    bool better_in_one = false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] > b[i] + eps) {
            return false;
        }
        if (a[i] < b[i] - eps) {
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
inline std::vector<CostVector> filter_nondominated(const std::vector<CostVector> &points,
                                                   double eps = 0.0) {
    std::vector<CostVector> front;
    for (const auto &p : points) {
        bool is_dominated = false;
        bool duplicate = false;
        for (const auto &q : front) {
            if (q == p) {
                duplicate = true;
                break;
            }
            if (strictly_dominates(q, p, eps)) {
                is_dominated = true;
                break;
            }
        }
        if (duplicate || is_dominated) {
            continue;
        }
        front.erase(std::remove_if(front.begin(),
                                   front.end(),
                                   [&](const CostVector &q) {
                                       return strictly_dominates(p, q, eps);
                                   }),
                    front.end());
        front.push_back(p);
    }
    std::sort(front.begin(), front.end(), LexCostLess{});
    return front;
}

} // namespace gene_gym::pareto
