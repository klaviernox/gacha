#pragma once

#include "../core/validation.hpp"

#include <cassert>
#include <numeric>
#include <utility>
#include <vector>

namespace gacha {

/**
 * @brief Disjoint Set Union (Union-Find) with path compression and union by size.
 */
class DisjointSetUnion {
  public:
    explicit DisjointSetUnion(int size)
        : parent_(size > 0 ? size : 0), comp_size_(size > 0 ? size : 0, 1), components_(size), size_(size) {
        detail::require(size > 0, "DisjointSetUnion: size must be > 0");
        std::iota(parent_.begin(), parent_.end(), 0);
    }

    [[nodiscard]] int size() const noexcept { return size_; }

    [[nodiscard]] int component_count() const noexcept { return components_; }

    [[nodiscard]] bool is_connected() const noexcept { return components_ == 1; }

    int find(int u) {
        assert(0 <= u && u < size_);
        while (parent_[u] != u) {
            parent_[u] = parent_[parent_[u]];
            u = parent_[u];
        }
        return u;
    }

    [[nodiscard]] bool same(int u, int v) {
        assert(0 <= u && u < size_);
        assert(0 <= v && v < size_);
        return find(u) == find(v);
    }

    /**
     * @brief Merge components containing u and v.
     * @return Root of the merged component.
     */
    int merge(int u, int v) {
        assert(0 <= u && u < size_);
        assert(0 <= v && v < size_);
        u = find(u);
        v = find(v);
        if (u == v) {
            return u;
        }
        if (comp_size_[u] > comp_size_[v]) {
            std::swap(u, v);
        }
        parent_[u] = v;
        comp_size_[v] += comp_size_[u];
        --components_;
        return v;
    }

  private:
    std::vector<int> parent_;
    std::vector<int> comp_size_;
    int components_;
    int size_;
};

} // namespace gacha
