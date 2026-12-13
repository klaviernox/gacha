#pragma once

#include <stdexcept>

namespace gacha::detail {

/**
 * @brief Enforces a precondition in both Debug and Release builds.
 */
inline void require(bool condition, const char *message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

} // namespace gacha::detail
