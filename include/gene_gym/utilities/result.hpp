#pragma once

#include <vector>

namespace gene_gym {

/**
 * @brief Unified result structure returned by all single-objective optimizers.
 */
template <typename Solution, typename Score = double>
struct OptimizationResult {
    Score best_score{};
    Solution best_solution{};
    int converged_step = 0;
    int total_steps = 0;
    std::vector<Score> history{};
};

} // namespace gene_gym
