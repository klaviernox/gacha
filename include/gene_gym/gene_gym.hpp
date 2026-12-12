#pragma once

/**
 * @file gene_gym.hpp
 * @brief Umbrella header including all utilities, metaheuristics, and exact search solvers.
 */

// Utilities
#include "utilities/dsu.hpp"
#include "utilities/graph_generator.hpp"
#include "utilities/pareto.hpp"

// Metaheuristics
#include "metaheuristics/aco.hpp"
#include "metaheuristics/coeas.hpp"
#include "metaheuristics/ga.hpp"
#include "metaheuristics/hlns.hpp"
#include "metaheuristics/pso.hpp"
#include "metaheuristics/sa.hpp"
#include "metaheuristics/woa.hpp"

// Exact / Graph Search
#include "search/moastar.hpp"
