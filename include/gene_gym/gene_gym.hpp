#pragma once

/**
 * @file gene_gym.hpp
 * @brief Umbrella header including all utilities, metaheuristics, and exact search solvers.
 */

// Utilities
#include "utilities/benchmarks.hpp"
#include "utilities/bounds.hpp"
#include "utilities/concepts.hpp"
#include "utilities/dsu.hpp"
#include "utilities/graph_generator.hpp"
#include "utilities/operators.hpp"
#include "utilities/pareto.hpp"
#include "utilities/result.hpp"
#include "utilities/svg.hpp"
#include "utilities/validation.hpp"

// Metaheuristics
#include "metaheuristics/aco.hpp"
#include "metaheuristics/coeas.hpp"
#include "metaheuristics/de.hpp"
#include "metaheuristics/ga.hpp"
#include "metaheuristics/hlns.hpp"
#include "metaheuristics/nsga2.hpp"
#include "metaheuristics/pso.hpp"
#include "metaheuristics/sa.hpp"
#include "metaheuristics/tabu.hpp"
#include "metaheuristics/woa.hpp"

// Exact / Graph Search
#include "search/moastar.hpp"
