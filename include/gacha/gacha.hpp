#pragma once

/**
 * @file gacha.hpp
 * @brief Gacha (Global, Adaptive & Combinatorial Heuristic Algorithms) umbrella header.
 */

// Core
#include "core/batch_eval.hpp"
#include "core/bounds.hpp"
#include "core/concepts.hpp"
#include "core/constraints.hpp"
#include "core/observer.hpp"
#include "core/pareto.hpp"
#include "core/result.hpp"
#include "core/stop.hpp"
#include "core/validation.hpp"

// Encodings & Operators
#include "encoding/continuous.hpp"
#include "encoding/discrete.hpp"
#include "encoding/mixed.hpp"
#include "encoding/permutation.hpp"

// Algorithms - Trajectory
#include "algorithms/trajectory/alns.hpp"
#include "algorithms/trajectory/ils.hpp"
#include "algorithms/trajectory/lns.hpp"
#include "algorithms/trajectory/sa.hpp"
#include "algorithms/trajectory/tabu.hpp"

// Algorithms - Evolutionary
#include "algorithms/evolutionary/cmaes.hpp"
#include "algorithms/evolutionary/coeas.hpp"
#include "algorithms/evolutionary/de.hpp"
#include "algorithms/evolutionary/ga.hpp"
#include "algorithms/evolutionary/lshade.hpp"
#include "algorithms/evolutionary/moead.hpp"
#include "algorithms/evolutionary/nsga2.hpp"
#include "algorithms/evolutionary/nsga3.hpp"

// Algorithms - Swarm
#include "algorithms/swarm/aco.hpp"
#include "algorithms/swarm/pso.hpp"
#include "algorithms/swarm/woa.hpp"

// Algorithms - Hybrids
#include "algorithms/hybrids/ga_woa.hpp"
#include "algorithms/hybrids/pso_sa.hpp"
#include "algorithms/hybrids/trace_hlns.hpp"

// Algorithms - Graph Search
#include "algorithms/graph/grid_moastar.hpp"

// Algorithms - Surrogate & Bayesian Optimization
#include "algorithms/surrogate/bo.hpp"
#include "algorithms/surrogate/gp.hpp"

// Algorithms - Tree & Sequential Search
#include "algorithms/search/mcts.hpp"

// Benchmarks & Metrics
#include "benchmarks/engineering.hpp"
#include "benchmarks/functions.hpp"
#include "benchmarks/graph_generator.hpp"
#include "metrics/experiment.hpp"
#include "metrics/multi_objective.hpp"
#include "metrics/single_objective.hpp"

// Utilities & Visualization
#include "utilities/dsu.hpp"
#include "utilities/linalg/cholesky.hpp"
#include "utilities/linalg/eigen.hpp"
#include "utilities/sampling/normal.hpp"
#include "utilities/sampling/quasi_random.hpp"
#include "utilities/svg.hpp"
