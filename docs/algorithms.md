# Algorithms & Utilities

All headers live under `include/gene_gym/` and require only the C++23 standard library (`cxx_std_23`). Include `<gene_gym/gene_gym.hpp>` for everything, or include individual headers below.

## Unified API Contract

- **Entry naming by problem encoding**:
  - Generic kernel: `Solver::solve(...)` for custom state/genome representations
  - Continuous optimization: `solve_continuous(dimension, low, high, fitness, config)` and `solve_continuous(dimension, bounds, fitness, config)`
  - Integer vectors: `solve_discrete(dimension, min_val, max_val, eval, [is_better,] config)`
  - Permutations: `solve_permutation(n, eval, [is_better,] config)`
- **Default minimization**: `is_better` is optional on all discrete/permutation convenience wrappers (`std::less<>` by default; pass `std::greater<>{}` to maximize).
- **Single-objective result type** ([utilities/result.hpp](file:///c:/Users/LZY/workspace/gene-gym/include/gene_gym/utilities/result.hpp)): every single-objective solver returns `OptimizationResult<Solution, Score>` with uniform fields: `best_score`, `best_solution`, `converged_step`, `total_steps`, and `history`.
- **Domain-agnostic metaheuristics**: every algorithm in `include/gene_gym/metaheuristics/` is decoupled from problem-specific schemas (graph adjacency matrices, TSP layouts, etc.) and validates preconditions at entry with `std::invalid_argument` even in Release builds.

## Exact Graph Search (`include/gene_gym/search/`)

| Header | Main API | Notes |
|---|---|---|
| `search/moastar.hpp` | `GridMOAStar::solve` | NAMOA\*-style Multi-Objective A\* on 4-neighbor obstacle grids with optional mandatory keypoints, Tarjan dead-end trimming, corridor contraction, backward Dijkstra + Kruskal MST admissible heuristic, and Pareto dominance pruning |

## Metaheuristics (`include/gene_gym/metaheuristics/`)

| Header | Main API | Problem Domains & Notes |
|---|---|---|
| `metaheuristics/ga.hpp` | `GeneticAlgorithm::solve`, `solve_continuous`, `solve_discrete`, `solve_permutation` | Generic $(\mu + \lambda)$ elitist GA; SBX/polynomial mutation for continuous, OX1 + swap/2-opt for permutation |
| `metaheuristics/hlns.hpp` | `LargeNeighborhoodSearch::solve`, `TraceGuidedHLNS::solve_permutation` | Destroy-and-Repair LNS and permutation GA combined with an elite edge-transition trace matrix |
| `metaheuristics/nsga2.hpp` | `NSGA2::solve`, `solve_continuous`, `solve_discrete`, `solve_permutation` | Non-dominated Sorting GA-II with crowding distance, SBX crossover, and polynomial mutation |
| `metaheuristics/coeas.hpp` | `COEAS::solve`, `solve_discrete`, `solve_permutation` | Dual-population Cooperative EA ($P_C$ strict + $P_D$ relaxed helper + elite archive $EA$, scalar fitness maximization) |
| `metaheuristics/de.hpp` | `DifferentialEvolution::solve_continuous` | Continuous minimization (`DEStrategy::Rand1Bin` and `DEStrategy::Best1Bin`) with `ContinuousBounds` |
| `metaheuristics/woa.hpp` | `WhaleOptimization::solve_continuous`, `solve_discrete`, `HybridGAWOA::solve_discrete` | Continuous/discrete Whale Optimization and hybrid GA+WOA (`HGWA`) switching on stagnation |
| `metaheuristics/pso.hpp` | `ParticleSwarm::solve_continuous`, `ParticleSwarm::solve_discrete`, `HybridPSOSA::solve_discrete` | Domain-agnostic continuous & discrete PSO, plus hybrid PSO+SA discrete refinement |
| `metaheuristics/sa.hpp` | `SimulatedAnnealing::solve`, `solve_continuous`, `solve_discrete`, `solve_permutation` | Generic & out-of-the-box Simulated Annealing with 5 cooling schedules |
| `metaheuristics/tabu.hpp` | `TabuSearch::solve`, `solve_discrete`, `solve_permutation` | Generic & out-of-the-box Tabu Search (`tabu_tenure`) with aspiration criterion |
| `metaheuristics/aco.hpp` | `AntColony::solve_permutation`, `AntColony::heuristic_from_costs` | Domain-agnostic Rank-Based Ant System for arbitrary permutation optimization (optional edge heuristic matrix) |

## Utilities (`include/gene_gym/utilities/`)

| Header | Main API | Notes |
|---|---|---|
| `utilities/result.hpp` | `OptimizationResult<Solution, Score>`, `ExpectedResult<T>`, `try_solve` | Unified return type and `std::expected`-based non-throwing solver wrapper |
| `utilities/concepts.hpp` | `concepts::{RngInitializer, Evaluator, ScoreComparator, ContinuousObjective, MultiObjectiveObjective, ...}` | C++20/23 concept constraints and C++23 `static operator()` comparators (`LessComparator`, `GreaterComparator`) |
| `utilities/bounds.hpp` | `ContinuousBounds`, `apply_bounds` | `BoundaryMode::Unconstrained`, `Clamp`, and `Reflect` domain policies shared across all continuous solvers |
| `utilities/benchmarks.hpp` | `benchmarks::sphere`, `rastrigin`, `rosenbrock`, `ackley`, `zdt1`, `zdt3` | Single-objective and bi-objective (`ZDT1`, `ZDT3`) standard test functions |
| `utilities/dsu.hpp` | `DisjointSetUnion` | Path compression + union by size |
| `utilities/graph_generator.hpp` | `graph::random_tree`, `random_graph`, `complete_graph`, `sparse_graph`, `bipartite_graph`, `weighted_complete_graph` | Deterministic seeded graph and TSP distance matrix generators |
| `utilities/operators.hpp` | `detail::{sbx_crossover, polynomial_mutation, random_discrete, mutate_discrete, random_permutation, order_crossover, mutate_permutation, apply_2opt}` | Shared continuous, discrete, and permutation operators reused across solvers |
| `utilities/pareto.hpp` | `pareto::ParetoMap`, `strictly_dominates`, `weakly_dominates`, `filter_nondominated` | Arbitrary-dimension minimization Pareto front container and dominance helpers |
| `utilities/svg.hpp` | `svg::render_convergence`, `svg::render_pareto_front`, `svg::render_xy_chart`, `svg::render_dual_xy_chart`, `svg::render_grid_paths`, `svg::render_tsp_tour`, `svg::render_enclosing_ball`, `svg::save_svg` | Zero-dependency standalone `.svg` vector export for plots, scaling benchmarks, and spatial layouts |
| `utilities/validation.hpp` | `detail::require` | Release-active precondition checks throwing `std::invalid_argument` |

## Convergence History

Every iterative solver config (`PSOConfig`, `WOAConfig`, `HybridGAWOAConfig`, `DEConfig`, `SAConfig`, `TabuConfig`, `ACOConfig`, `GAConfig`, `COEASConfig`, `LNSConfig`, `HLNSConfig`, `NSGA2Config`) accepts:

```cpp
cfg.record_history = true;
```

When enabled, `result.history` records the best-so-far objective value (or rank-0 front snapshot in `NSGA2`) after each epoch or iteration.
