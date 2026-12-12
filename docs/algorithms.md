# Algorithms & Utilities

All headers live under `include/gene_gym/` and require only the C++17 standard library. Include `<gene_gym/gene_gym.hpp>` for everything, or include individual headers below.

## Exact Graph Search (`include/gene_gym/search/`)

| Header | Main API | Notes |
|---|---|---|
| `search/moastar.hpp` | `GridMOAStar::solve` | NAMOA\*-style Multi-Objective A\* on 4-neighbor obstacle grids with optional mandatory keypoints, Tarjan dead-end trimming, corridor contraction, backward Dijkstra + Kruskal MST admissible heuristic, and Pareto dominance pruning |

## Metaheuristics (`include/gene_gym/metaheuristics/`)

| Header | Main API | Problem Domains & Notes |
|---|---|---|
| `metaheuristics/ga.hpp` | `GeneticAlgorithm::solve`, `solve_discrete`, `solve_permutation` | Generic $(\mu + \lambda)$ elitist GA; permutation mode uses Order Crossover (OX1) and swap/2-opt mutation |
| `metaheuristics/hlns.hpp` | `LargeNeighborhoodSearch::solve`, `TraceGuidedHLNS::solve_permutation` | Destroy-and-Repair LNS and permutation GA combined with an elite edge-transition trace matrix |
| `metaheuristics/nsga2.hpp` | `NSGA2::solve`, `solve_continuous`, `solve_permutation` | Non-dominated Sorting GA-II with crowding distance, SBX crossover, and polynomial mutation |
| `metaheuristics/coeas.hpp` | `COEAS::solve`, `solve_discrete` | Dual-population Cooperative EA ($P_C$ strict + $P_D$ relaxed helper + elite archive $EA$) |
| `metaheuristics/de.hpp` | `DifferentialEvolution::minimize` | Continuous minimization (`DEStrategy::Rand1Bin` and `DEStrategy::Best1Bin`) with optional `ContinuousBounds` |
| `metaheuristics/woa.hpp` | `WhaleOptimization::minimize`, `solve_discrete`, `HybridGAWOA::solve_discrete` | Continuous/discrete Whale Optimization and hybrid GA+WOA (`HGWA`) switching on stagnation |
| `metaheuristics/pso.hpp` | `ContinuousPSO::minimize`, `BinaryMaxCutPSO::solve`, `HybridMaxCutPSO::solve` | Continuous PSO with optional bounds, binary Max-Cut PSO, and hybrid PSO+SA refinement |
| `metaheuristics/sa.hpp` | `SimulatedAnnealing::solve` | Generic `solve<State, Score>` with `exponential`, `linear`, `inverse`, `quick`, and `logarithmic` cooling schedules |
| `metaheuristics/tabu.hpp` | `TabuSearch::solve` | Generic short-term recency Tabu Search (`tabu_tenure`) with aspiration criterion |
| `metaheuristics/aco.hpp` | `AntColonyTSP::solve`, `nearest_neighbor_tsp` | Ant System TSP solver and nearest-neighbor greedy baseline |

## Utilities (`include/gene_gym/utilities/`)

| Header | Main API | Notes |
|---|---|---|
| `utilities/bounds.hpp` | `ContinuousBounds`, `apply_bounds` | `BoundaryMode::Unconstrained`, `Clamp`, and `Reflect` domain policies shared across `PSO`, `WOA`, and `DE` |
| `utilities/benchmarks.hpp` | `benchmarks::sphere`, `rastrigin`, `rosenbrock`, `ackley`, `zdt1`, `zdt3` | Single-objective and bi-objective (`ZDT1`, `ZDT3`) standard test functions |
| `utilities/dsu.hpp` | `DisjointSetUnion` | Path compression + union by size |
| `utilities/graph_generator.hpp` | `graph::random_tree`, `random_graph`, `complete_graph`, `sparse_graph`, `bipartite_graph`, `weighted_complete_graph` | Deterministic seeded graph and TSP distance matrix generators |
| `utilities/pareto.hpp` | `pareto::ParetoMap`, `strictly_dominates`, `weakly_dominates`, `filter_nondominated` | Arbitrary-dimension minimization Pareto front container and dominance helpers |

## Convergence History

Every iterative solver config (`PSOConfig`, `WOAConfig`, `HybridGAWOAConfig`, `DEConfig`, `SAConfig`, `TabuConfig`, `ACOConfig`, `GAConfig`, `COEASConfig`, `LNSConfig`, `HLNSConfig`, `NSGA2Config`) accepts:

```cpp
cfg.record_history = true;
```

When enabled, the corresponding result struct populates `result.history` with the best-so-far objective value after each epoch or iteration (empty by default to avoid allocations when not needed).
