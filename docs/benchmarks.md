# Benchmarks & Plotting

All example executables are built automatically when `GENE_GYM_BUILD_EXAMPLES=ON` (default when `gene-gym` is the top-level CMake project).

## Executables

| Binary | Algorithms Compared | Typical Command |
|---|---|---|
| `continuous_benchmark` | `ParticleSwarm` (clamp) vs `WhaleOptimization` (reflect) vs `DifferentialEvolution` (`rand/1`, `best/1`) vs `GeneticAlgorithm` vs `SimulatedAnnealing` | `./build/continuous_benchmark --dim 10 --epochs 350 --func rastrigin --svg docs/images/rastrigin_convergence.svg` |
| `mo_benchmark` | `NSGA2` on continuous `ZDT1` / `ZDT3` and bi-objective 12-city TSP | `./build/mo_benchmark --dim 10 --epochs 250 --svg-problem zdt3 --svg docs/images/zdt3_pareto.svg` |
| `tsp_benchmark` | Exact DP vs Greedy vs `SA` vs `ACO` vs `Perm-GA` vs `TraceGuidedHLNS` on Euclidean TSP | `./build/tsp_benchmark --min-n 5 --max-n 16 --csv tsp.csv` |
| `grid_routing_benchmark` | Exact `GridMOAStar` vs `Perm-GA` vs `TraceGuidedHLNS` on 1-obj waypoint routing, plus 3-obj Pareto front | `./build/grid_routing_benchmark --svg docs/images/grid_moastar_pareto.svg` |
| `min_ball_benchmark` | `ContinuousPSO` vs `SimulatedAnnealing` (+ 3D ternary search baseline) on Minimum Enclosing Ball | `./build/min_ball_benchmark --min-dim 3 --max-dim 30 --csv min_ball.csv` |
| `max_cut_benchmark` | `BinaryMaxCutPSO` vs `HybridMaxCutPSO` (PSO+SA) vs `TabuSearch` on sparse graphs | `./build/max_cut_benchmark --min-n 5 --max-n 50 --csv max_cut.csv` |
| `knapsack_sa` | `SimulatedAnnealing` vs Exact DP on 0/1 Knapsack | `./build/knapsack_sa` |
| `scheduling_ga_woa` | `GeneticAlgorithm` vs `WhaleOptimization` vs `HybridGAWOA` vs `COEAS` on synthetic task scheduling | `./build/scheduling_ga_woa` |

## Zero-Dependency SVG Export (`utilities/svg.hpp`)

`continuous_benchmark`, `mo_benchmark`, and `grid_routing_benchmark` accept `--svg <path>` to export vector charts directly from C++ without Python:

```bash
./build/continuous_benchmark --dim 10 --epochs 350 --func rastrigin --svg docs/images/rastrigin_convergence.svg
./build/mo_benchmark --dim 10 --epochs 250 --svg-problem zdt3 --svg docs/images/zdt3_pareto.svg
./build/grid_routing_benchmark --svg docs/images/grid_moastar_pareto.svg
```

- `continuous_benchmark --func <sphere|rastrigin|rosenbrock|ackley>` plots log10 convergence curves across the tested solvers.
- `mo_benchmark --svg-problem <zdt1|zdt3>` plots the evolved `NSGA2` rank-0 population alongside the analytical Pareto front `PF*`.
- `grid_routing_benchmark --svg <path>` draws the 11x11 maze, hazard cells, mandatory keypoints, and representative 3-objective Pareto paths.

## Plotting CSV Results

Requires Python 3 with `matplotlib`:

```bash
python scripts/plot_results.py convergence conv.csv --logy --out conv.png
python scripts/plot_results.py tsp tsp.csv --out tsp.png
python scripts/plot_results.py min_ball min_ball.csv --out min_ball.png
python scripts/plot_results.py max_cut max_cut.csv --out max_cut.png
```
