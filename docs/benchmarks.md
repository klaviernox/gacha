# Benchmarks & Plotting

All example executables are built automatically when `GENE_GYM_BUILD_EXAMPLES=ON` (default when `gene-gym` is the top-level CMake project).

## Executables

| Binary | Algorithms Compared | Typical Command |
|---|---|---|
| `continuous_benchmark` | `ContinuousPSO` (clamp) vs `WhaleOptimization` (reflect) vs `DifferentialEvolution` (`rand/1`, `best/1`) on Sphere, Rastrigin, Rosenbrock, Ackley | `./build/continuous_benchmark --dim 10 --epochs 500 --func rastrigin --csv conv.csv` |
| `mo_benchmark` | `NSGA2` on continuous `ZDT1` / `ZDT3` and bi-objective 12-city TSP | `./build/mo_benchmark --dim 10 --epochs 250` |
| `tsp_benchmark` | Exact DP vs Greedy vs `SA` vs `ACO` vs `Perm-GA` vs `TraceGuidedHLNS` on Euclidean TSP | `./build/tsp_benchmark --min-n 5 --max-n 16 --csv tsp.csv` |
| `grid_routing_benchmark` | Exact `GridMOAStar` vs `Perm-GA` vs `TraceGuidedHLNS` on 1-obj waypoint routing, plus 3-obj Pareto front | `./build/grid_routing_benchmark` |
| `min_ball_benchmark` | `ContinuousPSO` vs `SimulatedAnnealing` (+ 3D ternary search baseline) on Minimum Enclosing Ball | `./build/min_ball_benchmark --min-dim 3 --max-dim 30 --csv min_ball.csv` |
| `max_cut_benchmark` | `BinaryMaxCutPSO` vs `HybridMaxCutPSO` (PSO+SA) vs `TabuSearch` on sparse graphs | `./build/max_cut_benchmark --min-n 5 --max-n 50 --csv max_cut.csv` |
| `knapsack_sa` | `SimulatedAnnealing` vs Exact DP on 0/1 Knapsack | `./build/knapsack_sa` |
| `scheduling_ga_woa` | `GeneticAlgorithm` vs `WhaleOptimization` vs `HybridGAWOA` vs `COEAS` on synthetic task scheduling | `./build/scheduling_ga_woa` |

## Plotting CSV Results

Requires Python 3 with `matplotlib`:

```bash
python scripts/plot_results.py convergence conv.csv --logy --out conv.png
python scripts/plot_results.py tsp tsp.csv --out tsp.png
python scripts/plot_results.py min_ball min_ball.csv --out min_ball.png
python scripts/plot_results.py max_cut max_cut.csv --out max_cut.png
```
