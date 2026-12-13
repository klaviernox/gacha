# Benchmarks & SVG Export

All example executables are built automatically when `GACHA_BUILD_EXAMPLES=ON` (default when `gacha` is the top-level CMake project).

## Executables

| Binary | Algorithms Compared | Typical Command |
|---|---|---|
| `continuous_benchmark` | Multi-seed NFE-aligned `CMA-ES`, `L-SHADE`, `DE/rand/1`, `PSO`, `WOA`, `GA` (+ Mann-Whitney U) | `./build/continuous_benchmark --dim 10 --evals 15000 --runs 5 --func rastrigin --svg docs/images/rastrigin_convergence.svg --boxplot rastrigin_box.svg` |
| `mo_benchmark` | `NSGA-II`, `MOEA/D`, `NSGA-III` on `ZDT1`, `ZDT3`, `DTLZ2(3D)` (`HV`, `IGD+`, `GD`, `Spacing`) + bi-obj TSP | `./build/mo_benchmark --dim 10 --epochs 220 --svg-problem zdt3 --svg docs/images/zdt3_pareto.svg` |
| `engineering_benchmark` | Mixed-integer `GA` vs `SA` (`pressure_vessel`), `welded_beam`, constrained `binh_korn` & `srn` | `./build/engineering_benchmark` |
| `tsp_benchmark` | Exact DP vs Greedy vs `SA` vs `ACO` vs `Perm-GA` vs `TraceGuidedHLNS` vs `ALNS` vs `ILS` | `./build/tsp_benchmark --min-n 5 --max-n 16 --svg tsp_scaling.svg` |
| `grid_routing_benchmark` | Exact `GridMOAStar` vs `Perm-GA` vs `TraceGuidedHLNS` on 1-obj waypoint routing, plus 3-obj Pareto front | `./build/grid_routing_benchmark --svg docs/images/grid_moastar_pareto.svg` |
| `min_ball_benchmark` | `ContinuousPSO` vs `SimulatedAnnealing` (+ 3D ternary search baseline) on Minimum Enclosing Ball | `./build/min_ball_benchmark --min-dim 3 --max-dim 30 --svg min_ball_scaling.svg` |
| `max_cut_benchmark` | `BinaryMaxCutPSO` vs `HybridMaxCutPSO` (PSO+SA) vs `TabuSearch` on sparse graphs | `./build/max_cut_benchmark --min-n 5 --max-n 50 --svg max_cut_scaling.svg` |
| `knapsack_sa` | `SimulatedAnnealing` vs Exact DP on 0/1 Knapsack | `./build/knapsack_sa` |
| `scheduling_ga_woa` | `GeneticAlgorithm` vs `WhaleOptimization` vs `HybridGAWOA` vs `COEAS` on synthetic task scheduling | `./build/scheduling_ga_woa` |

## Zero-Dependency SVG Export (`utilities/svg.hpp`)

Benchmarks accept `--svg <path>` (and `--csv <path>`) to export publication-ready SVG vector plots and CSV/Markdown tables directly from C++:

```bash
./build/continuous_benchmark --dim 10 --evals 15000 --runs 5 --func rastrigin --svg docs/images/rastrigin_convergence.svg --boxplot rastrigin_box.svg
./build/mo_benchmark --dim 10 --epochs 220 --svg-problem zdt3 --svg docs/images/zdt3_pareto.svg
./build/grid_routing_benchmark --svg docs/images/grid_moastar_pareto.svg
./build/tsp_benchmark --min-n 5 --max-n 16 --svg tsp_scaling.svg
./build/min_ball_benchmark --min-dim 3 --max-dim 20 --svg min_ball_scaling.svg
./build/max_cut_benchmark --min-n 10 --max-n 40 --svg max_cut_scaling.svg
```

- `continuous_benchmark --func <sphere|rastrigin|rosenbrock|ackley|griewank|schwefel>` evaluates multi-seed statistics (`metrics/experiment.hpp`), prints Markdown/CSV summary tables, plots NFE-aligned Median + Q25–Q75 convergence bands (`render_convergence_bands`), and exports final score distribution boxplots (`--boxplot`, `render_boxplot`).
- `mo_benchmark --svg-problem <zdt1|zdt3>` plots evolved Pareto fronts (`NSGA-II`, `MOEA/D`, `NSGA-III`) alongside analytical `PF*` and reports `HV`, `IGD+`, `GD`, and `Spacing`.
- `engineering_benchmark` benchmarks Deb-constrained single-objective (`welded_beam`), mixed-integer (`pressure_vessel`), and constrained multi-objective (`binh_korn`, `srn`) engineering problems.
- `grid_routing_benchmark --svg <path>` draws the 11x11 maze, hazard cells, mandatory keypoints, and representative 3-objective Pareto paths.
- `tsp_benchmark`, `min_ball_benchmark`, and `max_cut_benchmark` render dual-panel SVG charts comparing solution quality and runtime scaling across problem sizes/dimensions.
