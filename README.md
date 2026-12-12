# gene-gym

A zero-dependency, header-only C++17 library of classic heuristic, metaheuristic, and exact graph search optimization algorithms, refactored from computational intelligence coursework into a clean, modular codebase.

## Features

- **Exact Search (`include/gene_gym/search/moastar.hpp`)**
  - `GridMOAStar::solve` — NAMOA\*-style Multi-Objective A\* on 4-neighbor obstacle grids with optional mandatory keypoints, Tarjan dead-end trimming, corridor contraction, backward Dijkstra + Kruskal MST admissible heuristic, and Pareto dominance pruning
- **Metaheuristics (`include/gene_gym/metaheuristics/`)**
  - `GeneticAlgorithm` (`ga.hpp`) — Generic $(\mu + \lambda)$ elitist `solve`, discrete integer-vector `solve_discrete`, and permutation `solve_permutation` (Order Crossover + swap/2-opt mutation)
  - `LargeNeighborhoodSearch` & `TraceGuidedHLNS` (`hlns.hpp`) — Generic Destroy-and-Repair LNS and trace-guided permutation GA + roulette-wheel HLNS
  - `COEAS` (`coeas.hpp`) — Dual-population Cooperative Evolutionary Algorithm ($P_C + P_D + EA$) for constrained/hybrid search
  - `WhaleOptimization` & `HybridGAWOA` (`woa.hpp`) — Continuous `minimize`, discrete `solve_discrete`, and hybrid GA+WOA (`HGWA`)
  - `SimulatedAnnealing` (`sa.hpp`) — Generic `solve<State, Score>` with `exponential`, `linear`, `inverse`, `quick`, and `logarithmic` cooling schedules
  - `AntColonyTSP` (`aco.hpp`) — Ant System solver and `nearest_neighbor_tsp` baseline for TSP
  - `ContinuousPSO`, `BinaryMaxCutPSO`, `HybridMaxCutPSO` (`pso.hpp`) — Continuous PSO and binary/hybrid PSO+SA for Max-Cut
- **Utilities (`include/gene_gym/utilities/`)**
  - `DisjointSetUnion` (`dsu.hpp`) — Path compression + union by size
  - `graph::*` (`graph_generator.hpp`) — Random tree, connected graph, sparse graph, bipartite graph, complete graph, and weighted TSP graph generators
  - `pareto::*` (`pareto.hpp`) — Arbitrary-dimension dominance predicates, `ParetoMap`, and non-dominated filtering
- **Umbrella Header (`include/gene_gym/gene_gym.hpp`)**
  - Single-include entry point pulling in all utilities, metaheuristics, and search solvers

## Directory Structure

```text
gene-gym/
├── include/gene_gym/
│   ├── gene_gym.hpp                   # Umbrella header (includes all modules)
│   ├── utilities/
│   │   ├── dsu.hpp                    # Disjoint Set Union
│   │   ├── graph_generator.hpp        # Random graph & TSP matrix generators
│   │   └── pareto.hpp                 # Pareto dominance & ParetoMap front
│   ├── metaheuristics/
│   │   ├── aco.hpp                    # Ant Colony Optimization (TSP) & greedy NN
│   │   ├── coeas.hpp                  # Dual-population Cooperative EA (COEAS)
│   │   ├── ga.hpp                     # Elitist GA (generic, discrete, permutation)
│   │   ├── hlns.hpp                   # Large Neighborhood Search & Trace-Guided HLNS
│   │   ├── pso.hpp                    # Continuous PSO, Binary & Hybrid Max-Cut PSO
│   │   ├── sa.hpp                     # Generic Simulated Annealing & cooling schedules
│   │   └── woa.hpp                    # Whale Optimization & Hybrid GA+WOA (HGWA)
│   └── search/
│       └── moastar.hpp                # Multi-Objective A* (Grid + Mandatory Keypoints)
├── examples/
│   ├── tsp_benchmark.cpp              # Exact DP vs Greedy vs SA vs ACO vs Perm-GA vs HLNS on TSP
│   ├── grid_routing_benchmark.cpp     # Exact GridMOAStar vs Perm-GA vs HLNS + 3-obj Pareto front
│   ├── min_ball_benchmark.cpp         # PSO vs SA (+ 3D ternary search) on Minimum Enclosing Ball
│   ├── max_cut_benchmark.cpp          # Binary PSO vs Hybrid PSO+SA on Max-Cut
│   ├── knapsack_sa.cpp                # SA vs Exact DP on 0/1 Knapsack
│   └── scheduling_ga_woa.cpp          # GA vs WOA vs HGWA vs COEAS on synthetic task scheduling
├── tests/
│   └── test_all.cpp                   # Unit tests for all algorithms and utilities
├── scripts/
│   └── plot_results.py                # Plot CSV outputs produced by benchmarks
├── CMakeLists.txt
└── LICENSE
```

## Build & Run

Requires a C++17 compiler and CMake (>= 3.16).

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

### Running Benchmarks & Demos

Each benchmark prints a summary table to stdout (some optionally export CSV for plotting):

```bash
./build/tsp_benchmark --min-n 5 --max-n 16 --csv tsp.csv
./build/grid_routing_benchmark
./build/min_ball_benchmark --min-dim 3 --max-dim 30 --csv min_ball.csv
./build/max_cut_benchmark --min-n 5 --max-n 50 --csv max_cut.csv
./build/knapsack_sa
./build/scheduling_ga_woa
```

### Plotting Results (Optional)

Requires `matplotlib`:

```bash
python scripts/plot_results.py tsp tsp.csv --out tsp.png
python scripts/plot_results.py min_ball min_ball.csv --out min_ball.png
python scripts/plot_results.py max_cut max_cut.csv --out max_cut.png
```

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).
