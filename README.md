# gene-gym

A header-only C++17 library of classic heuristic and metaheuristic optimization algorithms, refactored from computational intelligence coursework into a clean, modular codebase.

## Features

- **Genetic Algorithm (`include/gene_gym/ga.hpp`)**
  - Generic $(\mu + \lambda)$ elitist `GeneticAlgorithm::solve`, discrete integer-vector wrapper `solve_discrete`, and permutation wrapper `solve_permutation` (Order Crossover + swap/2-opt mutation)
- **Large Neighborhood Search & Trace-Guided HLNS (`include/gene_gym/hlns.hpp`)**
  - Generic `LargeNeighborhoodSearch::solve` (Destroy-and-Repair)
  - `TraceGuidedHLNS::solve_permutation` combining permutation GA with an elite edge-transition trace matrix and roulette-wheel Destroy-and-Repair local search
- **Dual-Population Cooperative Evolutionary Algorithm (`include/gene_gym/coeas.hpp`)**
  - `COEAS::solve` and `COEAS::solve_discrete` co-evolving a strict main population, a relaxed helper population, and an elite archive with cross-population knowledge transfer
- **Whale Optimization & Hybrid GA+WOA (`include/gene_gym/woa.hpp`)**
  - `WhaleOptimization::minimize` (continuous) and `WhaleOptimization::solve_discrete` (discrete integer-vector)
  - `HybridGAWOA::solve_discrete` (HGWA) combining GA evolution with WOA exploration/spiral updates on stagnation
- **Simulated Annealing (`include/gene_gym/sa.hpp`)**
  - Generic `SimulatedAnnealing::solve<State, Score>` supporting arbitrary state and objective types
  - Built-in cooling schedules: `exponential`, `linear`, `inverse`, `quick`, and `logarithmic`
- **Ant Colony Optimization (`include/gene_gym/aco.hpp`)**
  - `AntColonyTSP::solve` (Ant System) and `nearest_neighbor_tsp` baseline for Traveling Salesperson instances
- **Particle Swarm Optimization (`include/gene_gym/pso.hpp`)**
  - `ContinuousPSO::minimize` for continuous multidimensional optimization
  - `BinaryMaxCutPSO::solve` for discrete Max-Cut optimization
  - `HybridMaxCutPSO::solve` combining binary PSO with Simulated Annealing local refinement
- **Graph & Data Structure Utilities (`include/gene_gym/dsu.hpp`, `include/gene_gym/graph_generator.hpp`)**
  - `DisjointSetUnion` with path compression and union by size
  - Random tree, random connected graph, sparse graph, bipartite graph, complete graph, and weighted TSP graph generators

## Directory Structure

```text
gene-gym/
├── include/gene_gym/
│   ├── aco.hpp               # Ant Colony Optimization (TSP) & nearest-neighbor greedy
│   ├── coeas.hpp             # Dual-population Cooperative Evolutionary Algorithm (COEAS)
│   ├── dsu.hpp               # Disjoint Set Union
│   ├── ga.hpp                # Elitist Genetic Algorithm (discrete & permutation)
│   ├── graph_generator.hpp   # Random graph & TSP matrix generators
│   ├── hlns.hpp              # Large Neighborhood Search & Trace-Guided HLNS
│   ├── pso.hpp               # Continuous PSO, Binary Max-Cut PSO, Hybrid PSO+SA
│   ├── sa.hpp                # Generic Simulated Annealing & cooling schedules
│   └── woa.hpp               # Whale Optimization Algorithm & Hybrid GA+WOA (HGWA)
├── examples/
│   ├── tsp_benchmark.cpp     # Exact DP vs Greedy vs SA vs ACO vs PermGA vs HLNS on TSP
│   ├── min_ball_benchmark.cpp# PSO vs SA (+ 3D ternary search) on Minimum Enclosing Ball
│   ├── max_cut_benchmark.cpp # Binary PSO vs Hybrid PSO+SA on Max-Cut
│   ├── knapsack_sa.cpp       # SA vs Exact DP on 0/1 Knapsack
│   └── scheduling_ga_woa.cpp # GA vs WOA vs HGWA vs COEAS on synthetic task scheduling
├── tests/
│   └── test_all.cpp          # Unit tests for all algorithms and utilities
├── scripts/
│   └── plot_results.py       # Plot CSV outputs produced by benchmarks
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
