# Gacha

**Global, Adaptive & Combinatorial Heuristic Algorithms** — A zero-dependency, header-only C++23 library of classic metaheuristic, heuristic, and exact graph search algorithms.

## Highlights

- **Layered Modular Architecture**: Clean separation across `core/` (NFE stopping budgets, observers, Deb constraints, `ParallelBatchEvaluator`, heterogeneous bounds, concepts, Pareto, `std::expected`), `encoding/` (continuous/discrete/permutation/mixed-integer spaces & operators), `algorithms/` (`trajectory/`, `evolutionary/`, `swarm/`, `hybrids/`, `graph/`), `metrics/`, `benchmarks/` (functions, graphs & engineering constrained designs), and `utilities/`
- **Exact & Multi-Objective Search**: `GridMOAStar` (Tarjan dead-end trimming, corridor contraction, MST keypoint heuristic), `NSGA2` (fast non-dominated sorting, crowding distance), `NSGA3` (Das-Dennis reference-direction niching for many-objective fronts), and `MOEAD` (Tchebycheff / Weighted Sum / PBI decomposition) — all supporting `solve_mixed` and Deb's constrained dominance
- **Single-Objective Metaheuristics & Hybrids**: `SimulatedAnnealing`, `TabuSearch`, `LargeNeighborhoodSearch`, `ALNS` (adaptive multi-operator roulette + SA/RTR acceptance), `IteratedLocalSearch` (2-opt + Or-opt + Double-Bridge kick), `CMAES` (covariance matrix adaptation with built-in Jacobi eigendecomposition), `LSHADE` (success-history adaptive DE + linear population reduction), `GeneticAlgorithm`, `DifferentialEvolution`, `COEAS`, `ParticleSwarm`, `WhaleOptimization`, `AntColony`, `HybridPSOSA`, `HybridGAWOA`, and `TraceGuidedHLNS`
- **Industrial & Scientific Ergonomics**: Shared `RunOptions` (`max_epochs`, `max_evals` NFE budget, `patience`, `target_score`), zero-overhead `EpochObserver` callbacks, unified `BatchEvaluator` support (`GA`, `CMAES`, `LSHADE`, `DE`, `PSO`, `WOA`), `metrics/experiment.hpp` (NFE-aligned resampling, Mann-Whitney U significance tests, Markdown/CSV tables), multi-objective indicators (`hypervolume`, `igd_plus`, `gd`, `spacing`, `spread`), and zero-dependency `.svg` export (`render_convergence_bands`, `render_boxplot`, Pareto fronts, grids, TSP tours)

- **WebAssembly Interactive Playground**: Zero-dependency browser lab under `web/` (`GridMOAStar` editor, TSP arena with `ALNS`/`ILS`, 2D contour swarm replay with `CMA-ES`/`L-SHADE`/`Griewank`/`Schwefel`, multi-solver `NSGA-II / MOEA/D / NSGA-III` comparison on `ZDT1 / ZDT3 / DTLZ2` with `HV / IGD+ / Spacing`, Min-Ball, Web Worker progress, and direct `.svg` export) auto-deployed via GitHub Pages

See the interactive [WebAssembly Playground](https://klaviernox.github.io/gacha/), [docs/algorithms.md](docs/algorithms.md) for the full module reference, and [docs/benchmarks.md](docs/benchmarks.md) for benchmark binaries and SVG export.

## Visual Showcase

Generated directly by the C++ benchmark executables (`--svg`, zero Python/matplotlib dependencies):

| NFE Convergence Bands (10D Rastrigin, 5 Seeds) | Final Score Boxplot (10D Rastrigin) |
|---|---|
| ![10D Rastrigin NFE Convergence Bands](docs/images/rastrigin_convergence.svg) | ![10D Rastrigin Boxplot](docs/images/rastrigin_boxplot.svg) |

| Multi-Objective Front (10D ZDT3) | GridMOAStar Pareto Paths (11x11 Maze, 6 Keypoints) |
|---|---|
| ![10D ZDT3 Pareto Front](docs/images/zdt3_pareto.svg) | ![GridMOAStar Pareto Paths](docs/images/grid_moastar_pareto.svg) |

## Quick Start

Requires a C++23 compiler and CMake (>= 3.20):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Include everything with `<gacha/gacha.hpp>` or include headers individually from `core/`, `encoding/`, `algorithms/`, `metrics/`, `benchmarks/`, and `utilities/`.

### C++23 Quick Example

```cpp
#include <gacha/gacha.hpp>
#include <iostream>

int main() {
    // 1. NFE-budgeted black-box optimization via CMA-ES + parallel batch evaluation
    gacha::CMAESConfig cma_cfg;
    cma_cfg.max_epochs = 0;
    cma_cfg.max_evals = 10000;
    auto eval = gacha::make_parallel_evaluator(
        [](const std::vector<double> &x) { return gacha::benchmarks::rastrigin(x); });
    const auto r1 = gacha::CMAES::solve_continuous(
        10, gacha::ContinuousBounds::clamp(-5.12, 5.12), eval, cma_cfg);

    // 2. Mixed-integer constrained engineering design via Deb's feasibility rules
    namespace eng = gacha::benchmarks::engineering;
    const auto r2 = gacha::GeneticAlgorithm::solve_mixed(
        eng::pressure_vessel_space(), eng::pressure_vessel, gacha::FeasibilityComparator<>{});

    std::cout << "Rastrigin best = " << r1.best_score
              << " | Pressure Vessel cost = " << r2.best_score.objective
              << " (feasible=" << r2.best_score.is_feasible() << ")\n";
}
```

### Building the WASM Playground Locally (Optional)

Requires [Emscripten](https://emscripten.org/):

```bash
emcmake cmake -S web -B build-wasm -DCMAKE_BUILD_TYPE=Release
cmake --build build-wasm --parallel
python -m http.server 8080 --directory build-wasm/dist
```

## CMake Integration

Links cleanly via `gacha::gacha` (`FetchContent` automatically disables examples, tests, and install rules when used as a subproject):

```cmake
include(FetchContent)
FetchContent_Declare(
  gacha
  GIT_REPOSITORY https://github.com/klaviernox/gacha.git
  GIT_TAG master
)
FetchContent_MakeAvailable(gacha)
target_link_libraries(my_app PRIVATE gacha::gacha)
```

Or install locally for `find_package(gacha CONFIG REQUIRED)`:

```bash
cmake --install build --prefix /path/to/install
```

## Layout

```text
gacha/
├── include/gacha/
│   ├── core/           # RunOptions, StopTracker, Observer, Deb Constraints, ParallelBatchEvaluator, Bounds, Concepts, Pareto, Result
│   ├── encoding/       # Continuous, discrete, permutation, and mixed-integer spaces & operators
│   ├── algorithms/     # trajectory/, evolutionary/, swarm/, hybrids/, graph/
│   ├── metrics/        # single_objective, multi_objective (HV/IGD+/GD/Spacing/Spread), experiment (NFE bands, Mann-Whitney U, tables)
│   ├── benchmarks/     # functions (Sphere..DTLZ2 + PF*), engineering (Pressure Vessel, Welded Beam, Binh-Korn, SRN), graph generators
│   ├── utilities/      # DisjointSetUnion, standalone SVG renderer (convergence, bands, boxplot, pareto, grid, tsp, ball)
│   └── gacha.hpp       # Umbrella header
├── web/                # WebAssembly interactive playground (Embind C++ bindings + Web Worker UI)
├── examples/           # Benchmark & comparison demos
├── tests/              # Modular unit tests & header self-containment checks
├── docs/               # Algorithm reference, benchmark guide, and SVG showcase images
└── cmake/              # CMake package config template
```

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).
