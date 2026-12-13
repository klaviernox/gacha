# Gacha

**Global, Adaptive & Combinatorial Heuristic Algorithms** — A zero-dependency, header-only C++23 library of classic metaheuristic, heuristic, and exact graph search algorithms.

## Highlights

- **Layered Modular Architecture**: Clean separation across `core/` (stopping budgets, observers, Deb constraints, batch/parallel evaluation, bounds, concepts, Pareto, `std::expected`), `encoding/` (continuous/discrete/permutation/mixed-integer spaces & operators), `algorithms/` (`trajectory/`, `evolutionary/`, `swarm/`, `hybrids/`, `graph/`), `metrics/`, `benchmarks/` (including engineering constrained designs), and `utilities/`
- **Exact & Multi-Objective Search**: `GridMOAStar` (Tarjan dead-end trimming, corridor contraction, MST keypoint heuristic), `NSGA2` (fast non-dominated sorting, crowding distance), `NSGA3` (Das-Dennis reference-direction niching for many-objective fronts), and `MOEAD` (Tchebycheff / Weighted Sum / PBI decomposition) — all supporting Deb's constrained dominance
- **Single-Objective Metaheuristics & Hybrids**: `SimulatedAnnealing`, `TabuSearch`, `LargeNeighborhoodSearch`, `ALNS` (adaptive multi-operator roulette + SA/RTR acceptance), `IteratedLocalSearch` (2-opt + Or-opt + Double-Bridge kick), `CMAES` (covariance matrix adaptation with built-in Jacobi eigendecomposition), `LSHADE` (success-history adaptive DE + linear population reduction), `GeneticAlgorithm`, `DifferentialEvolution`, `COEAS`, `ParticleSwarm`, `WhaleOptimization`, `AntColony`, `HybridPSOSA`, `HybridGAWOA`, and `TraceGuidedHLNS`
- **Industrial & Scientific Ergonomics**: Shared `RunOptions` (`max_epochs`, `max_evals` NFE budget, `patience`, `target_score`), zero-overhead `EpochObserver` callbacks, heterogeneous per-dimension `ContinuousBounds`, multi-seed statistical summaries (`SummaryStats`, ERT, AOC) and multi-objective indicators (`hypervolume_2d`, `hypervolume`, `gd`, `igd`, `igd_plus`, `spacing`, `spread`), benchmark reference fronts, and zero-dependency `.svg` export (`utilities/svg.hpp`)

- **WebAssembly Interactive Playground**: Zero-dependency browser lab under `web/` (`GridMOAStar` editor, TSP arena, 2D continuous contour swarm replay, `NSGA2` front animation, Min-Ball, Web Worker progress, and direct `.svg` export) auto-deployed via GitHub Pages

See the interactive [WebAssembly Playground](https://klaviernox.github.io/gacha/), [docs/algorithms.md](docs/algorithms.md) for the full module reference, and [docs/benchmarks.md](docs/benchmarks.md) for benchmark binaries and SVG export.

## Visual Showcase

Generated directly by the C++ benchmark executables (`--svg`, zero Python/matplotlib dependencies):

| Continuous Convergence (10D Rastrigin) | Multi-Objective Front (10D ZDT3) |
|---|---|
| ![10D Rastrigin Convergence](docs/images/rastrigin_convergence.svg) | ![10D ZDT3 Pareto Front](docs/images/zdt3_pareto.svg) |

<p align="center">
  <img src="docs/images/grid_moastar_pareto.svg" alt="GridMOAStar Pareto Paths (11x11 Maze, 6 Keypoints)" width="680"/>
</p>

## Quick Start

Requires a C++23 compiler and CMake (>= 3.20):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Include everything with `<gacha/gacha.hpp>` or include headers individually from `core/`, `encoding/`, `algorithms/`, `metrics/`, `benchmarks/`, and `utilities/`.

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
│   ├── core/           # RunOptions, StopTracker, Observer, ContinuousBounds, concepts, Pareto, Result
│   ├── encoding/       # Continuous, discrete, and permutation spaces & operators
│   ├── algorithms/     # trajectory/, evolutionary/, swarm/, hybrids/, graph/
│   ├── metrics/        # Single-objective (SummaryStats, ERT, AOC) & multi-objective (HV, GD, IGD, IGD+, Spacing, Spread)
│   ├── benchmarks/     # Continuous & multi-objective benchmarks (+ reference fronts), graph generators
│   ├── utilities/      # DisjointSetUnion, standalone SVG renderer
│   └── gacha.hpp       # Umbrella header
├── web/                # WebAssembly interactive playground (Embind C++ bindings + Web Worker UI)
├── examples/           # Benchmark & comparison demos
├── tests/              # Modular unit tests & header self-containment checks
├── docs/               # Algorithm reference, benchmark guide, and SVG showcase images
└── cmake/              # CMake package config template
```

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).
