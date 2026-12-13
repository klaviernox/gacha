# Gacha

**Global, Adaptive & Combinatorial Heuristic Algorithms** — A zero-dependency, header-only C++23 library of classic metaheuristic, heuristic, and exact graph search algorithms.

## Highlights

- **Two-Layer Unified API**: Every solver in `metaheuristics/` is domain-agnostic, pairing generic `solve` kernels with zero-boilerplate `solve_continuous`, `solve_discrete`, and `solve_permutation` entry points returning `OptimizationResult<Solution, Score>`
- **Exact & Multi-Objective Search**: `GridMOAStar` (Tarjan dead-end trimming, corridor contraction, MST keypoint heuristic) and `NSGA2` (fast non-dominated sorting, crowding distance, SBX)
- **Single-Objective Metaheuristics**: `SimulatedAnnealing`, `GeneticAlgorithm`, `TraceGuidedHLNS`, `COEAS`, `DifferentialEvolution`, `WhaleOptimization` (`HybridGAWOA`), `ParticleSwarm` (`HybridPSOSA`), `TabuSearch`, and `AntColony`
- **Shared Utilities & Visualization**: C++20/23 `concepts` solver constraints, `std::span` benchmark/bounds APIs, `std::expected` non-throwing `try_solve`, box bounds (`Clamp` / `Reflect`), benchmark suite (`Sphere`, `Rastrigin`, `Rosenbrock`, `Ackley`, `ZDT1`, `ZDT3`), `DisjointSetUnion`, graph generators, `ParetoMap`, zero-dependency C++ `.svg` export (`utilities/svg.hpp`), opt-in `record_history`, and Release-safe `std::invalid_argument` guards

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

Include everything with `<gacha/gacha.hpp>` or include headers individually from `utilities/`, `metaheuristics/`, and `search/`.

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
├── include/gacha/      # Header-only library (utilities/, metaheuristics/, search/, gacha.hpp)
├── web/                # WebAssembly interactive playground (Embind C++ bindings + Web Worker UI)
├── examples/           # Benchmark & comparison demos
├── tests/              # Modular unit tests & header self-containment checks
├── docs/               # Algorithm reference, benchmark guide, and SVG showcase images
└── cmake/              # CMake package config template
```

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).
