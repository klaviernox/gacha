# gene-gym

A zero-dependency, header-only C++17 library of classic metaheuristic, heuristic, and exact graph search algorithms.

## Highlights

- **Two-Layer Unified API**: Every solver in `metaheuristics/` is domain-agnostic, pairing generic `solve` kernels with zero-boilerplate `solve_continuous`, `solve_discrete`, and `solve_permutation` entry points returning `OptimizationResult<Solution, Score>`
- **Exact & Multi-Objective Search**: `GridMOAStar` (Tarjan dead-end trimming, corridor contraction, MST keypoint heuristic) and `NSGA2` (fast non-dominated sorting, crowding distance, SBX)
- **Single-Objective Metaheuristics**: `SimulatedAnnealing`, `GeneticAlgorithm`, `TraceGuidedHLNS`, `COEAS`, `DifferentialEvolution`, `WhaleOptimization` (`HybridGAWOA`), `ParticleSwarm` (`HybridPSOSA`), `TabuSearch`, and `AntColony`
- **Shared Utilities & Release Validation**: Box bounds (`Clamp` / `Reflect`), benchmark suite (`Sphere`, `Rastrigin`, `Rosenbrock`, `Ackley`, `ZDT1`, `ZDT3`), `DisjointSetUnion`, graph generators, `ParetoMap`, opt-in `record_history`, and Release-safe `std::invalid_argument` input guards

See [docs/algorithms.md](docs/algorithms.md) for the full module reference and [docs/benchmarks.md](docs/benchmarks.md) for benchmark binaries and plotting.

## Quick Start

Requires a C++17 compiler and CMake (>= 3.16):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Include everything with `<gene_gym/gene_gym.hpp>` or include headers individually from `utilities/`, `metaheuristics/`, and `search/`.

## CMake Integration

Links cleanly via `gene_gym::gene_gym` (`FetchContent` automatically disables examples, tests, and install rules when used as a subproject):

```cmake
include(FetchContent)
FetchContent_Declare(
  gene_gym
  GIT_REPOSITORY https://github.com/phlzy/gene-gym.git
  GIT_TAG master
)
FetchContent_MakeAvailable(gene_gym)
target_link_libraries(my_app PRIVATE gene_gym::gene_gym)
```

Or install locally for `find_package(gene_gym CONFIG REQUIRED)`:

```bash
cmake --install build --prefix /path/to/install
```

## Layout

```text
gene-gym/
├── include/gene_gym/   # Header-only library (utilities/, metaheuristics/, search/, gene_gym.hpp)
├── examples/           # Benchmark & comparison demos
├── tests/              # Modular unit tests & header self-containment checks
├── scripts/            # CSV visualization helpers (plot_results.py)
├── docs/               # Algorithm reference & benchmark guide
└── cmake/              # CMake package config template
```

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).
