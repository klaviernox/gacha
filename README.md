# gene-gym

A zero-dependency, header-only C++17 library of classic metaheuristic, heuristic, and exact graph search algorithms.

## Highlights

- **Exact Search**: Multi-Objective A\* (`GridMOAStar`) with Tarjan dead-end trimming, corridor contraction, and MST keypoint heuristics
- **Continuous & Discrete Metaheuristics**: `SimulatedAnnealing`, `GeneticAlgorithm`, `TraceGuidedHLNS`, `COEAS`, `DifferentialEvolution`, `WhaleOptimization` (`HybridGAWOA`), `PSO` (`BinaryMaxCutPSO` / `HybridMaxCutPSO`), `TabuSearch`, and `AntColonyTSP`
- **Shared Utilities**: Box bounds (`Clamp` / `Reflect`), benchmark suite (`Sphere`, `Rastrigin`, `Rosenbrock`, `Ackley`), `DisjointSetUnion`, graph/TSP generators, `ParetoMap`, and opt-in `record_history` convergence tracking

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
├── tests/              # CTest unit test suite
├── scripts/            # CSV visualization helpers (plot_results.py)
├── docs/               # Algorithm reference & benchmark guide
└── cmake/              # CMake package config template
```

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).
