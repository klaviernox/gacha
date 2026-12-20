# Algorithms, Metrics & Utilities

All headers live under `include/gacha/` and require only the C++23 standard library (`cxx_std_23`). Include `<gacha/gacha.hpp>` for everything, or include individual headers below.

## Unified API Contract

- **Entry naming by problem encoding**:
  - Generic kernel: `Solver::solve(...)` for custom state/genome representations (auto-deduces `Score`)
  - Continuous optimization: `solve_continuous(dimension, low, high, fitness, config, observer)` and `solve_continuous(dimension, bounds, fitness, config, observer)`
  - Integer vectors: `solve_discrete(dimension, min_val, max_val, eval, [is_better,] config, observer)`
  - Permutations: `solve_permutation(n, eval, [is_better,] config, observer)`
- **Default minimization**: `is_better` is optional on generic, discrete, and permutation wrappers (`concepts::LessComparator` by default; pass `std::greater<>{}` or `concepts::GreaterComparator{}` to maximize).
- **Shared `RunOptions` & Stopping Criteria** ([core/stop.hpp](../include/gacha/core/stop.hpp)): every iterative solver config inherits `RunOptions` (`max_epochs`, `max_evals` NFE budget, `patience`, `improve_eps`, `target_score`, `record_history`, `seed`).
- **Unified Result Types** ([core/result.hpp](../include/gacha/core/result.hpp)):
  - Single-objective: `OptimizationResult<Solution, Score>` (`best_score`, `best_solution`, `converged_step`, `total_steps`, `eval_count`, `elapsed_ms`, `stop_reason`, `history`, `history_evals`).
  - Multi-objective: `MultiObjectiveResult<Genome>` (`pareto_front`, `total_steps`, `eval_count`, `elapsed_ms`, `stop_reason`, `history`, `history_evals`).
- **Zero-Overhead Observability** ([core/observer.hpp](../include/gacha/core/observer.hpp)): all iterative solvers accept an optional `Observer` callable receiving `EpochSnapshot` / `MOEpochSnapshot` per epoch (defaults to `NoopObserver`).

## Core & Encodings (`include/gacha/core/`, `include/gacha/encoding/`)

| Header | Main API | Notes |
|---|---|---|
| `core/stop.hpp` | `RunOptions`, `StopReason`, `detail::StopTracker` | Shared NFE budget (`max_evals`), stagnation patience, target score, timing |
| `core/constraints.hpp` | `ConstrainedScore`, `FeasibilityComparator`, `total_violation`, `make_constrained_evaluator`, `constrained_strictly_dominates` | Deb's feasibility rules for single- and multi-objective constrained optimization |
| `core/batch_eval.hpp` | `concepts::BatchEvaluator`, `evaluate_batch`, `ParallelBatchEvaluator`, `make_parallel_evaluator` | Vectorized batch & multi-threaded population evaluation |
| `core/observer.hpp` | `NoopObserver`, `EpochSnapshot`, `MOEpochSnapshot` | Zero-cost when omitted; streams per-epoch population and front snapshots |
| `core/bounds.hpp` | `ContinuousBounds`, `apply_bounds` | `Unconstrained`, `Clamp`, and `Reflect` supporting uniform and per-dimension `[low_vec, high_vec]` |
| `core/concepts.hpp` | `concepts::{Evaluator, ScoreComparator, CoolingSchedule, EpochObserver, ...}` | C++20/23 concept constraints |
| `core/pareto.hpp` | `pareto::ParetoMap`, `strictly_dominates`, `weakly_dominates`, `filter_nondominated` | Arbitrary-dimension minimization Pareto container and dominance helpers |
| `core/result.hpp` | `OptimizationResult`, `MultiObjectiveResult`, `ExpectedResult`, `try_solve` | Unified results and `std::expected` non-throwing wrapper |
| `encoding/continuous.hpp` | `ContinuousSpace`, `sample_continuous`, `sbx_crossover`, `polynomial_mutation` | Continuous space + heterogeneous-bound SBX and polynomial mutation |
| `encoding/discrete.hpp` | `DiscreteSpace`, `random_discrete`, `discrete_single_point_crossover`, `discrete_uniform_crossover`, `mutate_discrete` | Integer vector space and operators |
| `encoding/permutation.hpp` | `PermutationSpace`, `random_permutation`, `order_crossover`, `mutate_permutation`, `apply_2opt` | Permutation space, OX1, swap/2-opt operators |
| `encoding/mixed.hpp` | `MixedSpace`, `MixedGenome`, `random_mixed`, `mixed_crossover`, `mixed_mutate`, `mixed_perturb` | Mixed-integer continuous + heterogeneous discrete spaces & operators |

## Optimization Algorithms (`include/gacha/algorithms/`)

### Trajectory Search (`algorithms/trajectory/`)

| Header | Main API | Notes |
|---|---|---|
| `algorithms/trajectory/sa.hpp` | `SimulatedAnnealing::{solve, refine, solve_continuous, solve_discrete, solve_permutation, solve_mixed}` | Zero-overhead templated cooling schedules (`cooling::exponential`, `linear`, `inverse`, `quick`, `logarithmic`) |
| `algorithms/trajectory/tabu.hpp` | `TabuSearch::{solve, solve_discrete, solve_permutation}` | Adaptive full/sampled neighborhood exploration with aspiration criterion |
| `algorithms/trajectory/lns.hpp` | `LargeNeighborhoodSearch::{solve, solve_discrete, solve_permutation}` | Destroy-and-Repair local search with ruin-and-reinsert + 2-opt |
| `algorithms/trajectory/alns.hpp` | `ALNS::{solve, solve_discrete, solve_permutation}` | Adaptive LNS with roulette-wheel operator weights & HillClimbing/SA/RTR acceptance |
| `algorithms/trajectory/ils.hpp` | `IteratedLocalSearch::{solve, solve_discrete, solve_permutation}` | Iterated Local Search with 2-opt + Or-opt local search & Double-Bridge kick |

### Evolutionary Algorithms (`algorithms/evolutionary/`)

| Header | Main API | Notes |
|---|---|---|
| `algorithms/evolutionary/ga.hpp` | `GeneticAlgorithm::{solve, solve_continuous, solve_discrete, solve_permutation, solve_mixed}` | $(\mu + \lambda)$ elitist GA (supports `BatchEvaluator`) |
| `algorithms/evolutionary/cmaes.hpp` | `CMAES::solve_continuous` | Zero-dependency $(\mu/\mu_W, \lambda)$-CMA-ES with Jacobi eigendecomposition & `BatchEvaluator` |
| `algorithms/evolutionary/de.hpp` | `DifferentialEvolution::solve_continuous` | `DEStrategy::{Rand1Bin, Best1Bin, CurrentToBest1Bin}` (supports `BatchEvaluator`) |
| `algorithms/evolutionary/lshade.hpp` | `LSHADE::solve_continuous` | Success-History Adaptive DE with external archive & linear population size reduction (`BatchEvaluator`) |
| `algorithms/evolutionary/nsga2.hpp` | `NSGA2::{solve, solve_continuous, solve_discrete, solve_permutation, solve_mixed}` | Fast non-dominated sorting, crowding distance, Deb constrained dominance |
| `algorithms/evolutionary/nsga3.hpp` | `NSGA3::{solve, solve_continuous, solve_discrete, solve_permutation, solve_mixed}` | Reference-direction niching many-objective EA, Deb constrained dominance |
| `algorithms/evolutionary/moead.hpp` | `MOEAD::{solve, solve_continuous, solve_discrete, solve_permutation, solve_mixed}` | Decomposition-based MOEA (`Tchebycheff`, `WeightedSum`, `PBI`) + constrained replacement |
| `algorithms/evolutionary/coeas.hpp` | `COEAS::{solve, solve_discrete, solve_permutation}` | Dual-population cooperative EA ($P_C$ strict + $P_D$ relaxed helper + archive) |

### Swarm Intelligence (`algorithms/swarm/`)

| Header | Main API | Notes |
|---|---|---|
| `algorithms/swarm/pso.hpp` | `ParticleSwarm::{solve_continuous, solve_discrete}` | Unified continuous & discrete PSO kernel (supports `BatchEvaluator`) |
| `algorithms/swarm/woa.hpp` | `WhaleOptimization::{solve_continuous, solve_discrete}` | Unified continuous & discrete Whale Optimization kernel (supports `BatchEvaluator`) |
| `algorithms/swarm/aco.hpp` | `AntColony::{solve_permutation, heuristic_from_costs}` | Rank-Based Ant System for permutation optimization |

### Hybrids (`algorithms/hybrids/`)

| Header | Main API | Notes |
|---|---|---|
| `algorithms/hybrids/pso_sa.hpp` | `HybridPSOSA::solve_discrete` | Discrete PSO + `SimulatedAnnealing::refine` sharing one NFE budget |
| `algorithms/hybrids/ga_woa.hpp` | `HybridGAWOA::solve_discrete` | Stagnation-driven switching between discrete GA and discrete WOA |
| `algorithms/hybrids/trace_hlns.hpp` | `TraceGuidedHLNS::solve_permutation` | Permutation GA + elite edge-transition trace matrix + Destroy-and-Repair |

### Exact Graph Search (`algorithms/graph/`)

| Header | Main API | Notes |
|---|---|---|
| `algorithms/graph/grid_moastar.hpp` | `GridMOAStar::solve` | NAMOA\* with Tarjan dead-end trimming, corridor contraction, backward Dijkstra + Kruskal MST heuristic |

### Surrogate & Bayesian Optimization (`algorithms/surrogate/`)

| Header | Main API | Notes |
|---|---|---|
| `algorithms/surrogate/gp.hpp` | `GaussianProcess::{fit, optimize_hyperparameters, predict, predict_with_scratch}`, `kernel::{rbf, matern32, matern52}` | Zero-dependency exact GP with branch-free dispatched stationary kernels (`RBF` / `Matern32` / `Matern52`), ARD, Cholesky + jitter fallback, and LML tuning |
| `algorithms/surrogate/bo.hpp` | `BayesianOptimization::solve_continuous`, `acquisition::{ei, ucb, pi}` | Continuous GP-BO with zero-overhead policy functors (`concepts::AcquisitionFunction`) + runtime `BOConfig::acquisition` dispatch, LHS / Halton initial designs, and pattern-search acquisition optimization |

### Tree & Sequential Search (`algorithms/search/`)

| Header | Main API | Notes |
|---|---|---|
| `algorithms/search/mcts.hpp` | `MCTS::search`, `mcts_policy::{uct, puct}`, `concepts::{MCTSModel, MCTSChildScorer}`, `make_mcts_model` | General-purpose MCTS with arena storage, zero-overhead child-scoring policy functors (`UCT` / `PUCT` / custom lambdas), `SinglePlayer` optimization & `TwoPlayerZeroSum` modes, custom prior/rollout hooks |

## Evaluation Metrics & Benchmarks (`include/gacha/metrics/`, `include/gacha/benchmarks/`)

| Header | Main API | Notes |
|---|---|---|
| `metrics/single_objective.hpp` | `metrics::summarize_runs`, `area_over_convergence`, `area_over_convergence_nfe`, `run_multi_seed` | Multi-seed statistics (`mean`, `std_dev`, `median`, `q25`, `q75`, `success_rate`, `ert`, `mean_evals`, `mean_ms`) and AOC |
| `metrics/experiment.hpp` | `metrics::run_solver_benchmark`, `resample_history_nfe`, `aggregate_nfe_curves`, `mann_whitney_u`, `compare_against_baseline`, `format_markdown_table`, `format_csv_table` | NFE-aligned multi-seed curves, Wilcoxon/Mann-Whitney U statistical tests, Markdown/CSV experiment reports |
| `metrics/multi_objective.hpp` | `metrics::hypervolume_2d`, `hypervolume`, `gd`, `igd`, `igd_plus`, `spacing`, `spread`, `extract_objectives` | Exact $O(N \log N)$ 2D HV, Monte Carlo $M \ge 3$ HV, GD, IGD, IGD+, Spacing, and Spread |
| `benchmarks/functions.hpp` | `benchmarks::{sphere, rastrigin, rosenbrock, ackley, griewank, schwefel, zdt1, zdt3, dtlz1, dtlz2, ...}` | Continuous & scalable multi-objective benchmarks with analytical reference fronts |
| `benchmarks/engineering.hpp` | `benchmarks::engineering::{three_bar_truss, welded_beam, pressure_vessel, binh_korn, srn}` | Industrial constrained single-objective, mixed-integer, and bi-objective benchmarks |
| `benchmarks/graph_generator.hpp` | `graph::{random_tree, random_graph, complete_graph, sparse_graph, bipartite_graph, weighted_complete_graph}` | Deterministic seeded graph and TSP distance matrix generators |

## Utilities & Visualization (`include/gacha/utilities/`)

| Header | Main API | Notes |
|---|---|---|
| `utilities/dsu.hpp` | `DisjointSetUnion` | Path compression + union by size |
| `utilities/linalg/cholesky.hpp` | `linalg::{cholesky_decompose, cholesky_decompose_with_jitter, cholesky_solve, cholesky_log_determinant, cholesky_quadratic_form}` | Row-major LLT decomposition, triangular solves, log-determinant, adaptive diagonal jitter |
| `utilities/linalg/eigen.hpp` | `linalg::symmetric_eigen_jacobi` | Cyclic Jacobi eigendecomposition for real symmetric matrices |
| `utilities/sampling/normal.hpp` | `sampling::{normal_pdf, normal_log_pdf, normal_cdf, standard_ei_factor}` | Standard normal density, CDF, and numerically stable standardized EI helper |
| `utilities/sampling/quasi_random.hpp` | `sampling::{latin_hypercube, halton_sequence, randomized_halton_sequence, radical_inverse}` | Stratified LHS and deterministic / Cranley-Patterson shifted Halton low-discrepancy designs |
| `utilities/svg.hpp` | `svg::{render_convergence, render_convergence_bands, render_boxplot, render_pareto_front, render_xy_chart, render_dual_xy_chart, render_grid_paths, render_tsp_tour, render_enclosing_ball, save_svg}` | Zero-dependency standalone `.svg` vector export (including Q25–Q75 band curves & boxplots) |
