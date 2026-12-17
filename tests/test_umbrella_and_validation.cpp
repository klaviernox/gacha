#include "gacha/gacha.hpp"
#include "test_common.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <version>

#if defined(_MSC_VER)
static_assert(_MSVC_LANG > 202002L, "gacha requires C++23 mode");
#else
static_assert(__cplusplus >= 202302L, "gacha requires C++23 mode");
#endif
static_assert(__cpp_lib_expected >= 202202L, "gacha requires std::expected");
static_assert(__cpp_lib_ranges_zip >= 202110L, "gacha requires std::views::zip");

// Concept checks for generic and convenience solver contracts
static_assert(gacha::concepts::ContinuousObjective<decltype(gacha::benchmarks::sphere)>);
static_assert(gacha::concepts::MultiObjectiveObjective<decltype(gacha::benchmarks::zdt1)>);
static_assert(!gacha::concepts::ScoreComparator<gacha::GAConfig, decltype([](const std::vector<int> &) { return 0.0; }), std::vector<int>>);
static_assert(gacha::concepts::ScoreComparator<gacha::concepts::LessComparator,
                                                   decltype([](const std::vector<int> &) { return 0; }),
                                                   std::vector<int>>);

int main() {
    // Verify umbrella header exposes all utilities, metaheuristics, search, and Release validation.
    GACHA_EXPECT_INVALID(gacha::DisjointSetUnion dsu(0));
    GACHA_EXPECT_INVALID([&]() {
        std::vector<double> x{0.0};
        gacha::apply_bounds(x, gacha::ContinuousBounds::clamp(5.0, -5.0));
    }());
    GACHA_EXPECT_INVALID((void)gacha::benchmarks::rosenbrock(std::array<double, 1>{1.0}));
    GACHA_EXPECT_INVALID((void)gacha::benchmarks::ackley(std::span<const double>{}));

    // C++20/23 std::span support for benchmarks and apply_bounds with fixed std::array
    std::array<double, 3> pt{1.0, 1.0, 1.0};
    GACHA_CHECK(std::abs(gacha::benchmarks::sphere(pt) - 3.0) < 1e-12);
    GACHA_CHECK(std::abs(gacha::benchmarks::rosenbrock(pt)) < 1e-12);
    std::array<double, 2> clamped{10.0, -10.0};
    gacha::apply_bounds(clamped, gacha::ContinuousBounds::clamp(-2.0, 3.0));
    GACHA_CHECK(std::abs(clamped[0] - 3.0) < 1e-12);
    GACHA_CHECK(std::abs(clamped[1] - (-2.0)) < 1e-12);

    // Stateless concept-constrained comparators (LessComparator / GreaterComparator / LexCostLess)
    GACHA_CHECK(gacha::concepts::LessComparator{}(1, 2));
    GACHA_CHECK(gacha::concepts::GreaterComparator{}(5, 2));
    GACHA_CHECK(gacha::pareto::LexCostLess{}(
        std::array<double, 2>{1.0, 2.0}, std::array<double, 2>{1.0, 3.0}));

    // C++20/23 defaulted <=> on GridCoord
    GACHA_CHECK((gacha::GridCoord{1, 2} < gacha::GridCoord{1, 3}));
    GACHA_CHECK((gacha::GridCoord{2, 0} > gacha::GridCoord{1, 9}));

    // C++23 std::expected non-throwing solver wrapper
    const auto bad_run = gacha::try_solve([&]() {
        return gacha::DifferentialEvolution::solve_continuous(
            0, gacha::ContinuousBounds::clamp(-5.0, 5.0), gacha::benchmarks::sphere);
    });
    GACHA_CHECK(!bad_run.has_value());
    GACHA_CHECK(!bad_run.error().empty());

    const auto ok_run = gacha::try_solve([&]() {
        return gacha::DifferentialEvolution::solve_continuous(
            3, gacha::ContinuousBounds::clamp(-5.0, 5.0), gacha::benchmarks::sphere);
    });
    GACHA_CHECK(ok_run.has_value());
    GACHA_CHECK(ok_run->best_score < 1e-6);

    // Multi-objective metrics & benchmarks sanity
    const auto z1 = gacha::benchmarks::zdt1_reference_front(20);
    GACHA_CHECK(gacha::metrics::igd_plus(z1, z1) < 1e-12);

    // GridMOAStar: short cell_costs row at start.row must throw instead of OOB
    {
        gacha::GridMOAProblem prob;
        prob.rows = 2;
        prob.cols = 3;
        prob.start = {0, 2};
        prob.goal = {1, 2};
        prob.passable = {{true, true, true}, {true, true, true}};
        prob.cell_costs = {{{1.0}}, {{1.0}, {1.0}, {1.0}}};
        GACHA_EXPECT_INVALID((void)gacha::GridMOAStar::solve(prob));
    }

    // NSGA-II / NSGA-III / MOEA/D: inconsistent objective vector dimension must throw
    auto make_inconsistent_mo_eval = [](int flip_after) {
        int calls = 0;
        return [calls, flip_after](const std::vector<double> &x) mutable -> std::vector<double> {
            ++calls;
            if (calls > flip_after) {
                return {x[0]};
            }
            return {x[0], 1.0 - x[0]};
        };
    };
    const auto unit_bounds = gacha::ContinuousBounds::clamp(0.0, 1.0);
    {
        gacha::NSGA2Config cfg;
        cfg.population_size = 4;
        cfg.max_epochs = 2;
        GACHA_EXPECT_INVALID((void)gacha::NSGA2::solve_continuous(
            2, unit_bounds, make_inconsistent_mo_eval(2), cfg));
        GACHA_EXPECT_INVALID((void)gacha::NSGA2::solve_continuous(
            2, unit_bounds, make_inconsistent_mo_eval(5), cfg));
    }
    {
        gacha::NSGA3Config cfg;
        cfg.population_size = 4;
        cfg.max_epochs = 2;
        GACHA_EXPECT_INVALID((void)gacha::NSGA3::solve_continuous(
            2, unit_bounds, make_inconsistent_mo_eval(5), cfg));
    }
    {
        gacha::MOEADConfig cfg;
        cfg.population_size = 4;
        cfg.neighbor_size = 2;
        cfg.max_epochs = 2;
        GACHA_EXPECT_INVALID((void)gacha::MOEAD::solve_continuous(
            2, unit_bounds, make_inconsistent_mo_eval(5), cfg));
    }

    // High-dimensional simplex weights must not overflow signed integers
    const auto many_obj_weights = gacha::detail::mo::generate_simplex_weights(20, 100);
    GACHA_CHECK(!many_obj_weights.empty() && many_obj_weights[0].size() == 20);

    // SA continuous with fixed per-dimension bound (span == 0) must not trigger normal_distribution UB
    {
        gacha::SAConfig sa_cfg;
        sa_cfg.bounds = gacha::ContinuousBounds::clamp({2.0, -5.0}, {2.0, 5.0});
        sa_cfg.max_epochs = 20;
        const auto sa_res = gacha::SimulatedAnnealing::solve_continuous(
            2, -5.0, 5.0, gacha::benchmarks::sphere, sa_cfg);
        GACHA_CHECK(std::abs(sa_res.best_solution[0] - 2.0) < 1e-12);

        sa_cfg.step_scale = 0.0;
        GACHA_EXPECT_INVALID((void)gacha::SimulatedAnnealing::solve_continuous(
            2, -5.0, 5.0, gacha::benchmarks::sphere, sa_cfg));
    }

    // cooling::Quick must follow T0 / (iter + 1), not factorial T0 / (iter + 1)!
    {
        const auto quick = gacha::cooling::quick();
        double temp = 3000.0;
        for (int iter = 1; iter <= 100; ++iter) {
            temp = quick(temp, iter);
        }
        GACHA_CHECK(std::abs(temp - 3000.0 / 101.0) < 1e-9);
    }

    // NSGA2 crowding distance must stay finite/non-NaN even when an objective returns +inf
    {
        int eval_idx = 0;
        auto inf_mo_eval = [&](const std::vector<double> &x) -> std::vector<double> {
            ++eval_idx;
            if (eval_idx % 5 == 0) {
                return {std::numeric_limits<double>::infinity(), 1.0};
            }
            return {x[0], 1.0 - x[0]};
        };
        gacha::NSGA2Config cfg;
        cfg.population_size = 8;
        cfg.max_epochs = 4;
        const auto res = gacha::NSGA2::solve_continuous(2, unit_bounds, inf_mo_eval, cfg);
        GACHA_CHECK(!res.pareto_front.empty());
        for (const auto &sol : res.pareto_front) {
            GACHA_CHECK(!std::isnan(sol.crowding_distance));
        }
    }

    // TabuSearch::solve_discrete must prevent immediate 2-step oscillation (v -> v+1 -> v)
    {
        // Local trap at x=5 (cost 1), barrier at x=6 (cost 2), x=7 (cost 3), global min at x=8 (cost 0)
        const std::array<double, 10> landscape{10.0, 9.0, 8.0, 7.0, 6.0, 1.0, 2.0, 3.0, 0.0, 5.0};
        gacha::TabuConfig tcfg;
        tcfg.max_epochs = 20;
        tcfg.patience = 0;
        tcfg.tabu_tenure = 5;
        std::vector<int> visited;
        const auto tres = gacha::TabuSearch::solve_discrete(
            1, 0, 9,
            [&](const std::vector<int> &x) { return landscape[static_cast<std::size_t>(x[0])]; },
            gacha::concepts::LessComparator{}, tcfg,
            [&](const gacha::EpochSnapshot<std::vector<int>, double> &ev) {
                if (!ev.population.empty()) {
                    visited.push_back(ev.population[0][0]);
                }
            });
        GACHA_CHECK(tres.best_score == 0.0 && tres.best_solution[0] == 8);
        for (std::size_t i = 2; i < visited.size(); ++i) {
            if (visited[i - 1] > 0 && visited[i - 1] < 9) {
                GACHA_CHECK(!(visited[i] == visited[i - 2] && visited[i] != visited[i - 1]));
            }
        }
    }

    // LSHADE: max_evals budget respected during init & negative archive_rate rejected
    {
        gacha::LSHADEConfig lcfg;
        lcfg.max_epochs = 50;
        lcfg.max_evals = 10;
        const auto lres = gacha::LSHADE::solve_continuous(
            5, gacha::ContinuousBounds::clamp(-5.0, 5.0), gacha::benchmarks::sphere, lcfg);
        GACHA_CHECK(lres.eval_count <= 10);

        lcfg.archive_rate = -0.5;
        GACHA_EXPECT_INVALID((void)gacha::LSHADE::solve_continuous(
            5, gacha::ContinuousBounds::clamp(-5.0, 5.0), gacha::benchmarks::sphere, lcfg));
    }

    // ContinuousSpace: scalar clamp bounds must govern SBX / Polynomial Mutation, not init box
    {
        const gacha::encoding::ContinuousSpace sp{
            2, -1.0, 1.0, gacha::ContinuousBounds::clamp(-10.0, 10.0)};
        GACHA_CHECK(sp.bound_low_at(0) == -10.0 && sp.bound_high_at(0) == 10.0);
        std::mt19937 rng(7);
        const std::vector<double> p1{5.0, -5.0};
        const std::vector<double> p2{8.0, -8.0};
        const auto child = gacha::encoding::sbx_crossover(p1, p2, sp, 15.0, rng);
        GACHA_CHECK(child[0] > 1.0 && child[1] < -1.0);
    }

    // ILS: does not overrun max_evals on local_search return
    {
        gacha::ILSConfig icfg;
        icfg.max_epochs = 20;
        icfg.max_evals = 20;
        const auto ires = gacha::IteratedLocalSearch::solve_discrete(
            4, 0, 3,
            [](const std::vector<int> &x) {
                int s = 0;
                for (int v : x) s += v * v;
                return static_cast<double>(s);
            },
            gacha::concepts::LessComparator{}, icfg);
        GACHA_CHECK(ires.eval_count <= 20);
    }

    // HybridPSOSA default config must not trigger catastrophic ~460k SA evaluations
    {
        gacha::HybridPSOSAConfig hcfg;
        GACHA_CHECK(hcfg.sa.max_epochs == 200);
        const auto hres = gacha::HybridPSOSA::solve_discrete(
            4, 0, 1,
            [](const std::vector<int> &) { return 1.0; }, // flat landscape forces stagnation
            gacha::concepts::LessComparator{}, hcfg);
        GACHA_CHECK(hres.eval_count < 5000);
    }

    // Generic unconstrained scalar lambda must compile with BatchEvaluator-aware solvers
    {
        auto generic_sphere = [](const auto &x) {
            double s = 0.0;
            for (double v : x) s += v * v;
            return s;
        };
        const auto box = gacha::ContinuousBounds::clamp(-5.0, 5.0);
        gacha::DEConfig dcfg;
        dcfg.max_epochs = 20;
        GACHA_CHECK(gacha::DifferentialEvolution::solve_continuous(2, box, generic_sphere, dcfg).best_score < 1.0);
        gacha::GAConfig gcfg;
        gcfg.max_epochs = 20;
        GACHA_CHECK(gacha::GeneticAlgorithm::solve_continuous(2, box, generic_sphere, gcfg).best_score < 5.0);

        // Pure BatchEvaluator lambda works with GeneticAlgorithm::solve_continuous
        auto pure_batch = [](std::span<const std::vector<double>> batch) {
            std::vector<double> out(batch.size());
            for (std::size_t i = 0; i < batch.size(); ++i) {
                out[i] = gacha::benchmarks::sphere(batch[i]);
            }
            return out;
        };
        GACHA_CHECK(gacha::GeneticAlgorithm::solve_continuous(2, box, pure_batch, gcfg).best_score < 5.0);
    }

    // StopTracker ConstrainedScore target_score & improve_eps integration
    {
        const gacha::FeasibilityComparator<> fcmp{};
        const gacha::ConstrainedScore<double> infeas_low{0.0, 0.5};
        const gacha::ConstrainedScore<double> feas_ok{2.0, 0.0};
        const gacha::ConstrainedScore<double> feas_tiny{1.9999999999, 0.0};
        GACHA_CHECK(!gacha::detail::is_target_reached(infeas_low, 1.0, fcmp));
        GACHA_CHECK(gacha::detail::is_target_reached(feas_ok, 2.5, fcmp));
        GACHA_CHECK(!gacha::detail::is_significant_improvement(feas_tiny, feas_ok, fcmp, 1e-6));
        GACHA_CHECK(gacha::detail::is_significant_improvement(feas_ok, infeas_low, fcmp, 1e-6));
    }

    // Non-arithmetic custom Score compiles & runs with SA and ALNS
    {
        struct CustomScore {
            int penalty;
            double cost;
        };
        auto better = [](const CustomScore &a, const CustomScore &b) {
            return (a.penalty != b.penalty) ? (a.penalty < b.penalty) : (a.cost < b.cost);
        };
        auto eval = [](const std::vector<int> &x) { return CustomScore{x[0] > 0 ? 1 : 0, static_cast<double>(x[0])}; };
        gacha::SAConfig scfg;
        scfg.max_epochs = 10;
        const auto sres = gacha::SimulatedAnnealing::solve(
            std::vector<int>{2}, eval, better,
            [](const std::vector<int> &s, double, std::mt19937 &) {
                return std::vector<int>{std::max(0, s[0] - 1)};
            },
            scfg);
        GACHA_CHECK(sres.best_score.penalty == 0);

        gacha::ALNSConfig acfg;
        acfg.max_epochs = 10;
        acfg.acceptance = gacha::ALNSAcceptance::HillClimbing;
        std::vector<std::function<std::vector<int>(const std::vector<int> &, std::mt19937 &)>> destroys{
            [](const std::vector<int> &s, std::mt19937 &) { return s; }};
        std::vector<std::function<std::vector<int>(std::vector<int>, std::mt19937 &)>> repairs{
            [](std::vector<int> s, std::mt19937 &) {
                s[0] = std::max(0, s[0] - 1);
                return s;
            }};
        const auto ares = gacha::ALNS::solve(std::vector<int>{2}, eval, better, destroys, repairs, acfg);
        GACHA_CHECK(ares.best_score.penalty == 0);
    }

    // Upfront config parameter validations
    {
        const auto box = gacha::ContinuousBounds::clamp(-5.0, 5.0);
        gacha::CMAESConfig ccfg;
        ccfg.min_sigma = 0.0;
        GACHA_EXPECT_INVALID((void)gacha::CMAES::solve_continuous(2, box, gacha::benchmarks::sphere, ccfg));

        gacha::SAConfig scfg;
        scfg.min_temp = -1.0;
        GACHA_EXPECT_INVALID((void)gacha::SimulatedAnnealing::solve_continuous(2, -5.0, 5.0, gacha::benchmarks::sphere, scfg));

        gacha::GAConfig gcfg;
        gcfg.eta_c = -1.0;
        GACHA_EXPECT_INVALID((void)gacha::GeneticAlgorithm::solve_continuous(2, box, gacha::benchmarks::sphere, gcfg));

        gacha::ACOConfig aco_cfg;
        aco_cfg.q = 0.0;
        GACHA_EXPECT_INVALID((void)gacha::AntColony::solve_permutation(
            4, [](const std::vector<int> &) { return 1.0; }, gacha::concepts::LessComparator{}, aco_cfg));

        gacha::HLNSConfig hcfg;
        hcfg.trace_decay = 1.5;
        GACHA_EXPECT_INVALID((void)gacha::TraceGuidedHLNS::solve_permutation(
            4, [](const std::vector<int> &) { return 1.0; }, gacha::concepts::LessComparator{}, hcfg));
    }

    std::cout << "test_umbrella_and_validation passed!\n";
    return 0;
}
