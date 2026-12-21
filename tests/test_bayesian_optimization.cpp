#include "gacha/algorithms/surrogate/bo.hpp"
#include "gacha/algorithms/surrogate/gp.hpp"
#include "gacha/benchmarks/functions.hpp"
#include "test_common.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace {

// Classic 1D Forrester benchmark on [0, 1], global minimum ~ -6.02074 at x ~ 0.75725.
double forrester_1d(const std::vector<double> &x) {
    const double t = 6.0 * x[0] - 2.0;
    return t * t * std::sin(12.0 * x[0] - 4.0);
}

// 2D Branin-Hoo on x1 in [-5, 10], x2 in [0, 15], global minimum ~ 0.397887.
double branin_2d(const std::vector<double> &x) {
    constexpr double kPi = 3.14159265358979323846;
    const double a = 1.0;
    const double b = 5.1 / (4.0 * kPi * kPi);
    const double c = 5.0 / kPi;
    const double r = 6.0;
    const double s = 10.0;
    const double t = 1.0 / (8.0 * kPi);
    const double term = x[1] - b * x[0] * x[0] + c * x[0] - r;
    return a * term * term + s * (1.0 - t) * std::cos(x[0]) + s;
}

void test_gp_interpolation_and_uncertainty() {
    std::vector<std::vector<double>> X = {{0.0}, {0.25}, {0.5}, {0.75}, {1.0}};
    std::vector<double> y;
    for (const auto &pt : X) {
        y.push_back(std::sin(6.283185307179586 * pt[0]));
    }

    for (auto kernel : {gacha::KernelType::RBF, gacha::KernelType::Matern32,
                        gacha::KernelType::Matern52}) {
        gacha::GPConfig cfg;
        cfg.kernel = kernel;
        cfg.lengthscale = 0.25;
        cfg.noise_variance = 1e-8;

        gacha::GaussianProcess gp(cfg);
        gp.fit(X, y);
        GACHA_CHECK(gp.is_fitted());
        GACHA_CHECK(gp.size() == X.size());
        GACHA_CHECK(gp.dimension() == 1);
        GACHA_CHECK(std::isfinite(gp.log_marginal_likelihood()));

        // Interpolation at training points & scratch-buffer parity
        std::vector<double> k_star;
        std::vector<double> v_scratch;
        for (std::size_t i = 0; i < X.size(); ++i) {
            const auto p1 = gp.predict(X[i]);
            const auto p2 = gp.predict_with_scratch(X[i], k_star, v_scratch);
            GACHA_CHECK(std::abs(p1.mean - y[i]) < 1e-4);
            GACHA_CHECK(p1.variance >= 0.0 && p1.variance < 1e-5);
            GACHA_CHECK(std::abs(p1.mean - p2.mean) < 1e-12);
            GACHA_CHECK(std::abs(p1.variance - p2.variance) < 1e-12);
        }

        // Predictive variance should be larger away from observed points
        const auto p_obs = gp.predict(std::vector<double>{0.5});
        const auto p_mid = gp.predict(std::vector<double>{0.375});
        const auto p_far = gp.predict(std::vector<double>{1.5});
        GACHA_CHECK(p_mid.variance > p_obs.variance);
        GACHA_CHECK(p_far.variance > p_mid.variance);

        // Hyperparameter optimization should never degrade LML
        const double lml_before = gp.log_marginal_likelihood();
        std::mt19937 rng(42);
        gp.optimize_hyperparameters(rng, 4, 25);
        GACHA_CHECK(gp.log_marginal_likelihood() >= lml_before - 1e-9);
    }

    // ARD test in 2D
    gacha::GPConfig ard_cfg;
    ard_cfg.use_ard = true;
    ard_cfg.kernel = gacha::KernelType::Matern52;
    gacha::GaussianProcess ard_gp(ard_cfg);
    ard_gp.fit({{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}, {0.5, 0.5}},
               {0.0, 1.0, 0.01, 1.01, 0.5});
    std::mt19937 rng(7);
    ard_gp.optimize_hyperparameters(rng, 3, 20);
    GACHA_CHECK(ard_gp.params().lengthscales.size() == 2);
    const auto pred = ard_gp.predict(std::vector<double>{0.5, 0.2});
    GACHA_CHECK(std::isfinite(pred.mean) && pred.variance >= 0.0);
}

void test_bo_1d_forrester_low_nfe() {
    gacha::BOConfig cfg;
    cfg.init_samples = 5;
    cfg.max_epochs = 0;
    cfg.max_evals = 20;
    cfg.record_history = true;
    cfg.seed = 42;

    const auto res = gacha::BayesianOptimization::solve_continuous(1, 0.0, 1.0, forrester_1d, cfg);
    GACHA_CHECK(res.eval_count == 20);
    GACHA_CHECK(res.stop_reason == gacha::StopReason::MaxEvals);
    GACHA_CHECK(res.best_solution.size() == 1);
    GACHA_CHECK(res.best_solution[0] >= 0.0 && res.best_solution[0] <= 1.0);
    // Global minimum is ~ -6.02074; 20-eval BO should reliably get below -5.8.
    GACHA_CHECK(res.best_score < -5.8);
    GACHA_CHECK(!res.history.empty());
    GACHA_CHECK(res.history.size() == res.history_evals.size());
    GACHA_CHECK(res.history.back() == res.best_score);
}

void test_bo_2d_heterogeneous_bounds_and_observer() {
    const auto bounds = gacha::ContinuousBounds::clamp({-5.0, 0.0}, {10.0, 15.0});

    gacha::BOConfig cfg;
    cfg.init_samples = 8;
    cfg.max_epochs = 0;
    cfg.max_evals = 32;
    cfg.seed = 123;

    int obs_calls = 0;
    const auto res = gacha::BayesianOptimization::solve_continuous(
        2, bounds, branin_2d, cfg,
        [&](const gacha::EpochSnapshot<std::vector<double>, double> &snap) {
            ++obs_calls;
            GACHA_CHECK(snap.best_solution.size() == 2);
            GACHA_CHECK(snap.best_solution[0] >= -5.0 && snap.best_solution[0] <= 10.0);
            GACHA_CHECK(snap.best_solution[1] >= 0.0 && snap.best_solution[1] <= 15.0);
            GACHA_CHECK(!snap.population.empty());
        });

    GACHA_CHECK(obs_calls > 0);
    GACHA_CHECK(res.eval_count == 32);
    GACHA_CHECK(res.best_solution.size() == 2);
    GACHA_CHECK(res.best_solution[0] >= -5.0 && res.best_solution[0] <= 10.0);
    GACHA_CHECK(res.best_solution[1] >= 0.0 && res.best_solution[1] <= 15.0);
    // Branin global min is ~ 0.3979; 32-eval BO should easily get below 1.0.
    GACHA_CHECK(res.best_score < 1.0);
}

void test_bo_acquisitions_inits_and_determinism() {
    for (auto acq : {gacha::AcquisitionType::EI, gacha::AcquisitionType::UCB,
                     gacha::AcquisitionType::PI}) {
        gacha::BOConfig cfg;
        cfg.acquisition = acq;
        cfg.init_samples = 6;
        cfg.max_epochs = 0;
        cfg.max_evals = 24;
        cfg.seed = 99;
        const auto res = gacha::BayesianOptimization::solve_continuous(
            2, -3.0, 3.0, gacha::benchmarks::sphere, cfg);
        GACHA_CHECK(res.eval_count == 24);
        GACHA_CHECK(res.best_score < 0.5);
    }

    for (auto init : {gacha::BOInitMethod::LatinHypercube, gacha::BOInitMethod::Halton,
                      gacha::BOInitMethod::RandomizedHalton, gacha::BOInitMethod::Random}) {
        gacha::BOConfig cfg;
        cfg.init_method = init;
        cfg.init_samples = 6;
        cfg.max_epochs = 0;
        cfg.max_evals = 16;
        cfg.seed = 11;
        const auto res = gacha::BayesianOptimization::solve_continuous(
            2, -2.0, 2.0, gacha::benchmarks::sphere, cfg);
        GACHA_CHECK(res.eval_count == 16);
        GACHA_CHECK(std::isfinite(res.best_score));
    }

    // Determinism check
    gacha::BOConfig det_cfg;
    det_cfg.init_samples = 5;
    det_cfg.max_epochs = 12;
    det_cfg.record_history = true;
    det_cfg.seed = 2026;
    const auto r1 = gacha::BayesianOptimization::solve_continuous(
        2, -2.0, 2.0, gacha::benchmarks::sphere, det_cfg);
    const auto r2 = gacha::BayesianOptimization::solve_continuous(
        2, -2.0, 2.0, gacha::benchmarks::sphere, det_cfg);
    GACHA_CHECK(r1.best_score == r2.best_score);
    GACHA_CHECK(r1.best_solution == r2.best_solution);
    GACHA_CHECK(r1.history == r2.history);
}

void test_bo_stopping_and_validation() {
    gacha::BOConfig target_cfg;
    target_cfg.init_samples = 4;
    target_cfg.max_epochs = 40;
    target_cfg.target_score = 0.25;
    target_cfg.seed = 42;
    const auto res = gacha::BayesianOptimization::solve_continuous(
        2, -2.0, 2.0, gacha::benchmarks::sphere, target_cfg);
    GACHA_CHECK(res.stop_reason == gacha::StopReason::TargetReached);
    GACHA_CHECK(res.best_score <= 0.25);

    // Validation checks
    gacha::BOConfig bad_cfg;
    bad_cfg.lengthscale = -1.0;
    GACHA_EXPECT_INVALID((void)gacha::BayesianOptimization::solve_continuous(
        2, -1.0, 1.0, gacha::benchmarks::sphere, bad_cfg));

    GACHA_EXPECT_INVALID((void)gacha::BayesianOptimization::solve_continuous(
        2, gacha::ContinuousBounds::unconstrained(), gacha::benchmarks::sphere));

    const auto expected_err = gacha::try_solve([&]() {
        return gacha::BayesianOptimization::solve_continuous(
            0, -1.0, 1.0, gacha::benchmarks::sphere);
    });
    GACHA_CHECK(!expected_err.has_value());
}

void test_policy_functors_and_custom_acquisition() {
    static_assert(gacha::concepts::StationaryKernel<gacha::kernel::RBF>);
    static_assert(gacha::concepts::StationaryKernel<gacha::kernel::Matern32>);
    static_assert(gacha::concepts::StationaryKernel<gacha::kernel::Matern52>);
    static_assert(gacha::concepts::AcquisitionFunction<gacha::acquisition::EI>);
    static_assert(gacha::concepts::AcquisitionFunction<gacha::acquisition::UCB>);
    static_assert(gacha::concepts::AcquisitionFunction<gacha::acquisition::PI>);

    // Kernel functors at r^2 = 0 equal signal_variance and decay with distance.
    GACHA_CHECK(std::abs(gacha::kernel::rbf()(0.0, 2.5) - 2.5) < 1e-12);
    GACHA_CHECK(std::abs(gacha::kernel::matern32()(0.0, 2.5) - 2.5) < 1e-12);
    GACHA_CHECK(std::abs(gacha::kernel::matern52()(0.0, 2.5) - 2.5) < 1e-12);
    GACHA_CHECK(gacha::kernel::matern52()(1.0, 1.0) < 1.0);

    // Built-in acquisition functor must match BOConfig::acquisition bit-for-bit.
    gacha::BOConfig cfg;
    cfg.acquisition = gacha::AcquisitionType::UCB;
    cfg.kappa = 1.75;
    cfg.init_samples = 5;
    cfg.max_epochs = 10;
    cfg.seed = 314;

    const auto r_enum = gacha::BayesianOptimization::solve_continuous(
        2, -2.0, 2.0, gacha::benchmarks::sphere, cfg);
    const auto r_policy = gacha::BayesianOptimization::solve_continuous(
        2, -2.0, 2.0, gacha::benchmarks::sphere, gacha::acquisition::ucb(1.75), cfg);
    GACHA_CHECK(r_enum.best_score == r_policy.best_score);
    GACHA_CHECK(r_enum.best_solution == r_policy.best_solution);

    // Custom user acquisition lambda (e.g., optimistic mean - 1.5 * std negated)
    auto custom_acq = [](const gacha::GPPrediction &pred, double) {
        return 1.5 * pred.std_dev() - pred.mean;
    };
    const auto bounds = gacha::ContinuousBounds::clamp(-2.0, 2.0);
    const auto r_custom = gacha::BayesianOptimization::solve_continuous(
        2, bounds, gacha::benchmarks::sphere, custom_acq, cfg);
    GACHA_CHECK(r_custom.best_score < 0.5);
}

void test_gp_fit_strong_exception_safety() {
    gacha::GPConfig cfg;
    cfg.noise_variance = 0.0;
    cfg.jitter = 0.0; // Force exact Cholesky failure on duplicate inputs
    gacha::GaussianProcess gp(cfg);

    // 1. Failing initial fit must keep GP unfitted and size == 0.
    GACHA_EXPECT_INVALID(gp.fit({{0.5}, {0.5}}, {1.0, 2.0}));
    GACHA_CHECK(!gp.is_fitted());
    GACHA_CHECK(gp.size() == 0);
    GACHA_CHECK(gp.dimension() == 0);

    // 2. Valid fit succeeds.
    gp.fit({{0.0}, {1.0}}, {2.0, 4.0});
    GACHA_CHECK(gp.is_fitted());
    GACHA_CHECK(gp.size() == 2);
    GACHA_CHECK(gp.dimension() == 1);
    const auto before_pred = gp.predict(std::vector<double>{0.5});

    // 3. Subsequent failed fit (larger N with duplicate points -> Cholesky failure)
    //    must preserve prior fitted state completely (no X_/alpha_ size mismatch or OOB).
    GACHA_EXPECT_INVALID(
        gp.fit({{0.1, 0.2}, {0.1, 0.2}, {0.5, 0.5}, {0.9, 0.9}}, {1.0, 2.0, 3.0, 4.0}));
    GACHA_CHECK(gp.is_fitted());
    GACHA_CHECK(gp.size() == 2);
    GACHA_CHECK(gp.dimension() == 1);
    const auto after_pred = gp.predict(std::vector<double>{0.5});
    GACHA_CHECK(std::abs(after_pred.mean - before_pred.mean) < 1e-12);
    GACHA_CHECK(std::abs(after_pred.variance - before_pred.variance) < 1e-12);

    // 4. Non-finite X coordinates must be rejected without corrupting prior state.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    GACHA_EXPECT_INVALID(gp.fit({{0.0}, {nan}}, {1.0, 2.0}));
    GACHA_CHECK(gp.is_fitted());
    GACHA_CHECK(gp.size() == 2);
}

} // namespace

int main() {
    test_gp_interpolation_and_uncertainty();
    test_bo_1d_forrester_low_nfe();
    test_bo_2d_heterogeneous_bounds_and_observer();
    test_bo_acquisitions_inits_and_determinism();
    test_bo_stopping_and_validation();
    test_policy_functors_and_custom_acquisition();
    test_gp_fit_strong_exception_safety();
    std::cout << "test_bayesian_optimization passed.\n";
    return 0;
}
