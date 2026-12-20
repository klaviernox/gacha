#include "gacha/utilities/linalg/cholesky.hpp"
#include "gacha/utilities/linalg/eigen.hpp"
#include "gacha/utilities/sampling/normal.hpp"
#include "gacha/utilities/sampling/quasi_random.hpp"
#include "test_common.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <vector>

namespace {

void test_cholesky() {
    // Symmetric positive-definite 3x3 matrix:
    // [ 4, 12, -16 ]
    // [ 12, 37, -43 ]
    // [ -16, -43, 98 ]
    const std::size_t n = 3;
    const std::vector<double> A = {
        4.0, 12.0, -16.0,
        12.0, 37.0, -43.0,
        -16.0, -43.0, 98.0,
    };

    std::vector<double> L;
    GACHA_CHECK(gacha::linalg::cholesky_decompose(n, A, L));

    // Verify L * L^T == A
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                sum += L[i * n + k] * L[j * n + k];
            }
            GACHA_CHECK(std::abs(sum - A[i * n + j]) < 1e-10);
        }
    }

    const auto chol_opt = gacha::linalg::cholesky_decompose_with_jitter(n, A);
    GACHA_CHECK(chol_opt.has_value());
    GACHA_CHECK(chol_opt->jitter_used == 0.0);

    // Verify solve A * x = b
    const std::vector<double> x_true = {1.5, -2.0, 0.75};
    std::vector<double> b(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            b[i] += A[i * n + j] * x_true[j];
        }
    }
    const auto x_sol = gacha::linalg::cholesky_solve(*chol_opt, b);
    for (std::size_t i = 0; i < n; ++i) {
        GACHA_CHECK(std::abs(x_sol[i] - x_true[i]) < 1e-10);
    }

    // det(A) = (2 * 1 * 3)^2 = 36 => log(det(A)) = log(36)
    const double log_det = gacha::linalg::cholesky_log_determinant(*chol_opt);
    GACHA_CHECK(std::abs(log_det - std::log(36.0)) < 1e-10);

    // Quadratic form b^T A^{-1} b == b^T x_true
    double expected_qf = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        expected_qf += b[i] * x_true[i];
    }
    const double qf = gacha::linalg::cholesky_quadratic_form(*chol_opt, b);
    GACHA_CHECK(std::abs(qf - expected_qf) < 1e-9);

    // Singular PSD matrix should fail exact Cholesky, succeed with jitter fallback.
    const std::vector<double> singular = {
        1.0, 1.0,
        1.0, 1.0,
    };
    GACHA_CHECK(!gacha::linalg::cholesky_decompose(2, singular, L));
    const auto jittered = gacha::linalg::cholesky_decompose_with_jitter(2, singular, 1e-8, 6);
    GACHA_CHECK(jittered.has_value());
    GACHA_CHECK(jittered->jitter_used > 0.0);

    // Strongly indefinite matrix should fail even with tiny jitter.
    const std::vector<double> indef = {
        -5.0, 0.0,
        0.0, -5.0,
    };
    GACHA_CHECK(!gacha::linalg::cholesky_decompose_with_jitter(2, indef, 1e-8, 3).has_value());

    // Invalid inputs
    const std::vector<double> empty_vec;
    const std::vector<double> short_vec = {1.0, 0.0};
    GACHA_EXPECT_INVALID((void)gacha::linalg::cholesky_decompose(0, empty_vec, L));
    GACHA_EXPECT_INVALID((void)gacha::linalg::cholesky_decompose(2, short_vec, L));
}

void test_eigen_jacobi() {
    const int n = 4;
    const std::vector<double> A = {
        4.0, 1.0, -2.0, 2.0,
        1.0, 2.0, 0.0, 1.0,
        -2.0, 0.0, 3.0, -2.0,
        2.0, 1.0, -2.0, -1.0,
    };

    std::vector<double> vals;
    std::vector<double> vecs;
    gacha::linalg::symmetric_eigen_jacobi(n, A, vals, vecs);
    GACHA_CHECK(vals.size() == 4);
    GACHA_CHECK(vecs.size() == 16);

    const std::size_t sn = static_cast<std::size_t>(n);
    // Check V^T * V = I
    for (std::size_t i = 0; i < sn; ++i) {
        for (std::size_t j = 0; j < sn; ++j) {
            double dot = 0.0;
            for (std::size_t r = 0; r < sn; ++r) {
                dot += vecs[r * sn + i] * vecs[r * sn + j];
            }
            const double expected = (i == j) ? 1.0 : 0.0;
            GACHA_CHECK(std::abs(dot - expected) < 1e-10);
        }
    }

    // Check V * diag(vals) * V^T = A
    for (std::size_t i = 0; i < sn; ++i) {
        for (std::size_t j = 0; j < sn; ++j) {
            double recon = 0.0;
            for (std::size_t k = 0; k < sn; ++k) {
                recon += vecs[i * sn + k] * vals[k] * vecs[j * sn + k];
            }
            GACHA_CHECK(std::abs(recon - A[i * sn + j]) < 1e-10);
        }
    }

    GACHA_EXPECT_INVALID(gacha::linalg::symmetric_eigen_jacobi(0, {}, vals, vecs));
    GACHA_EXPECT_INVALID(gacha::linalg::symmetric_eigen_jacobi(2, {1.0}, vals, vecs));
}

void test_normal_distribution() {
    GACHA_CHECK(std::abs(gacha::sampling::normal_pdf(0.0) - 0.3989422804) < 1e-9);
    GACHA_CHECK(std::abs(gacha::sampling::normal_log_pdf(1.5) -
                         std::log(gacha::sampling::normal_pdf(1.5))) < 1e-12);
    GACHA_CHECK(std::abs(gacha::sampling::normal_cdf(0.0) - 0.5) < 1e-12);
    GACHA_CHECK(std::abs(gacha::sampling::normal_cdf(1.9599639845) - 0.975) < 1e-6);
    GACHA_CHECK(std::abs(gacha::sampling::normal_cdf(-1.23) +
                         gacha::sampling::normal_cdf(1.23) - 1.0) < 1e-12);

    GACHA_CHECK(gacha::sampling::standard_ei_factor(-100.0) == 0.0);
    GACHA_CHECK(gacha::sampling::standard_ei_factor(0.0) > 0.39);
    GACHA_CHECK(gacha::sampling::standard_ei_factor(2.0) >
                gacha::sampling::standard_ei_factor(0.0));
}

void test_quasi_random_sampling() {
    // Van der Corput radical inverse sanity
    GACHA_CHECK(std::abs(gacha::sampling::radical_inverse(1, 2) - 0.5) < 1e-12);
    GACHA_CHECK(std::abs(gacha::sampling::radical_inverse(2, 2) - 0.25) < 1e-12);
    GACHA_CHECK(std::abs(gacha::sampling::radical_inverse(3, 2) - 0.75) < 1e-12);
    GACHA_CHECK(std::abs(gacha::sampling::radical_inverse(1, 3) - (1.0 / 3.0)) < 1e-12);
    GACHA_EXPECT_INVALID((void)gacha::sampling::radical_inverse(1, 1));

    // Latin Hypercube stratification check: exactly 1 sample per stratum in every dimension
    std::mt19937 rng(123);
    const std::size_t n = 20;
    const std::size_t dim = 5;
    const auto lhs = gacha::sampling::latin_hypercube(n, dim, rng);
    GACHA_CHECK(lhs.size() == n);
    for (std::size_t d = 0; d < dim; ++d) {
        std::vector<int> bins(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            const double v = lhs[i][d];
            GACHA_CHECK(v >= 0.0 && v < 1.0);
            const std::size_t bin = static_cast<std::size_t>(v * static_cast<double>(n));
            GACHA_CHECK(bin < n);
            bins[bin] += 1;
        }
        for (int count : bins) {
            GACHA_CHECK(count == 1);
        }
    }

    // Halton sequence in 12D (verifies dynamic prime generation & [0, 1) range)
    const auto halton = gacha::sampling::halton_sequence(32, 12, 1);
    GACHA_CHECK(halton.size() == 32);
    for (const auto &pt : halton) {
        GACHA_CHECK(pt.size() == 12);
        for (double v : pt) {
            GACHA_CHECK(v >= 0.0 && v < 1.0);
        }
    }

    // Randomized Halton determinism & ContinuousSpace scaling
    const auto bounds = gacha::ContinuousBounds::clamp({-2.0, 10.0}, {3.0, 20.0});
    const auto space = gacha::encoding::ContinuousSpace::from_bounds(2, bounds);
    std::mt19937 rng1(777);
    std::mt19937 rng2(777);
    const auto rh1 = gacha::sampling::randomized_halton_sequence(16, space, rng1);
    const auto rh2 = gacha::sampling::randomized_halton_sequence(16, space, rng2);
    GACHA_CHECK(rh1 == rh2);
    for (const auto &pt : rh1) {
        GACHA_CHECK(pt[0] >= -2.0 && pt[0] <= 3.0);
        GACHA_CHECK(pt[1] >= 10.0 && pt[1] <= 20.0);
    }

    GACHA_EXPECT_INVALID((void)gacha::sampling::latin_hypercube(5, 0, rng));
    GACHA_EXPECT_INVALID((void)gacha::sampling::halton_sequence(5, 0));
}

} // namespace

int main() {
    test_cholesky();
    test_eigen_jacobi();
    test_normal_distribution();
    test_quasi_random_sampling();
    std::cout << "test_linalg_and_sampling passed.\n";
    return 0;
}
