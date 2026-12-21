#pragma once

#include "../../core/validation.hpp"

#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace gacha::linalg {

/**
 * @brief Lower-triangular Cholesky factor L of a symmetric positive-definite matrix A = L * L^T.
 *
 * Stored in row-major order (n * n) with entries above the diagonal equal to zero.
 */
struct CholeskyFactor {
    std::size_t n = 0;
    std::vector<double> L{};
    double jitter_used = 0.0;

    [[nodiscard]] bool empty() const noexcept { return n == 0; }
};

/**
 * @brief Computes the lower-triangular Cholesky decomposition A = L * L^T in row-major layout.
 *
 * @param n Matrix dimension (n >= 1).
 * @param a Symmetric matrix A stored in row-major order (size >= n * n). Only the lower triangle is read.
 * @param L Output lower-triangular matrix of size n * n.
 * @return true if A is symmetric positive definite, false otherwise.
 */
[[nodiscard]] inline bool cholesky_decompose(std::size_t n,
                                             std::span<const double> a,
                                             std::vector<double> &L) {
    detail::require(n > 0, "cholesky_decompose: matrix dimension must be > 0");
    detail::require(a.size() == n * n, "cholesky_decompose: matrix buffer size must equal n * n");

    L.assign(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t row_i = i * n;
        for (std::size_t j = 0; j <= i; ++j) {
            const std::size_t row_j = j * n;
            double sum = a[row_i + j];
            for (std::size_t k = 0; k < j; ++k) {
                sum -= L[row_i + k] * L[row_j + k];
            }
            if (i == j) {
                if (!std::isfinite(sum) || sum <= 0.0) {
                    return false;
                }
                L[row_i + j] = std::sqrt(sum);
            } else {
                L[row_i + j] = sum / L[row_j + j];
            }
        }
    }
    return true;
}

/**
 * @brief Attempts Cholesky decomposition, adding exponentially increasing diagonal jitter if needed.
 *
 * First attempts exact decomposition (jitter = 0). On failure, retries with
 * `initial_jitter * 10^attempt` added to the diagonal up to @p max_attempts times.
 */
[[nodiscard]] inline std::optional<CholeskyFactor> cholesky_decompose_with_jitter(
    std::size_t n,
    std::span<const double> a,
    double initial_jitter = 1e-10,
    int max_attempts = 8) {
    detail::require(n > 0, "cholesky_decompose_with_jitter: matrix dimension must be > 0");
    detail::require(a.size() == n * n,
                    "cholesky_decompose_with_jitter: matrix buffer size must equal n * n");
    detail::require(initial_jitter >= 0.0 && std::isfinite(initial_jitter),
                    "cholesky_decompose_with_jitter: initial_jitter must be finite and >= 0");
    detail::require(max_attempts >= 0,
                    "cholesky_decompose_with_jitter: max_attempts must be >= 0");

    CholeskyFactor factor;
    factor.n = n;
    if (cholesky_decompose(n, a, factor.L)) {
        factor.jitter_used = 0.0;
        return factor;
    }

    if (initial_jitter == 0.0 || max_attempts == 0) {
        return std::nullopt;
    }

    std::vector<double> shifted(a.begin(), a.end());
    double jitter = initial_jitter;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        for (std::size_t i = 0; i < n; ++i) {
            shifted[i * n + i] = a[i * n + i] + jitter;
        }
        if (cholesky_decompose(n, shifted, factor.L)) {
            factor.jitter_used = jitter;
            return factor;
        }
        jitter *= 10.0;
    }
    return std::nullopt;
}

/**
 * @brief Solves L * x = b for lower-triangular L via forward substitution.
 */
inline void solve_lower_triangular(std::size_t n,
                                   std::span<const double> L,
                                   std::span<const double> b,
                                   std::vector<double> &x) {
    detail::require(n > 0, "solve_lower_triangular: dimension must be > 0");
    detail::require(L.size() == n * n, "solve_lower_triangular: L size must equal n * n");
    detail::require(b.size() == n, "solve_lower_triangular: b size must equal n");

    x.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t row_i = i * n;
        double sum = b[i];
        for (std::size_t k = 0; k < i; ++k) {
            sum -= L[row_i + k] * x[k];
        }
        const double diag = L[row_i + i];
        detail::require(diag != 0.0 && std::isfinite(diag),
                        "solve_lower_triangular: singular or non-finite diagonal entry");
        x[i] = sum / diag;
    }
}

/**
 * @brief Solves L^T * x = b for lower-triangular L via backward substitution.
 */
inline void solve_upper_triangular_transpose(std::size_t n,
                                             std::span<const double> L,
                                             std::span<const double> b,
                                             std::vector<double> &x) {
    detail::require(n > 0, "solve_upper_triangular_transpose: dimension must be > 0");
    detail::require(L.size() == n * n,
                    "solve_upper_triangular_transpose: L size must equal n * n");
    detail::require(b.size() == n, "solve_upper_triangular_transpose: b size must equal n");

    x.resize(n);
    for (std::size_t ii = n; ii > 0; --ii) {
        const std::size_t i = ii - 1;
        double sum = b[i];
        for (std::size_t k = i + 1; k < n; ++k) {
            sum -= L[k * n + i] * x[k];
        }
        const double diag = L[i * n + i];
        detail::require(diag != 0.0 && std::isfinite(diag),
                        "solve_upper_triangular_transpose: singular or non-finite diagonal entry");
        x[i] = sum / diag;
    }
}

/**
 * @brief Solves (L * L^T) * x = b using a precomputed Cholesky factor.
 */
[[nodiscard]] inline std::vector<double> cholesky_solve(const CholeskyFactor &chol,
                                                        std::span<const double> b) {
    detail::require(!chol.empty(), "cholesky_solve: CholeskyFactor is empty");
    std::vector<double> y;
    std::vector<double> x;
    solve_lower_triangular(chol.n, chol.L, b, y);
    solve_upper_triangular_transpose(chol.n, chol.L, y, x);
    return x;
}

/**
 * @brief Computes log(det(A)) = 2 * sum_i log(L_ii) for A = L * L^T.
 */
[[nodiscard]] inline double cholesky_log_determinant(const CholeskyFactor &chol) {
    detail::require(!chol.empty(), "cholesky_log_determinant: CholeskyFactor is empty");
    double log_det = 0.0;
    for (std::size_t i = 0; i < chol.n; ++i) {
        log_det += std::log(chol.L[i * chol.n + i]);
    }
    return 2.0 * log_det;
}

/**
 * @brief Computes ||L^{-1} b||_2^2 = b^T (L * L^T)^{-1} b without explicit inversion.
 */
[[nodiscard]] inline double cholesky_quadratic_form(const CholeskyFactor &chol,
                                                    std::span<const double> b) {
    detail::require(!chol.empty(), "cholesky_quadratic_form: CholeskyFactor is empty");
    std::vector<double> v;
    solve_lower_triangular(chol.n, chol.L, b, v);
    double sq_norm = 0.0;
    for (double val : v) {
        sq_norm += val * val;
    }
    return sq_norm;
}

} // namespace gacha::linalg
