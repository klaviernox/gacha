#pragma once

#include "../../core/validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace gacha::linalg {

/**
 * @brief Cyclic Jacobi eigendecomposition for an n x n real symmetric matrix A.
 *
 * Produces eigenvalues @p eigenvalues and orthonormal eigenvector columns @p eigenvectors
 * in row-major order such that A = eigenvectors * diag(eigenvalues) * eigenvectors^T.
 */
inline void symmetric_eigen_jacobi(int n,
                                   std::vector<double> a,
                                   std::vector<double> &eigenvalues,
                                   std::vector<double> &eigenvectors) {
    detail::require(n > 0, "symmetric_eigen_jacobi: matrix dimension must be > 0");
    const std::size_t sn = static_cast<std::size_t>(n);
    detail::require(a.size() == sn * sn,
                    "symmetric_eigen_jacobi: matrix buffer size must equal n * n");

    eigenvectors.assign(sn * sn, 0.0);
    for (int i = 0; i < n; ++i) {
        eigenvectors[static_cast<std::size_t>(i) * sn + static_cast<std::size_t>(i)] = 1.0;
    }

    const int max_sweeps = std::max(30, n * 10);
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off_diag_max = 0.0;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const std::size_t sp = static_cast<std::size_t>(p);
                const std::size_t sq = static_cast<std::size_t>(q);
                const double apq = a[sp * sn + sq];
                off_diag_max = std::max(off_diag_max, std::abs(apq));
                if (std::abs(apq) <= 1e-15) {
                    continue;
                }

                const double app = a[sp * sn + sp];
                const double aqq = a[sq * sn + sq];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                                     ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                     : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                a[sp * sn + sp] = app - t * apq;
                a[sq * sn + sq] = aqq + t * apq;
                a[sp * sn + sq] = 0.0;
                a[sq * sn + sp] = 0.0;

                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) {
                        continue;
                    }
                    const std::size_t sr = static_cast<std::size_t>(r);
                    const double arp = a[sr * sn + sp];
                    const double arq = a[sr * sn + sq];
                    const double new_rp = c * arp - s * arq;
                    const double new_rq = s * arp + c * arq;
                    a[sr * sn + sp] = new_rp;
                    a[sp * sn + sr] = new_rp;
                    a[sr * sn + sq] = new_rq;
                    a[sq * sn + sr] = new_rq;
                }

                for (int r = 0; r < n; ++r) {
                    const std::size_t sr = static_cast<std::size_t>(r);
                    const double vrp = eigenvectors[sr * sn + sp];
                    const double vrq = eigenvectors[sr * sn + sq];
                    eigenvectors[sr * sn + sp] = c * vrp - s * vrq;
                    eigenvectors[sr * sn + sq] = s * vrp + c * vrq;
                }
            }
        }
        if (off_diag_max <= 1e-13) {
            break;
        }
    }

    eigenvalues.resize(sn);
    for (int i = 0; i < n; ++i) {
        const std::size_t si = static_cast<std::size_t>(i);
        eigenvalues[si] = a[si * sn + si];
    }
}

} // namespace gacha::linalg
