#include "householder.hpp"
#include "tridiagonal.hpp"
#include "linalg/structure.hpp"

#include <algorithm>
#include <numeric>

namespace radix::linalg {
namespace {
using namespace detail;

// Store transposed vectors until the final permutation. Adjacent
// Givens rotations then work on pairs of contiguous rows.
struct Eigenbasis {
    Buffer<double> values;
    Matrix<double> rows;

    Eigenbasis(std::size_t n, bool vectors) : values(n), rows(vectors ? n : 0, vectors ? n : 0) {
        if (vectors)
            for (std::size_t i = 0; i < n; ++i) rows(i, i) = 1.;
    }
};

double check_symmetry(MatrixView<double> a) {
    double peak = 0.;
    for (std::size_t i = 0; i < a.rows(); ++i) {
        peak = std::max(peak, std::abs(a(i, i)));
        for (std::size_t j = 0; j < i; ++j) {
            if (a(i, j) != a(j, i)) throw LinAlgError("expected a symmetric matrix");
            peak = std::max(peak, std::abs(a(i, j)));
        }
    }
    return peak;
}

// In a connected rank-one block the trace is the only nonzero root.
// Check proportionality on the input lattice before changing its scale.
// One reflector completes the normalized pivot row to a full basis.
bool rank_one(MatrixView<double> a, Eigenbasis& result) {
    const auto n = a.rows();
    std::size_t pivot = 0;
    for (std::size_t i = 1; i < n; ++i)
        if (std::abs(a(i, i)) > std::abs(a(pivot, pivot))) pivot = i;
    if (!a(pivot, pivot)) return false;
    const auto row = a.row(pivot);
    for (std::size_t i = 0; i < n; ++i) {
        if (i == pivot) continue;
        if (!proportional(n, pivot, [&](auto j) { return row[j]; }, [&](auto j) { return a(i, j); }))
            return false;
    }
    numeric::ExactSum<double> trace;
    for (std::size_t i = 0; i < n; ++i) trace.product(a(i, i), 1.);
    result.values[0] = trace.rounded();
    if (result.rows.rows()) {
        Buffer<double> v(n);
        const int scale = std::ilogb(std::abs(row[pivot]));
        for (std::size_t i = 0; i < n; ++i) v[i] = std::scalbn(row[i], -scale);
        double beta{};
        const auto tau = make_reflector(v.span(), beta);
        for (std::size_t i = 0; i < n; ++i) {
            const auto t = tau * v[i];
            for (std::size_t j = 0; j < n; ++j) result.rows(i, j) -= t * v[j];
        }
    }
    return true;
}

void solve_block(Matrix<double>& a, Eigenbasis& result, double peak) {
    const auto n = a.rows();
    auto& d = result.values;
    auto& rows = result.rows;
    const bool vectors = rows.rows() != 0;
    if (n == 1) {
        d[0] = a(0, 0);
        return;
    }
    if (n == 2) {
        d[0] = a(0, 0);
        d[1] = a(1, 1);
        Givens pair;
        diagonalize_pair(d[0], a(1, 0), d[1], pair);
        if (vectors) {
            rows(0, 0) = rows(1, 1) = pair.c;
            rows(0, 1) = pair.s;
            rows(1, 0) = -pair.s;
        }
        return;
    }

    if (rank_one(a.view(), result)) return;
    const auto& kernels = orthogonal_kernels(n);
    const auto scale = peak && (peak < 0x1p-400 || peak > 0x1p400) ? std::ilogb(peak) : 0;
    if (scale)
        for (auto& t : a.span()) t = std::scalbn(t, -scale);

    Buffer<double> e(n - 1), tau(n - 2), w(n);
    // The lower triangle holds the trailing symmetric matrix. The
    // eliminated upper rows store reflectors for the eigenvectors.
    for (std::size_t k = 0; k + 2 < n; ++k) {
        const auto m = n - k - 1;
        d[k] = a(k, k);
        auto v = std::span{&a(k, k + 1), m};
        for (std::size_t i = 0; i < m; ++i) v[i] = a(k + 1 + i, k);
        tau[k] = make_reflector(v, e[k]);
        if (!tau[k]) continue;
        auto* trailing = &a(k + 1, k + 1);
        // H A H = A - v w^T - w v^T for
        // w = tau (A v - (tau/2) (v^T A v) v).
        kernels.symmetric_product(trailing, n, v, w.data());
        const auto gamma = .5 * tau[k] * kernels.inner(v.data(), w.data(), m);
        for (std::size_t i = 0; i < m; ++i) w[i] = tau[k] * (w[i] - gamma * v[i]);
        kernels.symmetric_update(trailing, n, v, w.data());
    }
    d[n - 2] = a(n - 2, n - 2);
    d[n - 1] = a(n - 1, n - 1);
    e[n - 2] = a(n - 1, n - 2);
    if (vectors) {
        for (auto k = n - 2; k-- > 0;) {
            if (!tau[k]) continue;
            const auto m = n - k - 1;
            kernels.reflect_right(&rows(k + 1, k + 1), m, n, {&a(k, k + 1), m}, tau[k]);
        }
    }
    diagonalize(d.span(), e.span(), rows, kernels);
    if (scale)
        for (auto& v : d) v = std::scalbn(v, scale);
}

template <Real T> EigenResult<T> symmetric(MatrixView<T> input, bool vectors) {
    auto a = square_copy(input);
    const auto n = a.rows();
    Eigenbasis answer(n, vectors);
    const auto peak = check_symmetry(a.view());
    if (diagonal(a.view())) {
        for (std::size_t i = 0; i < n; ++i) answer.values[i] = a(i, i);
    } else {
        // A nonzero first row connects all indices. Otherwise check for
        // independent principal blocks before choosing a scaling exponent.
        const auto row = a.view().row(0);
        Components groups;
        if (std::find(row.begin() + 1, row.end(), 0.) != row.end()) groups = small_components(a.view(), n);
        if (groups.size() < 2)
            solve_block(a, answer, peak);
        else
            for (const auto& group : groups) {
                if (group.size() == 1) {
                    answer.values[group[0]] = a(group[0], group[0]);
                    continue;
                }
                auto block = principal_block(a.view(), group);
                Eigenbasis local(group.size(), vectors);
                solve_block(block, local, check_symmetry(block.view()));
                for (std::size_t j = 0; j < group.size(); ++j) {
                    answer.values[group[j]] = local.values[j];
                    if (vectors)
                        for (std::size_t k = 0; k < group.size(); ++k)
                            answer.rows(group[j], group[k]) = local.rows(j, k);
                }
            }
    }
    Indices order(n);
    std::iota(order.begin(), order.end(), std::size_t{});
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t i, std::size_t j) { return answer.values[i] < answer.values[j]; });
    Buffer<T> values(n);
    auto q = MatrixAccess::output<T>(vectors ? n : 0, vectors ? n : 0);
    for (std::size_t j = 0; j < n; ++j) {
        const auto old = order[j];
        values[j] = static_cast<T>(answer.values[old]);
        if (vectors)
            for (std::size_t i = 0; i < n; ++i) q(i, j) = static_cast<T>(answer.rows(old, i));
    }
    return {std::move(values), std::move(q)};
}

} // namespace

template <Real T> EigenResult<T> eigh(MatrixView<T> a) {
    return symmetric(a, true);
}
template <Real T> Buffer<T> eigvalsh(MatrixView<T> a) {
    return symmetric(a, false).values;
}

template EigenResult<float> eigh(MatrixView<float>);
template EigenResult<double> eigh(MatrixView<double>);
template Buffer<float> eigvalsh(MatrixView<float>);
template Buffer<double> eigvalsh(MatrixView<double>);
} // namespace radix::linalg
