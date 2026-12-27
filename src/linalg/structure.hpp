#pragma once

#include "core/numeric/exact.hpp"
#include <radix/core/matrix.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace radix::linalg::detail {

using Indices = std::vector<std::size_t>;
using Components = std::vector<Indices>;

// Connected components of the symmetric sparsity pattern give an exact
// block diagonalization by simultaneous row and column permutation.
// Preserve index order for the lower triangular Cholesky factor.
template <Real T> Components small_components(MatrixView<T> a, std::size_t limit) {
    const auto n = a.rows();
    std::vector<bool> seen(n);
    Components groups;
    for (std::size_t start = 0; start < n; ++start) {
        if (seen[start]) continue;
        auto& group = groups.emplace_back();
        group.push_back(start);
        seen[start] = true;
        for (std::size_t k = 0; k < group.size(); ++k) {
            const auto i = group[k];
            for (std::size_t j = 0; j < n; ++j) {
                if (seen[j] || (a(i, j) == 0 && a(j, i) == 0)) continue;
                if (group.size() == limit) return {};
                group.push_back(j);
                seen[j] = true;
            }
        }
        std::sort(group.begin(), group.end());
    }
    return groups;
}

template <Real T> Matrix<T> principal_block(MatrixView<T> a, const Indices& group) {
    Matrix<T> block(group.size(), group.size());
    for (std::size_t i = 0; i < group.size(); ++i)
        for (std::size_t j = 0; j < group.size(); ++j) block(i, j) = a(group[i], group[j]);
    return block;
}

// Test proportionality on the input lattice, including when a product
// would round to zero or overflow. The pivot of the first vector is nonzero.
template <class X, class Y> bool proportional(std::size_t n, std::size_t pivot, const X& a, const Y& b) {
    const auto x = a(pivot), y = b(pivot);
    if (!y) return false;
    for (std::size_t j = 0; j < n; ++j) {
        const auto u = a(j), v = b(j);
        if ((x == y && u == v) || (u == x && v == y)) continue;
        if ((u == 0) != (v == 0)) return false;
        numeric::ExactSum<double> difference;
        difference.product(u, y);
        difference.product(-v, x);
        if (difference.finite_sign()) return false;
    }
    return true;
}

// Never use a pivot tolerance to declare singularity. A proportional
// pair has the same first position of maximal magnitude. Verify every
// cross product without intermediate overflow or underflow.
inline bool proportional_pair(MatrixView<double> a, bool transpose) {
    const auto n = a.rows();
    Indices head(n, n), next(n);
    auto value = [&](std::size_t i, std::size_t j) { return transpose ? a(j, i) : a(i, j); };
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t pivot = 0;
        for (std::size_t j = 1; j < n; ++j)
            if (std::abs(value(i, j)) > std::abs(value(i, pivot))) pivot = j;
        const auto x = value(i, pivot);
        if (!x) return true;
        for (auto p = head[pivot]; p < n; p = next[p]) {
            if (proportional(
                    n, pivot, [&](auto j) { return value(i, j); }, [&](auto j) { return value(p, j); }))
                return true;
        }
        next[i] = head[pivot];
        head[pivot] = i;
    }
    return false;
}

// A nonpositive principal minor rules out positive definiteness even
// when a rounded square root has left a small positive diagonal.
template <Real T> bool positive_pairs(MatrixView<T> a) {
    for (std::size_t i = 0; i < a.rows(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            if (!a(i, j)) continue;
            numeric::ExactSum<T> minor;
            minor.product(a(i, i), a(j, j));
            minor.product(-a(i, j), a(i, j));
            if (minor.finite_sign() <= 0) return false;
        }
    }
    return true;
}

} // namespace radix::linalg::detail
