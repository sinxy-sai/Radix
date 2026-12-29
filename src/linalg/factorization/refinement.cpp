#include "refinement.hpp"
#include "residual.hpp"
#include <radix/core/execution.hpp>
#include <radix/core/traits.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace radix::linalg::detail::refinement {

Layout layout([[maybe_unused]] std::size_t cols) {
#ifdef RADIX_HAS_AVX512
    if (cols >= 8 && backend::use_avx512()) return {8, correct512};
#endif
#ifdef RADIX_HAS_FMA
    if (cols >= 4 && backend::use_fma()) return {4, correct256};
#endif
    return {1, nullptr};
}

// For B >= 4*max_ij sum_k |A_ik X_kj|, successive biased partial sums
// differ by less than a factor of two. Each recovered low word
// is rounded once, then follows at most one panel of additions
// and one addition per panel. The absolute term covers underflow.
// The caller adds 2^-50 times the norm for the final subtraction.
double shifted_residuals(Layout path, const Correction& work) {
    const auto n = work.a.rows(), cols = work.x.cols();
    const auto [width, kernel] = path;
    const auto workers = n * n > 65536 ? cols : cols / (65536 / (n * n));
    std::size_t panels = 0, covered = 0;
#ifdef RADIX_HAS_AVX512
    // Keep enough independent jobs to occupy the team. A short tail
    // uses ordinary vectors, without repeating a whole 32-column panel.
    if (width == 8 && cols >= wide_residual &&
        cols / wide_residual >= std::min(workers, execution::thread_limit())) {
        panels = cols / wide_residual;
        covered = panels * wide_residual;
    }
#endif
    const auto groups = panels + (cols - covered) / width;
    execution::parallel_for(groups, workers, [&](std::size_t j) {
#ifdef RADIX_HAS_AVX512
        if (j < panels) return correct_wide512(work, j * wide_residual);
#endif
        kernel(work, covered + (j - panels) * width);
    });
    // Overlap the last block only after the other writes have finished.
    if (cols % width) kernel(work, cols - width);
    constexpr auto block = residual_panel;
    const auto depth = std::min(n, block) + (n + block - 1) / block + 2;
    return n * depth * 0x1p-104 * work.bias + 0x1p-1000;
}

// The infinity norm is evaluated separately for each right-hand side.
// A difficult column must not prevent an improvement in another column.
bool residuals(MatrixView<double> a, MatrixView<double> rhs, MatrixView<double> x, Matrix<double>& r,
               Buffer<double>& norms, double* loss) {
    const auto n = a.rows(), cols = x.cols();
    const bool simd = backend::use_fma();
    const auto workers = n * n > 65536 ? cols : cols / (65536 / (n * n));
    const auto [width, kernel] = layout(cols);
    const auto groups = kernel ? cols / width : 0;
    // Every nonzero operand >= 2^-480 is a multiple of 2^-532,
    // so its product with another such operand is on the double grid.
    // Test this once, not for each dot product. Short RHS panels cannot
    // amortize a separate pass over the entire coefficient matrix.
    const auto on_grid = [](MatrixView<double> m) {
        for (const auto v : m.storage()) {
            constexpr auto threshold = std::bit_cast<std::uint64_t>(0x1p-480);
            if (radix::detail::magnitude_bits(v) - 1 < threshold - 1) return false;
        }
        return true;
    };
    const auto exact = groups && cols >= 16 && on_grid(a) && on_grid(x);
    const Correction work{a, x, rhs, r.data(), norms.data(), 0., loss, exact};
    execution::parallel_for(groups + cols - groups * width, workers, [&](std::size_t task) {
        if (task < groups) return kernel(work, task * width);
        const auto j = groups * width + (task - groups);
        Buffer<double> packed;
        VectorView<double> column = x.storage();
        if (cols != 1) {
            packed = memory::detail::BufferAccess::output<double>(n);
            for (std::size_t i = 0; i < n; ++i) packed[i] = x(i, j);
            column = packed.span();
        }
        double peak = 0, discarded = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto v = residual<true>(rhs(i, j), a.row(i), column, simd, &discarded);
            r(i, j) = v;
            peak = radix::detail::is_finite(v) ? std::max(peak, std::abs(v))
                                               : std::numeric_limits<double>::infinity();
        }
        norms[j] = peak;
        if (loss) loss[j] = discarded;
    });
    return std::any_of(norms.begin(), norms.begin() + cols, [](double norm) { return norm > 0; });
}

double row_norm(MatrixView<double> a) {
    double peak = 0;
    for (std::size_t i = 0; i < a.rows(); ++i) {
        double s = 0;
        for (double x : a.row(i)) s += std::abs(x);
        if (!std::isfinite(s)) return std::numeric_limits<double>::infinity();
        peak = std::max(peak, s);
    }
    return peak;
}

Matrix<double> gather(MatrixView<double> a, VectorView<std::size_t> active) {
    auto r = MatrixAccess::output<double>(a.rows(), active.size());
    for (std::size_t i = 0; i < a.rows(); ++i)
        for (std::size_t k = 0; k < active.size(); ++k) r(i, k) = a(i, active[k]);
    return r;
}

namespace {
struct Selection {
    std::vector<std::size_t> active;
    std::vector<unsigned char> closer, certified;

    bool merge(Matrix<double>& x, Matrix<double>& candidate, MatrixView<double> step) {
        bool complete = true;
        for (std::size_t j = 0; j < active.size(); ++j) {
            const auto col = active[j];
            for (std::size_t i = 0; i < x.rows(); ++i) {
                const auto k = i * x.cols() + col;
                if (!certified.empty() && certified[k]) continue;
                if (!radix::detail::is_finite(step(i, j))) {
                    complete = false;
                    continue;
                }
                if (certified.empty()) certified.resize(x.span().size());
                certified[k] = 1;
                x(i, col) = candidate(i, j) = step(i, j);
            }
        }
        return complete;
    }

    void select(MatrixView<double> a, Matrix<double>& x, Matrix<double>& correction, Matrix<double>& residual,
                Buffer<double>& norms, Bounds b, VectorView<double> loss) {
        const auto n = x.rows(), cols = x.cols();
        const auto checks = check_correction(a, x.view(), correction, residual);
        closer.resize(cols);
        for (std::size_t j = 0; j < cols; ++j) {
            const auto& check = checks[j];
            const double relative = norms[j] * 0x1p-32;
            const double absolute = loss[j] + 0x1p-51 * norms[j] + 0x1p-1000;
            const auto radius = check.radius(b, norms[j], n, std::min(relative, absolute));
            if (radius < check.gap) {
                for (std::size_t i = 0; i < n; ++i) x(i, j) = correction(i, j);
                norms[j] = 0;
                continue;
            }
            if (!radix::detail::is_finite(radius)) continue;
            // A smaller residual can correspond to a less accurate solution.
            // For an unresolved column compare the upper bound radius +
            // rounding to the old lower bound ||w|| - radius. Keep the
            // original conservative test and re-evaluate before accepting.
            const auto conservative = check.radius(b, norms[j], n, relative);
            closer[j] = conservative + check.rounding < check.correction / 16;
            // A single zero or tiny component must not block correct
            // rounding elsewhere. The first candidate already contains
            // these values. Only a second correction might replace them.
            for (std::size_t i = 0; i < n; ++i) {
                if (radius < residual(i, j)) {
                    if (certified.empty()) certified.resize(x.span().size());
                    certified[i * cols + j] = 1;
                    x(i, j) = correction(i, j);
                }
            }
        }
        active = active_columns(cols, [&](std::size_t j) { return norms[j] != 0; });
        for (std::size_t k = 0; k < active.size(); ++k) norms[k] = norms[active[k]];
    }
};

} // namespace

void refine_columns(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x,
                    const Substitution& system, bool inverse, std::optional<Bounds> verified,
                    std::optional<Residual> initial, VectorView<unsigned char> pending) {
    const auto n = a.rows(), cols = x.cols();
    if (!initial) {
        initial.emplace(n, cols);
        if (!residuals(a, rhs, x.view(), initial->values, initial->norms, initial->loss.data())) return;
    }
    auto& [r, norms, next] = *initial;
    // SIMD prefix padding is already certified. Do not start an
    // additional exact residual on behalf of those columns.
    if (!pending.empty())
        for (std::size_t j = 0; j < cols; ++j)
            if (!pending[j]) norms[j] = 0;
    auto candidate = system.apply(r.view());
    Selection selection;
    const auto& active = selection.active;
    Matrix<double> selected_rhs(0, 0);
    if (const auto b = verified ? verified : bounds(a, x.view(), norms.span(), inverse, system.permutation)) {
        selection.select(a, x, candidate, r, norms, *b, next.span());
        if (active.empty()) return;
        if (active.size() < cols) {
            candidate = gather(candidate.view(), active);
            selected_rhs = gather(rhs, active);
            rhs = selected_rhs.view();
            r = MatrixAccess::output<double>(n, active.size());
        }
        if (n <= 128) {
            const auto step =
                certified_step(a, rhs, candidate.view(), system, b->inverse, inverse, norms.span());
            if (selection.merge(x, candidate, step.view())) return;
        }
    } else {
        bool changed = false;
        for (std::size_t k = 0; k < x.span().size(); ++k) {
            auto& value = candidate.data()[k];
            value += x.data()[k];
            changed |= value != x.data()[k];
        }
        if (!changed) return;
    }
    const auto count = candidate.cols();
    auto target = [&](std::size_t j) { return count == cols ? j : active[j]; };
    for (unsigned pass = 0; pass < 2; ++pass) {
        residuals(a, rhs, candidate.view(), r, next);
        bool improved = false;
        for (std::size_t j = 0; j < count; ++j) {
            if (next[j] < norms[j] * (1 - 0x1p-31)) {
                const auto col = target(j);
                for (std::size_t i = 0; i < n; ++i)
                    if (!pass || selection.certified.empty() || !selection.certified[i * cols + col])
                        x(i, col) = candidate(i, j);
                norms[j] = next[j];
                improved |= next[j] != 0;
            } else if (!pass) {
                if (!selection.closer.empty() && selection.closer[target(j)] &&
                    radix::detail::is_finite(next[j])) {
                    for (std::size_t i = 0; i < n; ++i) x(i, target(j)) = candidate(i, j);
                }
                for (std::size_t i = 0; i < n; ++i) r(i, j) = 0;
            }
        }
        if (pass || !improved) return;
        candidate = system.apply(r.view());
        bool changed = false;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < count; ++j) {
                const auto current = x(i, target(j));
                candidate(i, j) += current;
                changed |= candidate(i, j) != current;
            }
        }
        if (!changed) return;
    }
}

// The finite entries in change are already certified. Recompute
// only columns with unresolved entries, preserving each column's SIMD
// or scalar accumulation order. A biased residual cannot be reused.
void finish_columns(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x,
                    const Substitution& system, bool inverse, Bounds b, Matrix<double>&& change,
                    VectorView<unsigned char> pending, std::optional<Residual> measured) {
    const auto n = x.rows(), cols = x.cols();
    if (std::find(pending.begin(), pending.end(), 1) != pending.end()) {
        const auto indices = active_columns(cols, [&](std::size_t j) { return pending[j] != 0; });
        if (indices.size() == cols) {
            refine_columns(a, rhs, x, system, inverse, b, std::move(measured), pending);
            for (std::size_t k = 0; k < x.span().size(); ++k)
                if (radix::detail::is_finite(change.data()[k])) x.data()[k] = change.data()[k];
            return;
        }
        auto partial = gather(x.view(), indices);
        const auto sub_rhs = gather(rhs, indices);
        if (measured) measured->select(indices);
        std::vector<unsigned char> needed;
        for (auto j : indices) needed.push_back(pending[j]);
        refine_columns(a, sub_rhs.view(), partial, system, inverse, b, std::move(measured), needed);
        for (std::size_t k = 0; k < indices.size(); ++k) {
            const auto j = indices[k];
            for (std::size_t i = 0; i < n; ++i)
                if (!radix::detail::is_finite(change(i, j))) change(i, j) = partial(i, k);
        }
    }
    x = std::move(change);
}

} // namespace radix::linalg::detail::refinement

namespace radix::linalg::detail {

void refine_standard(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x,
                     const Substitution& system, bool inverse) {
    if (a.rows() <= 1 || !x.cols()) return;
    if (inverse ? refinement::certify_inverse(a, rhs, x, system)
                : refinement::certify_solve(a, rhs, x, system))
        return;
    refinement::refine_columns(a, rhs, x, system, inverse);
}

} // namespace radix::linalg::detail
