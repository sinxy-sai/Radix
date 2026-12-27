#include "householder.hpp"
#include "spectrum.hpp"

#include <numeric>

namespace radix::linalg::detail {
namespace {

// Apply the projections in sweep order and retain only the rotations
// needed for the reverse substitution. Work on a copy so a failed
// bidiagonalization can retry Jacobi on the original inputs.
struct Direct {
    SolveRequest& task;
    Matrix<double> b;
    const OrthogonalKernels& kernels;
    struct Interval {
        std::size_t first, count;
    };
    std::vector<Interval> intervals;
    std::vector<Givens> inverse;

    Direct(SolveRequest& request, std::size_t n)
        : task(request), b(task.rhs), kernels(orthogonal_kernels(b.cols())) {
        inverse.reserve(2 * n * n);
        intervals.reserve(4 * n);
    }

    bool sweep(std::size_t p, std::size_t count, const Givens* left, const Givens* right) {
        constexpr std::size_t limit = (16u << 20) / sizeof(Givens);
        if (inverse.size() + count > limit) return false;
        if (task.wide) std::swap(left, right);
        kernels.sweep(&b(p, 0), b.cols(), {left, count});
        intervals.push_back({p, count});
        inverse.insert(inverse.end(), right, right + count);
        return true;
    }

    void reverse(Matrix<double>& x) const {
        auto end = inverse.size();
        for (auto i = intervals.size(); i--;) {
            const auto [first, count] = intervals[i];
            for (auto j = first + count; j-- > first;) {
                const auto [c, s] = inverse[--end];
                for (std::size_t k = 0; k < x.cols(); ++k) {
                    const auto a = x(j, k), y = x(j + 1, k);
                    x(j, k) = c * a - s * y;
                    x(j + 1, k) = s * a + c * y;
                }
            }
        }
    }
};

// Householder reduction to upper bidiagonal form. Lower and upper
// triangles retain the left and right reflectors, with no dense factors
// formed until the caller actually requests singular vectors.
struct Bidiagonal {
    const std::size_t m, n;
    const OrthogonalKernels& kernels;
    Matrix<double> packed;
    Buffer<double> d, e, left, right, work;
    const bool vectors;
    Matrix<double> ut, vt;
    std::vector<Givens> lsteps, rsteps;
    std::optional<Direct> direct;
    double floor{};

    Bidiagonal(MatrixView<double> columns, bool need_vectors, SolveRequest* request)
        : m(columns.cols()), n(columns.rows()), kernels(orthogonal_kernels(n)),
          packed(MatrixAccess::output<double>(m, n)), d(n), e(n), left(n), right(n), work(m),
          vectors(need_vectors && !request), ut(vectors ? n : 0, vectors ? n : 0),
          vt(vectors ? n : 0, vectors ? n : 0), lsteps(need_vectors ? n : 0), rsteps(need_vectors ? n : 0) {
        if (request) direct.emplace(*request, n);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j) packed(i, j) = columns(j, i);
        if (vectors)
            for (std::size_t j = 0; j < n; ++j) ut(j, j) = vt(j, j) = 1;
    }

    bool reduce(double peak) {
        floor = peak * 0x1p-34;
        for (std::size_t j = 0; j < n; ++j) {
            auto v = work.span().first(m - j);
            for (std::size_t i = j; i < m; ++i) v[i - j] = packed(i, j);
            left[j] = make_reflector(v, d[j]);
            if (std::abs(d[j]) <= floor) return false;
            if (left[j]) {
                for (std::size_t i = j + 1; i < m; ++i) packed(i, j) = v[i - j];
                if (j + 1 < n) kernels.reflect(&packed(j, j + 1), n - j - 1, n, v, left[j]);
            }
            if (j + 1 == n) break;
            auto w = packed.span().subspan(j * n + j + 1, n - j - 1);
            right[j] = make_reflector(w, e[j]);
            if (right[j]) kernels.reflect_right(&packed(j + 1, j + 1), m - j - 1, n, w, right[j]);
        }
        return true;
    }

    // Wilkinson shift from the trailing 2-by-2 principal minor of B^T B.
    // The input range test keeps the squares of these products normal.
    double shift(std::size_t p, std::size_t q) const {
        const double x = d[q - 1], y = e[q - 1], z = d[q], w = q - 1 > p ? e[q - 2] : 0.;
        const double a = x * x + w * w, b = x * y, c = y * y + z * z, delta = .5 * (a - c);
        const auto h = std::sqrt(delta * delta + b * b);
        if (!b) return c;
        return std::max(0., c - b * (b / (delta + std::copysign(h, delta))));
    }

    bool chase(std::size_t p, std::size_t q) {
        double x = d[p] * d[p] - shift(p, q), z = d[p] * e[p];
        for (auto j = p; j < q; ++j) {
            // Rotate adjacent columns, eliminating a second superdiagonal.
            const auto r = std::sqrt(x * x + z * z);
            if (!(r > 0.)) return false;
            const auto c = x / r, s = z / r;
            if (j > p) e[j - 1] = r;
            const auto a = c * d[j] + s * e[j], b = c * e[j] - s * d[j];
            const auto below = s * d[j + 1], diag = c * d[j + 1];
            // Rotate adjacent rows to remove the new subdiagonal. Only
            // the next second superdiagonal (z) can now be nonzero.
            const auto norm = std::sqrt(a * a + below * below);
            if (!(norm > floor)) return false;
            const auto u = a / norm, v = below / norm;
            d[j] = norm;
            e[j] = u * b + v * diag;
            d[j + 1] = u * diag - v * b;
            x = e[j];
            z = v * e[j + 1];
            e[j + 1] *= u;
            if (vectors || direct) {
                rsteps[j - p] = {c, s};
                lsteps[j - p] = {u, v};
            }
        }
        if (direct) return direct->sweep(p, q - p, lsteps.data(), rsteps.data());
        if (vectors) {
            kernels.sweep(ut.data() + p * n, n, {lsteps.data(), q - p});
            kernels.sweep(vt.data() + p * n, n, {rsteps.data(), q - p});
        }
        return true;
    }

    bool diagonalize() {
        constexpr double eps = std::numeric_limits<double>::epsilon();
        std::size_t q = n - 1, iterations = 0;
        while (q) {
            auto p = q;
            while (p && std::abs(e[p - 1]) > eps * (std::abs(d[p]) + std::abs(d[p - 1]))) --p;
            if (p) e[p - 1] = 0;
            if (p == q) {
                --q;
                continue;
            }
            if (++iterations > 20 * n || !chase(p, q)) return false;
        }
        for (double x : d)
            if (!(std::abs(x) > floor)) return false;
        return true;
    }

    void reflect_columns(Matrix<double>& x, bool from_right, bool forward) {
        const auto reflect = orthogonal_kernels(x.cols()).reflect;
        for (std::size_t k = 0; k < n; ++k) {
            const auto j = forward ? k : n - 1 - k;
            if (from_right && right[j]) {
                const auto w = packed.span().subspan(j * n + j + 1, n - j - 1);
                reflect(&x(j + 1, 0), x.cols(), x.cols(), w, right[j]);
            } else if (!from_right && left[j]) {
                auto v = work.span().first(m - j);
                v[0] = 1;
                for (std::size_t i = j + 1; i < m; ++i) v[i - j] = packed(i, j);
                reflect(&x(j, 0), x.cols(), x.cols(), v, left[j]);
            }
        }
    }

    void project(const Householder* factor) {
        if (!direct) return;
        const bool wide = direct->task.wide;
        if (factor && !wide) factor->apply(direct->b, Householder::Action::transpose);
        reflect_columns(direct->b, wide, true);
    }

    void solve(std::size_t height, const Householder* factor, const Spectrum& f,
               const std::vector<std::size_t>& order) {
        const auto& b = direct->b;
        auto& task = direct->task;
        auto& x = task.x.emplace(task.wide ? height : n, b.cols());
        const auto k = f.rank(task.cutoff);
        for (std::size_t j = 0; j < k; ++j) {
            const auto i = order[j];
            for (std::size_t t = 0; t < b.cols(); ++t) x(i, t) = b(i, t) / d[i];
        }
        direct->reverse(x);
        reflect_columns(x, !task.wide, false);
        if (factor && task.wide) factor->apply(x);
    }

    Spectrum finish(std::size_t height, const Householder* factor) {
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), std::size_t{});
        std::sort(order.begin(), order.end(),
                  [&](auto i, auto j) { return std::abs(d[i]) > std::abs(d[j]); });
        Spectrum result{
            Matrix<double>(vectors ? height : 0, vectors ? n : 0), Matrix<double>(vt.rows(), vt.cols()), {}};
        result.singular.reserve(n);
        for (std::size_t j = 0; j < n; ++j) {
            const auto k = order[j];
            result.singular.push_back({std::abs(d[k]), 0});
            if (!vectors) continue;
            for (std::size_t i = 0; i < n; ++i) {
                result.u(i, j) = d[k] < 0 ? -ut(k, i) : ut(k, i);
                result.vt(j, i) = vt(k, i);
            }
        }
        if (direct) solve(height, factor, result, order);
        if (!vectors) return result;
        reflect_columns(result.u, false, false);
        for (auto j = n; j--;) {
            if (right[j]) {
                const auto w = packed.span().subspan(j * n + j + 1, n - j - 1);
                kernels.reflect_right(&result.vt(0, j + 1), n, n, w, right[j]);
            }
        }
        if (factor) factor->apply(result.u);
        return result;
    }
};

} // namespace

std::optional<Spectrum> bidiagonal(MatrixView<double> columns, std::size_t height, const Householder* factor,
                                   bool vectors, SolveRequest* solve) {
    // Keep the scaled Jacobi path for widely separated column magnitudes
    // and for spectra too close to zero for a reliable relative error.
    if (factor)
        for (int s : factor->scale)
            if (s) return {};
    double peak = 0, smallest = std::numeric_limits<double>::max();
    for (std::size_t i = 0; i < columns.rows(); ++i) {
        double local = 0;
        for (double x : columns.row(i)) local = std::max(local, std::abs(x));
        peak = std::max(peak, local);
        smallest = std::min(smallest, local);
    }
    if (peak < 0x1p-140 || peak > 0x1p140 || smallest < peak * 0x1p-26) return {};
    if (!vectors || (solve && (columns.rows() > 512 || solve->rhs.cols() > 16))) solve = nullptr;
    Bidiagonal b(columns, vectors, solve);
    if (!b.reduce(peak)) return {};
    b.project(factor);
    if (!b.diagonalize()) return {};
    return b.finish(height, factor);
}

} // namespace radix::linalg::detail
