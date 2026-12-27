#include "spectrum.hpp"
#include "householder.hpp"
#include "linalg/structure.hpp"

#include <radix/linalg/products.hpp>
#include <numeric>

namespace radix::linalg {
namespace detail {
namespace {

bool greater(Singular a, Singular b) noexcept {
    if (!a.value || !b.value || a.exponent == b.exponent) return a.value > b.value;
    // Compare on the scale of the operand with the larger exponent.
    if (a.exponent > b.exponent) return a.value > std::scalbn(b.value, b.exponent - a.exponent);
    return std::scalbn(a.value, a.exponent - b.exponent) > b.value;
}

Matrix<double> transpose(MatrixView<double> x) {
    auto a = MatrixAccess::output<double>(x.cols(), x.rows());
    for (std::size_t i = 0; i < x.rows(); ++i)
        for (std::size_t j = 0; j < x.cols(); ++j) a(j, i) = x(i, j);
    return a;
}

// A zero column has no left singular vector. Project a well-separated
// coordinate vector onto the remaining complement, with one reorthogonalization.
void complete(Matrix<double>& u, std::size_t first) {
    if (first == u.cols()) return;
    Buffer<double> mass(u.rows());
    for (std::size_t i = 0; i < u.rows(); ++i)
        for (std::size_t j = 0; j < first; ++j) mass[i] += u(i, j) * u(i, j);
    Buffer<double> v(u.rows());
    for (std::size_t j = first; j < u.cols(); ++j) {
        std::fill(v.begin(), v.end(), 0.);
        v[std::min_element(mass.begin(), mass.end()) - mass.begin()] = 1;
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t k = 0; k < j; ++k) {
                double dot = 0;
                for (std::size_t i = 0; i < u.rows(); ++i) dot += u(i, k) * v[i];
                for (std::size_t i = 0; i < u.rows(); ++i) v[i] -= dot * u(i, k);
            }
        }
        const auto length = linalg::norm<double>(v.span());
        if (!length) throw LinAlgError("could not complete the singular vector basis");
        for (std::size_t i = 0; i < u.rows(); ++i) {
            u(i, j) = v[i] / length;
            mass[i] += u(i, j) * u(i, j);
        }
    }
}

// One-sided Jacobi. Store each column as a contiguous row and rotate the
// two columns themselves. Forming A^T A would square the condition number.
class Jacobi {
    const std::size_t n, m;
    const OrthogonalKernels& kernels;
    Matrix<double> columns, right;
    std::vector<Singular> lengths;
    std::vector<std::size_t> order;
    const bool vectors;

    double* column(std::size_t j) { return columns.data() + j * m; }

    void rescale(std::size_t j, int e) {
        auto* p = column(j);
        for (std::size_t i = 0; i < m; ++i) p[i] = std::scalbn(p[i], -e);
        lengths[j].exponent += e;
    }

    void measure(std::size_t j, double square) {
        const auto norm = square > 0x1p-400 ? std::sqrt(square) : linalg::norm<double>({column(j), m});
        lengths[j].value = norm;
        // With column scaling, a numerically dependent vector could keep
        // losing an entire significand per sweep indefinitely. A column
        // below half the smallest binary64 subnormal already has a zero
        // singular value on both supported output lattices.
        if (norm && lengths[j].exponent < -800 && lengths[j].exponent + std::ilogb(norm) < -1075) {
            std::fill_n(column(j), m, 0.);
            lengths[j] = {};
            return;
        }
        if (norm && (norm < 0x1p-200 || norm > 0x1p200)) {
            const auto e = std::ilogb(norm);
            rescale(j, e);
            lengths[j].value = std::scalbn(norm, -e);
        }
    }

    void sort() {
        std::sort(order.begin(), order.end(),
                  [&](auto i, auto j) { return greater(lengths[i], lengths[j]); });
    }

    bool rotate(std::size_t j, std::size_t k, double tolerance, bool precise) {
        if (!lengths[j].value || !lengths[k].value) return false;
        if (greater(lengths[k], lengths[j])) std::swap(j, k);
        const auto a = lengths[j], b = lengths[k];
        auto* x = column(j);
        auto* y = column(k);
        const double dot = precise ? linalg::dot<double>({x, m}, {y, m}) : kernels.inner(x, y, m);
        if (std::abs(dot) <= tolerance * (a.value * b.value)) return false;
        const auto correlation = dot / (a.value * b.value);
        const auto relative = b.value / a.value;
        const auto r = a.exponent == b.exponent ? relative : std::scalbn(relative, b.exponent - a.exponent);
        const auto delta = (1. - r) * (1. + r);
        const auto cross = 2. * r * correlation;
        const auto root = std::sqrt(delta * delta + cross * cross);
        const auto over_r = (-2. * correlation) / (delta + root);
        const auto t = over_r * r;
        const auto c = 1. / std::sqrt(1. + t * t);
        // The smaller column still needs its projection removed when r
        // itself underflows. Compute t/r directly before applying scales.
        Rotation rot{c, -t, t};
        if (a.exponent != b.exponent) {
            rot.tx = -t * r / relative;
            rot.ty = over_r * relative;
        }
        // For exactly parallel operands a rounded rotation can leave a
        // spurious column parallel to the larger one. Scaling that residual
        // back up on every sweep prevents deflation. Only discard it after
        // verifying every cross product on the two unrotated columns.
        bool parallel = false;
        if (std::abs(correlation) > 1. - 0x1p-32) {
            std::size_t pivot = 0;
            while (pivot < m && !x[pivot]) ++pivot;
            parallel = pivot < m &&
                       proportional(m, pivot, [&](auto i) { return x[i]; }, [&](auto i) { return y[i]; });
        }
        const auto [xx, yy] = kernels.rotate(x, y, m, rot);
        if (vectors) kernels.vectors(right.data() + j * n, right.data() + k * n, n, {c, -t, t});
        measure(j, xx);
        if (parallel) {
            std::fill_n(y, m, 0.);
            lengths[k] = {};
        } else
            measure(k, yy);
        return true;
    }

public:
    Jacobi(Matrix<double> input, bool need_vectors, const int* scale)
        : n(input.rows()), m(input.cols()), kernels(orthogonal_kernels(m)), columns(std::move(input)),
          right(need_vectors ? n : 0, need_vectors ? n : 0), lengths(n), order(n), vectors(need_vectors) {
        std::iota(order.begin(), order.end(), std::size_t{});
        for (std::size_t j = 0; j < n; ++j) {
            if (vectors) right(j, j) = 1;
            auto* p = column(j);
            double peak = 0;
            for (std::size_t i = 0; i < m; ++i) peak = std::max(peak, std::abs(p[i]));
            if (scale) lengths[j].exponent = scale[j];
            if (peak && (peak > 0x1p200 || peak < 0x1p-200)) rescale(j, std::ilogb(peak));
            measure(j, kernels.inner(p, p, m));
        }
        sort();
    }

    void diagonalize() {
        const double tolerance = (3. + .25 * std::sqrt(double(m))) * std::numeric_limits<double>::epsilon();
        for (unsigned sweep = 0; sweep < 64; ++sweep) {
            bool changed = false;
            for (std::size_t j = 0; j < n; ++j)
                for (std::size_t k = j + 1; k < n; ++k)
                    changed |= rotate(order[j], order[k], tolerance, sweep >= 24);
            if (!changed) return;
        }
        throw LinAlgError("Jacobi singular value decomposition did not converge");
    }

    Spectrum finish(std::size_t height, const Householder* factor) {
        for (std::size_t j = 0; j < n; ++j) measure(j, 0.);
        sort();
        Spectrum result{Matrix<double>(vectors ? height : 0, vectors ? n : 0),
                        Matrix<double>(right.rows(), right.cols()),
                        {}};
        auto& u = result.u;
        std::size_t nonzero = 0;
        result.singular.reserve(n);
        for (std::size_t j = 0; j < n; ++j) {
            const auto k = order[j];
            result.singular.push_back(lengths[k]);
            if (!vectors) continue;
            std::copy_n(right.data() + k * n, n, result.vt.data() + j * n);
            if (!lengths[k].value) continue;
            ++nonzero;
            for (std::size_t i = 0; i < m; ++i) u(i, j) = column(k)[i] / lengths[k].value;
        }
        if (vectors && factor) factor->apply(u);
        if (vectors) complete(u, nonzero);
        return result;
    }
};

} // namespace

std::size_t Spectrum::rank(double rcond) const noexcept {
    if (singular.empty() || !singular.front().value || rcond >= 1) return 0;
    int exponent = 0;
    const auto mantissa = std::frexp(rcond, &exponent);
    const auto top = singular.front();
    const Singular threshold{top.value * mantissa, top.exponent + exponent};
    std::size_t count = 0;
    while (count < singular.size() && greater(singular[count], threshold)) ++count;
    return count;
}

template <Real T> Spectrum decompose(MatrixView<T> a, bool vectors, SolveRequest* solve) {
    const bool wide = a.rows() < a.cols();
    const auto m = std::max(a.rows(), a.cols()), n = std::min(a.rows(), a.cols());
    std::optional<Householder> factor;
    Matrix<double> columns(0, 0);
    if (m >= 32 && n > 2 && m / n >= 2) {
        auto full = copy_finite(a);
        factor.emplace(wide ? transpose(full.view()) : std::move(full));
        columns = Matrix<double>(n, n);
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t i = 0; i <= j; ++i) columns(j, i) = factor->packed(i, j);
    } else if (wide)
        columns = copy_finite(a);
    else {
        columns = MatrixAccess::output<double>(n, m);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j) columns(j, i) = finite_entry(a(i, j));
    }
    const auto* qr = factor ? &*factor : nullptr;
    auto result = [&] {
        if (n == 2) {
            auto f = two_columns(columns.view(), vectors);
            if (greater(f.singular[1], f.singular[0])) f.singular[1] = f.singular[0];
            if (vectors && m > 2 && f.singular[0].value && !f.singular[1].value) complete(f.u, 1);
            return f;
        }
        if (n >= 12) {
            if (auto fast = bidiagonal(columns.view(), m, qr, vectors, solve)) return std::move(*fast);
        }
        Jacobi jacobi(std::move(columns), vectors, qr ? qr->scale.data() : nullptr);
        jacobi.diagonalize();
        return jacobi.finish(m, qr);
    }();
    if (vectors && wide && !(solve && solve->x)) {
        auto vt = transpose(result.u.view());
        result.u = transpose(result.vt.view());
        result.vt = std::move(vt);
    }
    return result;
}

template Spectrum decompose(MatrixView<float>, bool, SolveRequest*);
template Spectrum decompose(MatrixView<double>, bool, SolveRequest*);

} // namespace detail

template <Real T> SVDResult<T> svd(MatrixView<T> a) {
    auto result = detail::decompose(a, true);
    return {detail::cast_result<T>(std::move(result.u)), result.template values<T>(),
            detail::cast_result<T>(std::move(result.vt))};
}

template <Real T> Buffer<T> svdvals(MatrixView<T> a) {
    return detail::decompose(a, false).template values<T>();
}

template <Real T> std::size_t matrix_rank(MatrixView<T> a, std::optional<double> rcond) {
    const auto threshold = detail::cutoff(a, rcond);
    return detail::decompose(a, false).rank(threshold);
}

#define RADIX_SVD(T)                                                                                         \
    template SVDResult<T> svd(MatrixView<T>);                                                                \
    template Buffer<T> svdvals(MatrixView<T>);                                                               \
    template std::size_t matrix_rank(MatrixView<T>, std::optional<double>)
RADIX_SVD(float);
RADIX_SVD(double);
#undef RADIX_SVD
} // namespace radix::linalg
