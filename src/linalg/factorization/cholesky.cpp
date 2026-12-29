#include "linalg/matrix_ops.hpp"
#include "exact_factor.hpp"
#include "kernels/cholesky.hpp"
#include "residual.hpp"
#include "linalg/structure.hpp"

namespace radix::linalg {

template <Real T> Matrix<T> cholesky(MatrixView<T> a) {
    auto result = detail::square_copy(a);
    const auto n = a.rows();
    const auto simd = backend::use_fma();
    const auto l = result.view();
    const auto [peak, is_diagonal] = detail::check_symmetry(l, "Cholesky requires a symmetric matrix");
    for (std::size_t i = 0; i < n; ++i)
        if (!(l(i, i) > 0)) throw LinAlgError("matrix is not positive definite");
    if (is_diagonal) {
        for (std::size_t i = 0; i < n; ++i) result(i, i) = std::sqrt(l(i, i));
        return detail::cast_result<T>(std::move(result));
    }

    std::size_t first = 0;
#ifdef RADIX_HAS_FMA
    if (simd && n >= 8 && n <= (1u << 20) && peak >= 0x1p-800 && peak <= 0x1p800) {
#ifdef RADIX_HAS_AVX512
        if (backend::use_avx512())
            first = detail::cholesky512(result.data(), n, peak);
        else
#endif
            first = detail::cholesky256(result.data(), n, peak);
    }
#endif
    bool reviewed = false;
    for (std::size_t k = first; k < n; ++k) {
        const auto row = l.row(k).first(k);
        const auto r = detail::residual(a(k, k), row, row, simd);
        if (!reviewed && r <= a(k, k) * 0x1p-30) {
            constexpr auto limit = detail::ExactFactor::limit;
            if (n <= limit) return detail::exact_cholesky(a);
            const auto groups = detail::small_components(a, limit);
            if (!groups.empty()) {
                Matrix<T> exact(n, n);
                for (const auto& group : groups) {
                    const auto block = detail::principal_block(a, group);
                    const auto factor = detail::exact_cholesky(block.view());
                    for (std::size_t i = 0; i < group.size(); ++i)
                        for (std::size_t j = 0; j <= i; ++j) exact(group[i], group[j]) = factor(i, j);
                }
                return exact;
            }
            if (!detail::positive_pairs(a)) throw LinAlgError("matrix is not positive definite");
            reviewed = true;
        }
        if (!(r > 0)) throw LinAlgError("matrix is not positive definite");
        const double pivot = std::sqrt(r);
        result(k, k) = pivot;

        // Use only the untouched input and the completed columns of
        // the lower triangle, even when a panel stopped partway through.
        for (auto j = k + 1; j < n; ++j) {
            const auto other = l.row(j).first(k);
            result(j, k) = detail::residual(a(k, j), row, other, simd) / pivot;
        }
    }
    for (std::size_t i = 0; i < n; ++i) std::fill_n(result.data() + i * n + i + 1, n - i - 1, 0.);
    return detail::cast_result<T>(std::move(result));
}

template Matrix<float> cholesky(MatrixView<float>);
template Matrix<double> cholesky(MatrixView<double>);

} // namespace radix::linalg
