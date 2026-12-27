#include <radix/linalg.hpp>
#include "check.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace la = radix::linalg;
using namespace radix;

template <Real R> void check_products() {
    using C = Complex<R>;
    const auto big = std::numeric_limits<R>::max();
    const C a[]{{1, 2}, {3, 4}}, b[]{{2, 3}, {-1, 2}};
    check(la::dot<C>(a, b) == C{-15, 9}, "complex dot");
    check(la::vdot<C>(a, b) == C{13, 9}, "first conjugation");
    check(la::vdot<C>(b, a) == C{13, -9}, "swapped conjugation");
    const C huge[]{{big, big}, {1, -1}, {-big, -big}}, weights[]{{2, 1}, {1, 0}, {2, 1}};
    check(la::dot<C>(huge, weights) == C{1, -1}, "component overflow replay");
    expect_error<ShapeError>([&] { (void)la::vdot<C>(a, huge); }, "complex dot length");
    const ArrayView<const C> x(a, {1, 2}), y(b, {2});
    check(la::vdot(x, y) == C{13, 9}, "logical flatten");
    const ArrayView<const C> repeated(a, {16777216}, {0});
    check(la::vdot(repeated, repeated) == C{83886080, 0}, "zero stride product");

    constexpr std::size_t m = 11, n = 23, k = 89;
    Matrix<C> left(m, k + 3), right(k, n + 7);
    for (std::size_t i = 0; i < left.span().size(); ++i)
        left.span()[i] = {R(int(i % 17) - 4) / R(13), R(int(i % 29) - 8) / R(7)};
    for (std::size_t i = 0; i < right.span().size(); ++i)
        right.span()[i] = {R(int(i % 27) - 8) / R(3), R(int(i % 5) - 2) / R(17)};
    const MatrixView<C> u(left.span(), m, k, k + 3), v(right.span(), k, n, n + 7);
    const auto result = la::matmul(u, v);
    Buffer<C> col(k), answer(m);
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t t = 0; t < k; ++t) col[t] = v(t, j);
        la::matvec_into<C>(u, col.span(), answer.span());
        for (std::size_t i = 0; i < m; ++i)
            check(result(i, j) == answer[i] && answer[i] == la::dot<C>(u.row(i), col.span()),
                  "matrix, column, and vector paths");
    }
    expect_error<ShapeError>([&] { la::matmul_into(u, v, left.span().first(m * n)); }, "complex alias");
    const MatrixView<C> empty({}, m, 0), other({}, 0, n);
    auto zero = la::matmul(empty, other);
    check(std::all_of(zero.span().begin(), zero.span().end(), [](C z) { return z == C{}; }), "empty sum");
}

int main() {
    check_products<float>();
    check_products<double>();
}
