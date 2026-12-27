#include <radix/core/execution.hpp>
#include <radix/linalg.hpp>
#include "check.hpp"

#include <cmath>
#include <limits>
#include <string_view>

namespace la = radix::linalg;

template<radix::Real T>
void gram() {
    constexpr std::size_t m = 131, k = 139;
    radix::Matrix<T> left(m, k + 3), right(k, m + 5);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < k; ++j)
            left(i, j) = right(j, i) = T(int((i * 13 + j * 23) % 101) - 45) / T(j + 3);
    const radix::MatrixView<T> a(left.span(), m, k, k + 3), b(right.span(), k, m, m + 5);
    radix::execution::ScopedContext scope({4, 1});
    const auto square = la::matmul(a, b);
    const radix::ArrayView<const T> x(left.span(), {m, k}, {k + 3, 1});
    const auto r = x.slice(1, k - 1, k, -1);
    check(r.storage().data() == left.data() && r.storage().size() == m * (k + 3) - 3, "reversed extent");
    check(la::sum(r) == la::sum(x) && la::norm(r) == la::norm(x), "logical reductions");
    const radix::ArrayView<const T> broadcast(left.span(), {100}, {0});
    check(broadcast.storage().size() == 1 && la::norm(broadcast) == 10 * std::abs(left(0,0)),
          "broadcast storage and norm");
    radix::Matrix<T> out(m, m);
    la::matmul_into<T>(r, r.transpose(), out.span());
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            check(square(i, j) == square(j, i) && square(i, j) == out(i, j), "reflected Gram");
            if (j == 0 || j == 16 || j == 65 || j == m - 1)
                check(square(i, j) == la::dot<T>(a.row(i), a.row(j)), "padded Gram versus dot");
        }
    }
    right(k - 1, m - 1) += T{5};
    const auto different = la::matmul(a, b);
    check(different(0, m - 1) != different(m - 1, 0), "last entry rejects symmetry");
    const auto transposed = x.transpose();
    expect_error<radix::ShapeError>([&] {
        la::matmul_into<T>(x, transposed, left.span().first(m * m));
    }, "signed view alias");
    expect_error<radix::ShapeError>([&] {
        la::matmul_into<T>(x, transposed, out.span().subspan(1));
    }, "signed view output length");
}

template<radix::Real T>
void structured() {
    // Leave NaNs in every padding slot, including past the last logical row.
    using L = std::numeric_limits<T>;
    constexpr std::size_t m = 19, k = 21, n = 35;
    radix::Matrix<T> left(m, k + 2), right(k, n + 3);
    std::fill(left.span().begin(), left.span().end(), L::quiet_NaN());
    std::fill(right.span().begin(), right.span().end(), L::quiet_NaN());
    auto compare = [&](std::size_t inner, std::size_t width) {
        const radix::MatrixView<T> a(left.span(), m, inner, left.cols());
        const radix::MatrixView<T> b(right.span(), inner, width, right.cols());
        const auto c = la::matmul(a, b);
        T column[k];
        for (std::size_t j = 0; j < width; ++j) {
            for (std::size_t p = 0; p < inner; ++p) column[p] = b(p, j);
            for (std::size_t i = 0; i < m; ++i) {
                const auto expected = la::dot<T>(a.row(i), {column, inner});
                const auto value = c(i, j);
                check(std::isnan(expected) ? std::isnan(value) :
                          value == expected && std::signbit(value) == std::signbit(expected),
                      "padded single-term matrix product versus dot");
            }
        }
    };
    for (std::size_t i = 0; i < m; ++i) {
        std::fill_n(left.data() + i * left.cols(), k, -T{0});
        if (i != m - 1) left(i, i % 7) = -T(i + 1) / 2;
    }
    for (std::size_t p = 0; p < k; ++p)
        for (std::size_t j = 0; j < n; ++j) right(p, j) = T(int(j) - int(p)) / T(7);
    right(0, 1) = right(0, n - 1) = L::denorm_min();
    compare(1, n);
    compare(k, n);
    right(0, 3) = L::infinity();
    compare(1, n);
    compare(k, n);

    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t p = 0; p < k; ++p) left(i, p) = T(i + p + 1) / T(9);
    for (std::size_t p = 0; p < k; ++p) {
        std::fill_n(right.data() + p * right.cols(), n, -T{0});
        if (p % 5) right(p, p) = -T(p) / 2;
    }
    left(0, 1) = L::denorm_min();
    compare(k, k);
    right(1, k) = -T{0.5};
    right(1, n - 1) = T{0.5};
    compare(k, n);
    right(k - 1, n - 1) = T{2};
    compare(k, n);
    right(k - 1, n - 1) = T{0};
    left(m - 1, k - 1) = L::infinity();
    compare(k, n);
}

template<radix::Real T>
void run() {
    using L = std::numeric_limits<T>;
    const T big = L::max(), tiny = L::denorm_min(), inf = L::infinity(), nan = L::quiet_NaN();
    check(la::sum<T>({}) == 0 && la::dot<T>({}, {}) == 0 && la::norm<T>({}) == 0, "empty");
    const auto pair = [](T x, T y, T total, T mean) {
        const T a[]{x, y};
        const auto s = la::sum<T>(a), m = la::mean<T>(a);
        check(s == total && std::signbit(s) == std::signbit(total), "two-term sum");
        check(m == mean && std::signbit(m) == std::signbit(mean), "two-term mean");
    };
    pair(-T{}, -T{}, T{}, T{});
    pair(big, big, inf, big);
    pair(big, -big, T{}, T{});
    pair(-tiny, T{}, -tiny, -T{});
    pair(tiny, tiny + tiny, 3 * tiny, 2 * tiny);
    pair(-tiny, big, big, big / 2);
    pair(-inf, -inf, -inf, -inf);
    const T v[]{3, 4}, one[]{1};
    check(la::norm<T>(v) == 5 && la::dot<T>(v, v) == 25, "vector");
    const T padded[]{1,2,3,99,4,5,6};
    const radix::MatrixView<T> mv(padded,2,3,4);
    const auto vx=la::vecmat<T>(v,mv);
    check(vx.size()==3 && vx[0]==19 && vx[1]==26 && vx[2]==33, "vector times padded matrix");
    T dest[3];
    la::vecmat_into<T>(v,mv,dest);
    check(dest[0]==19 && dest[2]==33, "vector times matrix to span");
    const radix::ArrayView<const T> ax(v,{2},{-1},1), am(padded,{2,3},{-4,1},4);
    const auto view_result=la::vecmat(ax,am);
    check(view_result.shape()==radix::Shape{3} && view_result.data()[2]==33, "signed vector-matrix strides");
    expect_error<radix::ShapeError>([&] { la::vecmat_into<T>({dest,2},mv,dest); }, "vector-matrix alias");
    expect_error<radix::ShapeError>([&] { (void)la::vecmat<T>(one,mv); }, "vector-matrix length");
    const T cancel[]{big, big, 1, -big, -big};
    check(la::sum<T>(cancel) == 1, "intermediate overflow");
    const T factors[]{big, T{0.5}, big}, weights[]{2, 2, -2};
    check(la::dot<T>(factors, weights) == 1, "overflowing products");
    const T sub[]{tiny, tiny}, halves[]{T{0.5}, T{0.5}};
    check(la::dot<T>(sub, halves) == tiny, "combine two half subnormals");
    const T unit[]{1 + L::epsilon(), -1}, other[]{1 - L::epsilon(), 1};
    check(la::dot<T>(unit, other) == -L::epsilon() * L::epsilon(), "product residual");
    const T large[]{big / 2, big / 2};
    check(la::norm<T>(sub) == tiny && std::isfinite(la::norm<T>(large)), "norm scaling");
    const T special[]{nan, -inf};
    check(la::norm<T>(special) == inf && std::isnan(la::sum<T>(special)), "nonfinite");
    expect_error<radix::ShapeError>([&] { (void)la::dot<T>(v, one); }, "dot lengths");

    const T values[]{1, 2, 99, 3, 4};
    const radix::MatrixView<T> a(values, 2, 2, 3);
    const auto y = la::matvec<T>(a, v);
    check(y[0] == 11 && y[1] == 25 && radix::memory::is_aligned(y.data()), "strided matvec");
    const auto square = la::matmul(a, a);
    check(square(0, 0) == 7 && square(1, 1) == 22, "strided matmul");
    radix::Matrix<T> sink(2, 2);
    la::matmul_into(a, a, sink.span());
    check(std::equal(square.span().begin(), square.span().end(), sink.span().begin()), "matmul into");
    la::matvec_into<T>(a, v, sink.span().first(2));
    check(sink(0, 0) == 11 && sink(0, 1) == 25, "matvec into");
    expect_error<radix::ShapeError>([&] { la::matmul_into(a, a, sink.span().first(3)); }, "short output");
    expect_error<radix::ShapeError>([&] { la::matmul_into(sink.view(), a, sink.span()); }, "matrix alias");
    expect_error<radix::ShapeError>([&] {
        la::matvec_into<T>(a, sink.span().first(2), sink.span().subspan(1, 2));
    }, "vector alias");
    check(sink(0, 0) == 11 && sink(0, 1) == 25, "invalid products preserve output");
    radix::Matrix<T> rhs(2, 65);
    for (std::size_t j = 0; j < rhs.cols(); ++j) {
        rhs(0, j) = T(j);
        rhs(1, j) = T{1};
    }
    const auto product = la::matmul(a, rhs.view());
    for (std::size_t j = 0; j < rhs.cols(); ++j)
        check(product(0, j) == T(j + 2) && product(1, j) == T(3 * j + 4), "block tail");

    const radix::MatrixView<T> empty({}, 3, 0), other_empty({}, 0, 5);
    const auto zeros = la::matmul(empty, other_empty);
    check(zeros.rows() == 3 && zeros.cols() == 5 && zeros(2, 4) == 0, "empty contraction");
    check(la::matvec<T>(empty, {})[2] == 0, "empty matvec");
    std::fill(sink.span().begin(), sink.span().end(), T{-1});
    la::matvec_into<T>(empty, {}, sink.span().first(3));
    check(sink(1, 0) == 0 && sink(1, 1) == -1, "empty contraction overwrites exactly three");
    {
        radix::execution::ScopedContext scope({4, 1, radix::execution::Simd::scalar});
        radix::execution::parallel_for(256, 4, [](auto) {
            check(std::string_view(la::gemm_backend()) == "scalar", "worker obeys SIMD cap");
            check(radix::execution::current_context().grain == 1, "worker inherits context");
        });
    }
    expect_error<radix::ShapeError>([&] { (void)la::matvec<T>(a, one); }, "matvec lengths");
    expect_error<radix::ShapeError>([&] { (void)la::matmul(a, empty); }, "matmul shapes");
}

int main() {
    run<float>();
    run<double>();
    gram<float>();
    gram<double>();
    structured<float>();
    structured<double>();
}
