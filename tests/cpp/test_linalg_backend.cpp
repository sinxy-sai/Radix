#include <radix/core/execution.hpp>
#include <radix/linalg.hpp>
#include "check.hpp"
#include "linalg/gemm/plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <limits>
#include <string_view>
#include <vector>

namespace la = radix::linalg;

template<class T>
void reductions() {
    const T tiny = std::numeric_limits<T>::denorm_min();
    const T huge = std::numeric_limits<T>::max();
    std::vector<T> a(131076), b(a.size(), T{1});
    for (auto n : {4, 5, 7, 8, 9, 12, 15, 16, 17, 23, 24, 25, 65535, 65536, 65537, 131075}) {
        std::fill(a.begin(), a.end(), T{0});
        radix::VectorView<T> x(a.data() + 1, n), y(b.data(), n);
        a[1] = huge;
        a[2] = tiny;
        a[n] = -huge;
        check(la::sum(x) == tiny && la::dot(x, y) == tiny, "offset cancellation");
        a[1] = tiny;
        a[n] = 0;
        check(la::norm(x) == tiny, "subnormal norm");
        a[2] = std::numeric_limits<T>::quiet_NaN();
        a[n] = std::numeric_limits<T>::infinity();
        check(std::isinf(la::norm(x)) && std::isnan(la::sum(x)), "mixed special values");
    }
    std::array<T, 35> u{}, v{};
    u[0] = u[34] = tiny;
    v[0] = v[34] = T{0.5};
    check(la::dot<T>(u, v) == tiny, "SIMD and tail underflow");
    u[0] = huge;
    u[34] = -huge;
    v[0] = v[34] = 2;
    u[5] = v[5] = 1;
    check(la::dot<T>(u, v) == 1, "overflow replay");
}

// Move a midpoint by a subnormal in the sum, by a subnormal divided
// by n in the mean, and by a subnormal squared in the dot product.
template<class T>
void rounding_boundaries() {
    constexpr auto tiny = std::numeric_limits<T>::denorm_min();
    constexpr auto half = std::numeric_limits<T>::epsilon() / 2;
    for (auto n : {3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 255, 256, 257, 511, 512, 513,
                   2048, 4095, 4096, 4097, 8191, 8192, 8193, 65539}) {
        std::vector<T> x(n, -T{}), y(n, T{1});
        check(!std::signbit(la::sum<T>(x)) && !std::signbit(la::mean<T>(x)) &&
              !std::signbit(la::dot<T>(x, y)), "additive zero");
        x.back() = -tiny;
        const auto underflow = la::mean<T>(x);
        check(underflow == 0 && std::signbit(underflow), "negative mean underflows");
        y.back() = tiny;
        for (auto delta : {-tiny, T{}, tiny}) {
            const auto expected = delta > 0 ? std::nextafter(T{1}, T{2}) : T{1};
            x[0] = T{1};
            x[n/2] = half;
            x.back() = delta;
            check(la::sum<T>(x) == expected, "sum midpoint");
            check(la::dot<T>(x, y) == expected, "dot midpoint");
            x[0] = static_cast<T>(n);
            x[n/2] = half * x[0];
            check(la::mean<T>(x) == expected, "mean midpoint");
        }
    }
}

template<class T>
void matrices() {
    constexpr std::size_t m = 35, k = 257, n = 67;
    std::vector<T> x(m * (k + 3), T{99}), y(k * (n + 1), T{99});
    const radix::MatrixView<T> a(x, m, k, k + 3), b(y, k, n, n + 1);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t l = 0; l < k; ++l)
            x[i * (k + 3) + l] = static_cast<T>(int((i * 53 + l) % 29) - 12) / 13;
    for (std::size_t l = 0; l < k; ++l)
        for (std::size_t j = 0; j < n; ++j)
            y[l * (n + 1) + j] = static_cast<T>(int((l * 17 + j) % 31) - 17) / 19;
    const auto c = la::matmul(a, b);
    for (std::size_t j = 0; j < n; ++j) {
        std::array<T, k> col;
        for (std::size_t l = 0; l < k; ++l) col[l] = b(l, j);
        const auto v = la::matvec<T>(a, col);
        for (std::size_t i = 0; i < m; ++i)
            check(c(i, j) == v[i] && c(i, j) == la::dot<T>(a.row(i), col), "packed panel");
    }
    // A partial final panel must not expose partially accumulated output
    // when a tiny operand requests a scalar replay.
    y[(k - 1) * (n + 1) + n - 1] = std::numeric_limits<T>::denorm_min();
    const auto retry = la::matmul(a, b);
    std::array<T, k> last;
    for (std::size_t l = 0; l < k; ++l) last[l] = b(l, n - 1);
    check(retry(m - 1, n - 1) == la::dot<T>(a.row(m - 1), last), "last panel retry");

    std::array<std::future<void>, 4> jobs;
    for (auto& job : jobs) job = std::async(std::launch::async, [&] {
        const auto z = la::matmul(a, b);
        for (std::size_t i = 0; i < m * n; ++i)
            check(z.data()[i] == retry.data()[i], "concurrent matrix outputs");
    });
    for (auto& job : jobs) job.get();

    // Force both phases of the shared worker group. Odd dimensions keep
    // the last row/column partial even on machines with narrow vectors.
    radix::Matrix<T> lhs(133, 257), rhs(257, 129);
    std::fill_n(lhs.data(), 133 * 257, T{1});
    std::fill_n(rhs.data(), 257 * 129, T{1});
    for (auto& job : jobs) job = std::async(std::launch::async, [&] {
        const auto z = la::matmul(lhs.view(), rhs.view());
        for (std::size_t i = 0; i < 133 * 129; ++i)
            check(z.data()[i] == T{257}, "shared packing barrier");
    });
    for (auto& job : jobs) job.get();
}

void paired_panels() {
    constexpr std::size_t m = 101, k = 321, n = 109;
    // Sentinels in the row padding must not affect the grid or a result.
    std::vector<double> x(m * (k + 3), std::numeric_limits<double>::quiet_NaN());
    std::vector<double> y(k * (n + 2), std::numeric_limits<double>::infinity());
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t t = 0; t < k; ++t)
            x[i * (k + 3) + t] = (i + t) % 3 ? 0.75 : 0x1p-53;
    for (std::size_t t = 0; t < k; ++t)
        for (std::size_t j = 0; j < n; ++j)
            y[t * (n + 2) + j] = (t + j) % 5 ? 0x1.fffffffffffffp-1 : 0.25;
    const radix::MatrixView<double> a(x, m, k, k + 3), b(y, k, n, n + 2);
    const auto reference = la::matmul(a, b);
    for (std::size_t j = 0; j < n; j += 9) {
        std::array<double, k> column;
        for (std::size_t t = 0; t < k; ++t) column[t] = b(t, j);
        for (std::size_t i = 0; i < m; ++i)
            check(reference(i, j) == la::dot<double>(a.row(i), column), "paired panel with padding");
    }
    std::array<std::future<void>, 3> jobs;
    for (auto& job : jobs) job = std::async(std::launch::async, [&] {
        const auto z = la::matmul(a, b);
        for (std::size_t i = 0; i < m * n; ++i)
            check(z.data()[i] == reference.data()[i], "concurrent paired panels");
    });
    for (auto& job : jobs) job.get();
}

void borrowed_rows() {
    constexpr std::size_t m = 104, n = 257, k = 512;
    const auto sentinel = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> x(m * (k + 3) + 1, sentinel), y(k * (n + 2), sentinel);
    const radix::MatrixView<double> a({x.data() + 1, x.size() - 1}, m, k, k + 3);
    const radix::MatrixView<double> b(y, k, n, n + 2);
    for (const bool grid : {true, false}) {
        const auto value = [grid](std::size_t index) {
            const int t = static_cast<int>(index % 31) - 15;
            return grid ? t / 32. + 0x1p-52 : t / 13.;
        };
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t t = 0; t < k; ++t) x[1 + i * (k + 3) + t] = value(i * 7 + t * 13);
        for (std::size_t t = 0; t < k; ++t)
            for (std::size_t j = 0; j < n; ++j) y[t * (n + 2) + j] = value(t * 17 + j * 3);
        const auto c = la::matmul(a, b);
        for (std::size_t j : {0, 31, 32, 256}) {
            std::array<double, k> col;
            for (std::size_t t = 0; t < k; ++t) col[t] = b(t, j);
            for (std::size_t i : {0, 7, 31, 103})
                check(c(i, j) == la::dot<double>(a.row(i), col), "unaligned strided row");
        }
    }
}

template<class T>
void tile_coverage() {
    namespace gemm = la::detail::simd;
    constexpr auto slab = gemm::packing_plan(1024, 4096, gemm::max_packed_depth);
    static_assert(slab.rows > 0 && slab.cols > 0);
    static_assert(slab.stride * slab.rows + slab.cols * gemm::max_packed_depth <= gemm::packing_capacity);
    static_assert(gemm::tile_plan<double>(1024, 1024, 512, false, true, 3).participants == 3);

    constexpr std::size_t sizes[]{4, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 127, 129, 257};
    std::vector<unsigned char> seen;
    for (auto m : sizes) for (auto n : sizes) {
        const auto across = (n + gemm::panel_cols - 1) / gemm::panel_cols;
        for (auto k : {16, 128, 512, 768, 1024, 16384}) for (auto threads : {1, 3, 16}) {
            for (unsigned mode = 0; mode < 3; ++mode) {
                const auto plan = gemm::tile_plan<T>(m, n, k, mode == 1, mode == 2, threads);
                std::size_t area = 0;
                seen.assign((m + 7) / 8 * across, 0);
                for (std::size_t task = 0; task < plan.tasks; ++task) {
                    const auto [i, j, h, w] = plan.at(task, m, n);
                    if (!h) continue;
                    check(i % 8 == 0 && j % gemm::panel_cols == 0, "tile starts at panel boundary");
                    check(h <= gemm::mc && w && w <= gemm::nc && i+h <= m && j+w <= n, "tile in range");
                    area += h * w;
                    for (auto row = i; row < i+h; row += 8)
                        for (auto col = j; col < j+w; col += gemm::panel_cols)
                            check(seen[row/8 * across + col/gemm::panel_cols]++ == 0, "unique panel writer");
                }
                check(area == m*n, "full product coverage");
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string_view(argv[1]) == "serial") check(radix::execution::thread_limit() == 1, "thread limit");
    if (argc > 1 && std::string_view(argv[1]) == "avx2")
        check(std::string_view(la::gemm_backend()) != "avx512", "AVX-512 mask");
    tile_coverage<float>();
    tile_coverage<double>();
    reductions<float>();
    reductions<double>();
    rounding_boundaries<float>();
    rounding_boundaries<double>();
    matrices<float>();
    matrices<double>();
    paired_panels();
    borrowed_rows();
}
