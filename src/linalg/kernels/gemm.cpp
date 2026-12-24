#include "dispatch.hpp"
#include "registers.hpp"
#include "guard.hpp"
#include "../parallel.hpp"
#include "backend/dispatch.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <limits>
#include <mutex>
#include <new>
#include <vector>

namespace radix::linalg::detail::simd {
namespace {

constexpr std::size_t round_up(std::size_t n, std::size_t multiple) noexcept {
    return (n + multiple - 1) / multiple * multiple;
}

// Convert a row or row fragment once, detecting NaNs before max can hide
// them. All panel storage is private to this call and shared read-only
// across the output tiles after the packing barrier.
struct Peak {
    __m256d maximum{}, nan{};

    template<Real T>
    void copy(double* dst, const T* src, std::size_t count) noexcept {
        std::size_t i = 0;
        for (; i + 4 <= count; i += 4) {
            __m256d x;
            if constexpr (std::same_as<T, float>) x = _mm256_cvtps_pd(_mm_loadu_ps(src + i));
            else x = _mm256_loadu_pd(src + i);
            _mm256_storeu_pd(dst + i, x);
            nan = _mm256_or_pd(nan, _mm256_cmp_pd(x, x, _CMP_UNORD_Q));
            maximum = _mm256_max_pd(maximum, _mm256_andnot_pd(_mm256_set1_pd(-0.), x));
        }
        for (; i < count; ++i) {
            dst[i] = src[i];
            if (!std::isfinite(dst[i])) nan = _mm256_set1_pd(-1.);
            maximum = _mm256_max_pd(maximum, _mm256_set1_pd(std::abs(dst[i])));
        }
    }

    double value() const noexcept {
        if (_mm256_movemask_pd(nan)) return std::numeric_limits<double>::infinity();
        alignas(32) double temp[4];
        _mm256_store_pd(temp, maximum);
        return *std::max_element(temp, temp + 4);
    }
};

template<Real T>
Kernel choose_kernel() noexcept {
#ifdef RADIX_HAS_AVX512
    if (backend::avx512_enabled()) {
        if constexpr (std::same_as<T, float>) return single512;
        else return double512;
    }
#endif
    return panel_kernel<std::same_as<T, double>>;
}

// Reuse allocation only. Inputs are always repacked, including when their
// addresses match a previous call. Only one modest scratch area is retained.
struct Workspace {
    Buffer<double> data;
    std::vector<double> peaks;
    void reserve(std::size_t count, std::size_t tasks) {
        if (data.size() < count) data = memory::detail::BufferAccess::output<double>(count);
        peaks.resize(tasks);
    }
};

struct Cache {
    std::mutex mutex;
    Workspace storage;
};

Cache& workspace_cache() {
    static Cache cache;
    return cache;
}

template<Real T>
void finish(MatrixView<T> a, MatrixView<T> b, Matrix<T>& result, std::size_t row,
            std::size_t col, std::size_t width, const double* h, const double* l, Guard guard) {
    T* out = result.data() + row * b.cols() + col;
    const auto replay = [&](std::size_t j) {
        return products<T>(a.cols(), [&](std::size_t k) { return std::pair{a(row, k), b(k, col + j)}; });
    };
    if constexpr (std::same_as<T, float>) {
        const auto radius = _mm256_set1_pd(guard.bound);
        std::size_t j = 0;
        for (; j + 4 <= width; j += 4) {
            const auto v = _mm256_load_pd(h + j);
            const auto lower = _mm256_cvtpd_ps(_mm256_sub_pd(v, radius));
            const auto upper = _mm256_cvtpd_ps(_mm256_add_pd(v, radius));
            const auto equal = _mm_cmpeq_epi32(_mm_castps_si128(lower), _mm_castps_si128(upper));
            unsigned mask = unsigned(_mm_movemask_ps(_mm_castsi128_ps(equal))) ^ 15u;
            _mm_storeu_ps(out + j, lower);
            while (mask) {
                const auto index = j + std::countr_zero(mask);
                out[index] = replay(index);
                mask &= mask - 1;
            }
        }
        for (; j < width; ++j) {
            const auto lo = static_cast<float>(h[j] - guard.bound);
            const auto hi = static_cast<float>(h[j] + guard.bound);
            out[j] = std::bit_cast<std::uint32_t>(lo) == std::bit_cast<std::uint32_t>(hi) ? lo : replay(j);
        }
    } else {
        const auto sign = _mm256_set1_pd(-0.);
        const auto bias = _mm256_set1_pd(guard.bias), bound = _mm256_set1_pd(guard.bound);
        std::size_t j = 0;
        for (; j + 4 <= width; j += 4) {
            // TwoSum after exact removal of the common bias. As in the
            // scalar tail, use the narrower gap at powers of two.
            const auto a0 = _mm256_sub_pd(_mm256_load_pd(h + j), bias);
            const auto a1 = _mm256_load_pd(l + j);
            const auto v = _mm256_add_pd(a0, a1);
            const auto d = _mm256_sub_pd(v, a0);
            const auto err = _mm256_add_pd(_mm256_sub_pd(a0, _mm256_sub_pd(v, d)), _mm256_sub_pd(a1, d));
            const auto mag = _mm256_andnot_pd(sign, v);
            const auto bits = _mm256_castpd_si256(mag);
            const auto nonzero = _mm256_cmpgt_epi64(bits, _mm256_setzero_si256());
            const auto prev = _mm256_castsi256_pd(_mm256_add_epi64(bits, nonzero));
            const auto half = _mm256_mul_pd(_mm256_sub_pd(mag, prev), _mm256_set1_pd(0.5));
            const auto radius = _mm256_add_pd(_mm256_andnot_pd(sign, err), bound);
            const auto safe = _mm256_cmp_pd(radius, half, _CMP_LT_OQ);
            unsigned mask = unsigned(_mm256_movemask_pd(safe)) ^ 15u;
            _mm256_storeu_pd(out + j, v);
            while (mask) {
                const auto index = j + std::countr_zero(mask);
                out[index] = replay(index);
                mask &= mask - 1;
            }
        }
        for (; j < width; ++j) {
            const auto value = backend::math::sum(h[j] - guard.bias, l[j]);
            const auto magnitude = std::abs(value.hi);
            if (magnitude != 0) {
                const auto prev = std::bit_cast<double>(std::bit_cast<std::uint64_t>(magnitude) - 1);
                if (std::abs(value.lo) + guard.bound < (magnitude - prev) * 0.5) {
                    out[j] = value.hi;
                    continue;
                }
            }
            out[j] = replay(j);
        }
    }
}

// If all entries of a matrix lie on a common power-of-two grid, and
// their integer coefficients fit in 'bits', the product of two such
// matrices can sometimes be accumulated exactly with ordinary FMAs.
// The probe only accepts after checking every entry, excluding padding.
bool on_grid(const double* ptr, std::size_t rows, std::size_t cols, std::size_t stride,
             double peak, int bits) noexcept {
    // Spacing 2^(floor(log2(peak))+1-bits). Adding any entry keeps the
    // biased value in the same binade. Subtracting the bias is exact.
    const double offset = std::scalbn(1.5, std::ilogb(peak) + 53 - bits);
    const auto bias = _mm256_set1_pd(offset);
    for (std::size_t i = 0; i < rows; ++i) {
        const auto* row = ptr + i * stride;
        std::size_t j = 0;
        for (; j + 4 <= cols; j += 4) {
            const auto x = _mm256_loadu_pd(row + j);
            const auto rounded = _mm256_sub_pd(_mm256_add_pd(x, bias), bias);
            if (_mm256_movemask_pd(_mm256_cmp_pd(x, rounded, _CMP_NEQ_UQ))) return false;
        }
        for (; j < cols; ++j)
            if ((row[j] + offset) - offset != row[j]) return false;
    }
    return true;
}

// A one-panel product never needs a workspace lease or a worker team.
template<Real T>
bool small_product(MatrixView<T> a, MatrixView<T> b, Matrix<T>& result) {
    alignas(64) double left[8 * 16], right[16 * panel_cols], high[8 * nc], low[8 * nc];
    const auto m = a.rows(), n = b.cols(), k = a.cols();
    Peak lhs, rhs;
    for (std::size_t i = 0; i < m; ++i) lhs.copy(left + i * 16, a.row(i).data(), k);
    for (std::size_t i = m; i < 8; ++i) std::fill_n(left + i * 16, k, 0.);
    for (std::size_t t = 0; t < k; ++t) {
        auto* p = right + t * panel_cols;
        rhs.copy(p, b.row(t).data(), n);
        std::fill(p + n, p + panel_cols, 0.);
    }
    const double x = lhs.value(), y = rhs.value();
    if (x > 0x1p450 || y > 0x1p450 || x < 0x1p-450 || y < 0x1p-450) return false;
    const auto guard = Guard::make<T>(x * y, k);
    choose_kernel<T>()({left, right, high, low, 16, m, k, guard.bias, true});
    for (std::size_t i = 0; i < m; ++i)
        finish(a, b, result, i, 0, n, high + i * nc, low + i * nc, guard);
    return true;
}

template<Real T>
void compute_tile(MatrixView<T> a, MatrixView<T> b, Matrix<T>& result,
                  std::size_t row, std::size_t col, std::size_t rows, std::size_t cols,
                  const double* left, const double* right, std::size_t stride, Kernel kernel,
                  Guard guard, bool exact_grid) {
    alignas(64) double high[mc * nc], low[mc * nc];
    const auto k = a.cols();
    constexpr auto depth = std::same_as<T, float> ? single_depth : kc;
    for (std::size_t start = 0; start < k; start += depth) {
        const auto n = std::min(depth, k - start);
        for (std::size_t j = 0; j < cols; j += panel_cols) {
            kernel({left + start, right + j * k + start * panel_cols, high + j, low + j,
                    stride, rows, n, guard.bias, start == 0});
        }
    }
    for (std::size_t i = 0; i < rows; ++i) {
        if (exact_grid) {
            T* out = result.data() + (row + i) * b.cols() + col;
            // The widened sum is exact, even at a binary32 midpoint.
            // A single final conversion suffices, including for signed underflow.
            for (std::size_t j = 0; j < cols; ++j)
                out[j] = static_cast<T>(high[i * nc + j]);
            continue;
        }
        finish(a, b, result, row + i, col, cols, high + i * nc, low + i * nc, guard);
    }
}

// Each slab covers the full reduction dimension, so splitting a large
// output changes neither its accumulation order nor its rounding policy.
template<Real T>
bool packed_product(MatrixView<T> a, MatrixView<T> b, Matrix<T>& result,
                    std::size_t first_row, std::size_t first_col, std::size_t m, std::size_t n,
                    Workspace& scratch) {
    const auto k = a.cols();
    const auto padded_m = round_up(m, 8), padded_n = round_up(n, panel_cols);
    const auto stride = round_up(k, 8) + 8;
    const auto row_blocks = (m + 7) / 8, panels = padded_n / panel_cols;
    scratch.peaks.resize(row_blocks + panels);
    auto& peaks = scratch.peaks;
    auto* left = scratch.data.data();
    auto* right = left + padded_m * stride;
    const auto pack = [&](std::size_t index) noexcept {
        Peak peak;
        if (index < row_blocks) {
            for (std::size_t i = index * 8; i < index * 8 + 8; ++i) {
                if (i < m) peak.copy(left + i * stride, a.row(first_row + i).data(), k);
                else std::fill_n(left + i * stride, k, 0.);
            }
        } else {
            const auto j = (index - row_blocks) * panel_cols;
            const auto width = std::min(panel_cols, n - j);
            auto* p = right + j * k;
            for (std::size_t t = 0; t < k; ++t, p += panel_cols) {
                peak.copy(p, b.row(t).data() + first_col + j, width);
                std::fill(p + width, p + panel_cols, 0.);
            }
        }
        peaks[index] = peak.value();
    };
    enum class Mode { fallback, zero, product };
    Mode mode = Mode::fallback;
    Guard guard{};
    auto kernel = choose_kernel<T>();
    bool exact_grid = false;
    const auto prepare = [&]() noexcept {
        const auto mid = peaks.begin() + row_blocks;
        const auto lhs = *std::max_element(peaks.begin(), mid);
        const auto rhs = *std::max_element(mid, peaks.end());
        if (!std::isfinite(lhs) || !std::isfinite(rhs)) return;
        if (lhs == 0 || rhs == 0) {
            mode = Mode::zero;
            return;
        }
        if (lhs > 0x1p450 || rhs > 0x1p450 || lhs < 0x1p-450 || rhs < 0x1p-450) return;
        // k * |int(a) * int(b)| < 2^53 for every partial sum too.
        // The peak limits also keep the grid product in normal range.
        const auto bits = 53 - static_cast<int>(std::bit_width(k - 1));
        exact_grid = k >= 32 && on_grid(left, m, k, stride, lhs, bits / 2) &&
                     on_grid(right, 1, padded_n * k, 0, rhs, bits - bits / 2);
        if (exact_grid) kernel = choose_kernel<float>();  // plain binary64 FMA
        guard = Guard::make<T>(lhs * rhs, k);
        mode = Mode::product;
    };
    const auto height = m <= 64 ? 16u : mc;
    const auto width = n <= 64 ? panel_cols : nc;
    const auto across = (n + width - 1) / width;
    const auto down = (m + height - 1) / height;
    constexpr std::size_t grain = std::same_as<T, float> ? 196608 : 147456;
    const auto threads = m * n / std::max<std::size_t>(1, grain / k);
    const auto tiles = across * down;
    const auto participants = std::min({threads, tiles, thread_limit()});
    // Split only the last wave of full-height tiles. Workers that finish
    // early can help with the final rows instead of waiting for a large tile.
    const auto split = participants > 1 && tiles >= 2 * participants && height == mc
        ? tiles - participants : tiles;
    const auto tasks = split + 4 * (tiles - split);
    const auto compute = [&](std::size_t ticket) {
        const auto index = ticket < split ? ticket : split + (ticket - split) / 4;
        const auto offset = ticket < split ? 0 : (ticket - split) % 4 * 8;
        // Reuse the wider B panels on long products. For shorter
        // reductions, keep the left rows hot and write contiguous tiles.
        const bool vertical = k >= (std::same_as<T, double> ? 512 : 768);
        const auto row = (vertical ? index % down : index / across) * height + offset;
        if (row >= m) return;
        const auto col = (vertical ? index / down : index % across) * width;
        compute_tile(a, b, result, first_row + row, first_col + col,
                     std::min(ticket < split ? height : 8, m - row), std::min(width, n - col),
                     left + row * stride, right + col * k, stride, kernel, guard, exact_grid);
    };
    if (participants > 1 && (m + n) * k >= 65536) {
        // One team for both phases. Ticket order guarantees that all
        // packing tasks are already running or complete before any worker
        // waits. The barrier counts panels, not requested OS threads.
        std::atomic<std::size_t> remaining{peaks.size()};
        std::atomic<bool> ready{false};
        parallel_for(peaks.size() + tasks, participants, [&](std::size_t t) {
            if (t < peaks.size()) {
                pack(t);
                if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    prepare();
                    ready.store(true, std::memory_order_release);
                    ready.notify_all();
                }
            } else {
                ready.wait(false, std::memory_order_acquire);
                if (mode == Mode::product) compute(t - peaks.size());
            }
        });
    } else {
        for (std::size_t i = 0; i < peaks.size(); ++i) pack(i);
        prepare();
        if (mode == Mode::product) parallel_for(tasks, participants, compute);
    }
    if (mode == Mode::zero) {
        for (std::size_t i = 0; i < m; ++i)
            std::fill_n(result.data() + (first_row + i) * b.cols() + first_col, n, T{0});
    }
    return mode != Mode::fallback;
}

}  // namespace

template<Real T>
bool gemm(MatrixView<T> a, MatrixView<T> b, Matrix<T>& result) {
    const auto m = a.rows(), n = b.cols(), k = a.cols();
    if (m <= 8 && n <= panel_cols && k <= 16) return small_product(a, b, result);
    if (k > 8192) return false;

    // Budget in doubles, including row padding. Round slab limits down to
    // whole tiles. Give any space saved on a narrow axis to the other one.
    constexpr std::size_t capacity = 3 * 1024 * 1024;
    const auto stride = round_up(k, 8) + 8;
    const auto initial = capacity / 2 / stride / mc * mc;
    const auto max_cols = (capacity - round_up(std::min(m, initial), mc) * stride) / k / nc * nc;
    const auto cols = std::min(n, max_cols);
    const auto max_rows = (capacity - round_up(cols, panel_cols) * k) / stride / mc * mc;
    const auto rows = std::min(m, max_rows);
    auto& cache = workspace_cache();
    Workspace local;
    std::unique_lock lock(cache.mutex, std::try_to_lock);
    auto& scratch = lock ? cache.storage : local;
    try {
        scratch.reserve(round_up(rows, 8) * stride + round_up(cols, panel_cols) * k,
                        (rows + 7) / 8 + (cols + panel_cols - 1) / panel_cols);
    } catch (const std::bad_alloc&) {
        return false;
    }
    for (std::size_t j = 0; j < n; j += cols) {
        for (std::size_t i = 0; i < m; i += rows) {
            if (!packed_product(a, b, result, i, j, std::min(m - i, rows),
                                std::min(n - j, cols), scratch)) return false;
        }
    }
    return true;
}

template bool gemm(MatrixView<float>, MatrixView<float>, Matrix<float>&);
template bool gemm(MatrixView<double>, MatrixView<double>, Matrix<double>&);

}  // namespace radix::linalg::detail::simd
