#include "dispatch.hpp"
#include "registers.hpp"
#include "guard.hpp"
#include "pairs.hpp"
#include "panel.hpp"
#include "fixed.hpp"
#include <radix/linalg.hpp>
#include "backend/simd/features.hpp"
#include "core/memory/buffer_access.hpp"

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
struct Range {
    double lo{}, hi{};
    PanelGrid grid{};

    double magnitude() const noexcept { return std::max(-lo, hi); }
};

struct Peak {
    __m256d minimum{}, maximum{}, nan{};

    template<Real T>
    void copy(double* dst, const T* src, std::size_t count) noexcept {
        std::size_t i = 0;
        for (; i + 4 <= count; i += 4) {
            __m256d x;
            if constexpr (std::same_as<T, float>) x = _mm256_cvtps_pd(_mm_loadu_ps(src + i));
            else x = _mm256_loadu_pd(src + i);
            _mm256_storeu_pd(dst + i, x);
            nan = _mm256_or_pd(nan, _mm256_cmp_pd(x, x, _CMP_UNORD_Q));
            minimum = _mm256_min_pd(minimum, x);
            maximum = _mm256_max_pd(maximum, x);
        }
        for (; i < count; ++i) {
            dst[i] = src[i];
            if (!std::isfinite(dst[i])) nan = _mm256_set1_pd(-1.);
            minimum = _mm256_min_pd(minimum, _mm256_set1_pd(dst[i]));
            maximum = _mm256_max_pd(maximum, _mm256_set1_pd(dst[i]));
        }
    }

    Range range() const noexcept {
        if (_mm256_movemask_pd(nan)) return {0, std::numeric_limits<double>::infinity()};
        alignas(32) double lo[4], hi[4];
        _mm256_store_pd(lo, minimum);
        _mm256_store_pd(hi, maximum);
        return {*std::min_element(lo, lo + 4), *std::max_element(hi, hi + 4)};
    }
};

Range bounds(const Range* begin, const Range* end) noexcept {
    Range result{};
    for (auto p = begin; p != end; ++p) {
        result.lo = std::min(result.lo, p->lo);
        result.hi = std::max(result.hi, p->hi);
        result.grid.merge(p->grid);
    }
    return result;
}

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
    Buffer<double> factors;
    std::vector<Range> peaks;
    void reserve(std::size_t count, std::size_t tasks) {
        if (data.size() < count) data = memory::detail::BufferAccess::output<double>(count);
        peaks.resize(tasks);
    }
};

// Only the worker finishing the last ticket publishes the next phase.
// No dependency on how many workers the OS actually started.
struct Phase {
    std::atomic<std::size_t> remaining;
    std::atomic<bool> ready{false};

    template<class Fn>
    void complete(const Fn& publish) noexcept {
        if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            publish();
            ready.store(true, std::memory_order_release);
            ready.notify_all();
        }
    }

    void wait() const noexcept {
        // The final panel often completes while the first few consumers
        // are arriving. Bound the spin, then park if the owner is delayed.
        for (int i = 0; i < 384; ++i) {
            if (ready.load(std::memory_order_acquire)) return;
            _mm_pause();
        }
        ready.wait(false, std::memory_order_acquire);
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

template<Real T, bool Scaled = false>
void finish(MatrixView<T> a, MatrixView<T> b, Matrix<T>& result, std::size_t row,
            std::size_t col, std::size_t width, const double* h, const double* l, Guard guard,
            double row_scale = 1., const double* col_scales = nullptr) {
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
#ifdef RADIX_HAS_AVX512
        if constexpr (!Scaled) {
            static_assert(nc <= 64);
            if (width % 8 == 0 && backend::avx512_enabled()) {
                auto bits = finish512(h, l, out, width, guard.bias, guard.bound);
                while (bits) {
                    const auto j = std::countr_zero(bits);
                    out[j] = replay(j);
                    bits &= bits - 1;
                }
                return;
            }
        }
#endif
        const auto sign = _mm256_set1_pd(-0.);
        const auto bias = _mm256_set1_pd(guard.bias), bound = _mm256_set1_pd(guard.bound);
        std::size_t j = 0;
        for (; j + 4 <= width; j += 4) {
            // FastTwoSum works even at cancellation: a0 is an exact
            // multiple of the bias spacing, coarser than any possible
            // low part. If |a0| < |a1|, opposite signs add exactly, and
            // for equal signs v - a0 is exact on v's grid.
            const auto a0 = _mm256_sub_pd(_mm256_load_pd(h + j), bias);
            const auto a1 = _mm256_load_pd(l + j);
            const auto v = _mm256_add_pd(a0, a1);
            const auto d = _mm256_sub_pd(v, a0);
            const auto err = _mm256_sub_pd(a1, d);
            const auto mag = _mm256_andnot_pd(sign, v);
            const auto bits = _mm256_castpd_si256(mag);
            const auto nonzero = _mm256_cmpgt_epi64(bits, _mm256_setzero_si256());
            const auto prev = _mm256_castsi256_pd(_mm256_add_epi64(bits, nonzero));
            const auto half = _mm256_mul_pd(_mm256_sub_pd(mag, prev), _mm256_set1_pd(0.5));
            const auto radius = _mm256_add_pd(_mm256_andnot_pd(sign, err), bound);
            const auto safe = _mm256_cmp_pd(radius, half, _CMP_LT_OQ);
            unsigned mask = unsigned(_mm256_movemask_pd(safe)) ^ 15u;
            if constexpr (Scaled) {
                // The normalized guard excludes magnitudes below 2^-53.
                // Combined shifts are in [-898,902], hence these accepted
                // results stay normal. Replay always uses original inputs.
                const auto factor = _mm256_mul_pd(_mm256_set1_pd(row_scale), _mm256_load_pd(col_scales + j));
                _mm256_storeu_pd(out + j, _mm256_mul_pd(v, factor));
            } else {
                _mm256_storeu_pd(out + j, v);
            }
            while (mask) {
                const auto index = j + std::countr_zero(mask);
                out[index] = replay(index);
                mask &= mask - 1;
            }
        }
        for (; j < width; ++j) {
            const auto value = backend::math::fast_sum(h[j] - guard.bias, l[j]);
            const auto magnitude = std::abs(value.hi);
            if (magnitude != 0) {
                const auto prev = std::bit_cast<double>(std::bit_cast<std::uint64_t>(magnitude) - 1);
                if (std::abs(value.lo) + guard.bound < (magnitude - prev) * 0.5) {
                    if constexpr (Scaled) out[j] = value.hi * (row_scale * col_scales[j]);
                    else out[j] = value.hi;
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
    const double x = lhs.range().magnitude(), y = rhs.range().magnitude();
    if (x > 0x1p450 || y > 0x1p450 || x < 0x1p-450 || y < 0x1p-450) return false;
    const auto guard = Guard::make<T>(x * y, k);
    choose_kernel<T>()({left, right, high, low, 16, m, k, guard.bias, true});
    for (std::size_t i = 0; i < m; ++i)
        finish(a, b, result, i, 0, n, high + i * nc, low + i * nc, guard);
    return true;
}

enum class Output { direct, exact_parts, guarded };

template<Real T>
void compute_tile(MatrixView<T> a, MatrixView<T> b, Matrix<T>& result,
                  std::size_t row, std::size_t col, std::size_t rows, std::size_t cols,
                  const double* left, const double* right, std::size_t stride, Kernel kernel,
                  Guard guard, Output output, const PairFactors* factors,
                  std::size_t factor_row, std::size_t factor_col, const double* scales,
                  const FixedGrid& fixed) {
    alignas(64) double high[mc * nc], low[mc * nc];
    const auto k = a.cols();
    const bool exact_grid = output == Output::direct;
    // Keep a 16 KiB slice of B hot across the row microkernels. A paired
    // kernel resumes from both accumulators, with no change of summation
    // order or additional correction at an even slice boundary.
    constexpr std::size_t pair_depth = 16 * 1024 / (panel_cols * sizeof(double));
    static_assert(pair_depth % 2 == 0);
    const auto depth = fixed.depth ? fixed.depth :
        std::same_as<T, float> ? single_depth :
        factors && k >= 1024 ? pair_depth : exact_grid ? kc : guard.depth;
    const bool merge = std::same_as<T, double> && !factors && !exact_grid && depth < k;
    const auto limit = fixed.depth ? round_up(k, 2) : k;
    const auto digit_scale = static_cast<double>(1 << (fixed.left_shift + fixed.right_shift));
    static_assert(kc % 2 == 0);
    if constexpr (std::same_as<T, double>) {
        if (factors) factors->seed(high, low, factor_row, factor_col, rows, cols);
    }
    for (std::size_t start = 0; start < limit; start += depth) {
        const auto n = std::min(depth, limit - start);
        // Four single-digit or two double-digit coefficients per double.
        const auto lhs = fixed.depth ? start / (fixed.left_shift ? 2 : 4) : start;
        const auto rhs = fixed.depth ? start / (fixed.right_shift ? 2 : 4) : start;
        for (std::size_t j = 0; j < cols; j += panel_cols) {
            kernel({left + lhs, right + j * k + rhs * panel_cols, high + j, low + j,
                    stride, rows, n, merge ? guard.local_bias : guard.bias,
                    start == 0 && !factors, merge ? guard.bias : 0., digit_scale});
        }
    }
    for (std::size_t i = 0; i < rows; ++i) {
        if (output != Output::guarded) {
            T* out = result.data() + (row + i) * b.cols() + col;
            // Both components are exact on the input product grid.
            // Removing the global bias is exact. Round their sum once.
            if (output == Output::exact_parts) {
                for (std::size_t j = 0; j < cols; ++j)
                    high[i * nc + j] = (high[i * nc + j] - guard.bias) + low[i * nc + j];
            }
            if (scales) {
                for (std::size_t j = 0; j < cols; ++j)
                    out[j] = static_cast<T>(high[i * nc + j] * (scales[factor_row + i] * scales[factor_col + j]));
            } else {
                for (std::size_t j = 0; j < cols; ++j)
                    out[j] = static_cast<T>(high[i * nc + j]);
            }
            continue;
        }
        if (scales) {
            finish<T, true>(a, b, result, row + i, col, cols, high + i * nc, low + i * nc,
                            guard, scales[factor_row + i], scales + factor_col);
        } else {
            finish(a, b, result, row + i, col, cols, high + i * nc, low + i * nc, guard);
        }
    }
}

enum class LeftMode { pack, general, unit };

// Each task covers the full reduction dimension. Scheduling never changes
// a cell's panel classification, accumulation order or rounding policy.
template<Real T>
bool packed_product(MatrixView<T> a, MatrixView<T> b, Matrix<T>& result,
                    std::size_t first_row, std::size_t first_col, std::size_t m, std::size_t n,
                    Workspace& scratch, LeftMode source) {
    const bool borrow = source != LeftMode::pack;
    const auto k = a.cols();
    const auto padded_m = round_up(m, 8), padded_n = round_up(n, panel_cols);
    const auto stride = borrow ? a.row_stride() : round_up(k, 8) + 8;
    const auto row_blocks = (m + 7) / 8, panels = padded_n / panel_cols;
    bool wide = false;
#ifdef RADIX_HAS_AVX512
    wide = borrow && n == padded_n && backend::avx512_enabled();
#endif
    const bool general = wide && source == LeftMode::general;
    const bool unit = wide && source == LeftMode::unit;
    // Reading two adjacent full panels together amortizes the strided
    // row walk. Keep the two numerical classifications independent.
    const auto paired_jobs = !unit && k >= 512 && (n >= 128 || thread_limit() == 1)
        ? n / (2 * panel_cols) : 0;
    const auto bundle = panels - paired_jobs;
    // Long, narrow products have too few B panels to occupy the team.
    // Give each stripe an independent reduction slot. Only general
    // products can use this layout, since they need no per-panel grid.
    const std::size_t stripes = general && bundle < thread_limit() && k >= 2048
        ? std::min<std::size_t>(8, k / 1024) : 1;
    const auto right_jobs = bundle * stripes;
    scratch.peaks.resize(row_blocks + (general ? right_jobs : panels));
    auto& peaks = scratch.peaks;
    auto* left = scratch.data.data();
    auto* right = borrow ? left : left + padded_m * stride;
    const double* input = left;
    if constexpr (std::same_as<T, double>) {
        if (borrow) input = a.row(first_row).data();
    }
    const bool eligible = source == LeftMode::unit ||
        (!borrow && std::same_as<T, double> && PairFactors::eligible(m, n, k));
    const auto pairs = eligible ? PairFactors::make(scratch.factors.data(), padded_m + padded_n, k)
                                : PairFactors{};
    const auto budget = 53 - static_cast<int>(std::bit_width(k - 1));
    const auto correct = [&](std::size_t index) noexcept {
        if (index < row_blocks) {
            const auto start = 8 * index;
            for (std::size_t i = start; i < start + 8; ++i) pairs.row(i, input + i * stride, k);
        } else {
            const auto start = (index - row_blocks) * panel_cols;
            pairs.panel(padded_m + start, right + start * k, k);
        }
    };
    const auto record = [&](std::size_t index, const Peak& peak) noexcept {
        const bool lhs = index < row_blocks;
        const auto start = lhs ? index * 8 : (index - row_blocks) * panel_cols;
        double* data = lhs ? left + start * stride : right + start * k;
        auto range = peak.range();
        if (eligible) {
            const auto offset = lhs ? start : padded_m + start;
            if (!panel::prepare(data, pairs.scales + offset, k, lhs ? stride : 0,
                                range.lo, range.hi, range.grid)) {
                range.hi = std::numeric_limits<double>::infinity();
            } else if (range.grid.mask && 2 * range.grid.bits > budget) {
                // Coarse panels can skip the corrections if every product
                // is exact. Keep the common high-precision case in this job.
                correct(index);
            }
        }
        peaks[index] = range;
    };
    const auto jobs = row_blocks + right_jobs;
    const auto pack = [&](std::size_t ticket) noexcept {
        Peak peak;
        if (ticket < right_jobs) {
            const auto job = stripes == 1 ? ticket : ticket % bundle;
            const bool two = job < paired_jobs;
            const auto panel_index = two ? 2 * job : job + paired_jobs;
            const auto start = panel_index * panel_cols;
            auto* p = right + start * k;
#ifdef RADIX_HAS_AVX512
            if constexpr (std::same_as<T, double>) {
                if (general) {
                    const auto stripe = stripes == 1 ? 0 : ticket / bundle;
                    const auto first = k * stripe / stripes;
                    const auto last = k * (stripe + 1) / stripes;
                    const double bound = pack512(p + first * panel_cols, b.row(first).data() + first_col + start,
                                                 b.row_stride(), k, last - first, two);
                    peaks[row_blocks + ticket] = {0., bound};
                    return;
                }
                if (unit) {
                    const auto j = padded_m + start;
                    const bool ok = unit512(p, b.row(0).data() + first_col + start, b.row_stride(), k,
                                            pairs.high + j, pairs.low + j, pairs.guard.bias);
                    peaks[row_blocks + ticket] = {0., ok ? 1. : std::numeric_limits<double>::infinity(),
                                                  {52, PanelGrid::mixed}};
                    return;
                }
            }
#endif
            if (two) {
                Peak next;
                for (std::size_t t = 0; t < k; ++t, p += panel_cols) {
                    const auto* src = b.row(t).data() + first_col + start;
                    peak.copy(p, src, panel_cols);
                    next.copy(p + panel_cols * k, src + panel_cols, panel_cols);
                }
                record(row_blocks + panel_index + 1, next);
            } else if (n - start >= panel_cols) {
                for (std::size_t t = 0; t < k; ++t, p += panel_cols)
                    peak.copy(p, b.row(t).data() + first_col + start, panel_cols);
            } else {
                const auto width = std::min(panel_cols, n - start);
                for (std::size_t t = 0; t < k; ++t, p += panel_cols) {
                    peak.copy(p, b.row(t).data() + first_col + start, width);
                    std::fill(p + width, p + panel_cols, 0.);
                }
            }
            record(row_blocks + panel_index, peak);
        } else {
            const auto start = (ticket - right_jobs) * 8;
            if (source == LeftMode::unit) {
                auto& range = peaks[ticket - right_jobs];
                range = {0., 1., {52, PanelGrid::mixed}};
                for (std::size_t i = start; i < start + 8; ++i) {
                    if (!panel::unit_grid(input + i * stride, k)) {
                        range.hi = std::numeric_limits<double>::infinity();
                        return;
                    }
                    pairs.scales[i] = 1.;
                }
                correct(ticket - right_jobs);
                return;
            }
            if (borrow) {
                double bound = 0.;
                for (std::size_t i = start; i < start + 8; ++i) {
                    const auto value = maximum(a.row(first_row + i));
                    if (!std::isfinite(value)) {
                        bound = std::numeric_limits<double>::infinity();
                        break;
                    }
                    bound = std::max(bound, value);
                }
                peaks[ticket - right_jobs] = {0., bound};
                return;
            }
            for (std::size_t i = start; i < start + 8; ++i) {
                auto* dst = left + i * stride;
                if (i < m) peak.copy(dst, a.row(first_row + i).data(), k);
                else std::fill_n(dst, k, 0.);
                if (eligible) std::fill(dst + k, dst + round_up(k, 8), 0.);
            }
            record(ticket - right_jobs, peak);
        }
    };
    enum class Mode { fallback, zero, product };
    Mode mode = Mode::fallback;
    Guard guard{};
    const auto regular = choose_kernel<T>();
    auto direct = choose_kernel<float>();
    FixedGrid fixed{};
    Kernel paired = paired_kernel;
#ifdef RADIX_HAS_AVX512
    if (backend::avx512_enabled()) paired = paired512;
#endif

    bool exact_grid = false;
    bool exact_blocks = false;
    bool exact_parts = false;
    bool all_pairs = false;
    const double* scales = nullptr;
    const auto prepare = [&]() noexcept {
        const auto mid = peaks.data() + row_blocks;
        const auto x = bounds(peaks.data(), mid), y = bounds(mid, peaks.data() + peaks.size());
        const auto lhs = x.magnitude(), rhs = y.magnitude();
        if (!std::isfinite(lhs) || !std::isfinite(rhs)) return;
        if (lhs == 0 || rhs == 0) {
            mode = Mode::zero;
            return;
        }
        if (lhs > 0x1p450 || rhs > 0x1p450 || lhs < 0x1p-450 || rhs < 0x1p-450) return;
        if (source == LeftMode::general) {
            // A sample can select the ordinary kernel, never certify it.
            // Both sides were fully scanned. Let wide exponents retry
            // with the usual row/column scaling and grid checks.
            if (lhs >= 16. || rhs >= 16. || lhs < 0.5 || rhs < 0.5) return;
            guard = Guard::blocked(k, std::ilogb(lhs * rhs) + 1);
        } else if (eligible) {
            // The measured grid widths need not split the bit budget evenly.
            const int bits = x.grid.bits + y.grid.bits;
            exact_grid = bits <= budget;
            exact_blocks = !exact_grid && bits <= 49;
            // Each merge residual is a multiple of 2^-bits. For the
            // paired path the shared products also need 2p and 2q bits.
            // At k <= 2^14 there are < 2^15 residuals, each <= 2^-36
            // (B <= 2^17). On a 2^-72 grid even their absolute sum fits
            // in 51 bits. This includes every intermediate low sum.
            exact_parts = exact_blocks || (x.grid.bits <= 36 && y.grid.bits <= 36);
            if (!exact_grid && !exact_blocks) {
                // A mixed grid can need corrections from either operand.
                for (std::size_t i = 0; i < peaks.size(); ++i)
                    if (2 * peaks[i].grid.bits <= budget) correct(i);
            }
            all_pairs = (x.grid.mask & y.grid.mask) != 0;
            if (x.grid.scaled || y.grid.scaled) scales = pairs.scales;
            guard = exact_blocks ? Guard::grid_blocks(k, bits) :
                Guard::blocked(k, x.grid.headroom + y.grid.headroom);
            if (exact_blocks) {
                // Keep the compensated merge out of the binary32 loop.
                direct = panel_kernel<false, false, true>;
#ifdef RADIX_HAS_AVX512
                if (backend::avx512_enabled()) direct = grid512;
#endif
            }
#ifdef RADIX_HAS_VNNI
            if (exact_grid && backend::vnni_enabled())
                fixed = FixedGrid::make(x.grid.bits, y.grid.bits);
            if (fixed.depth) {
                direct = fixed.left_shift ? fixed_left512 : fixed.right_shift ? fixed_right512 : fixed512;
                scales = pairs.scales;
            }
#endif
        } else {
            exact_grid = k >= 32 && on_grid(left, m, k, stride, lhs, budget / 2) &&
                         on_grid(right, 1, padded_n * k, 0, rhs, budget - budget / 2);
            if constexpr (std::same_as<T, double>)
                guard = Guard::blocked(k, std::ilogb(lhs * rhs) + 1);
            else
                guard = Guard::make<T>(lhs * rhs, k);
        }
        mode = Mode::product;
    };
    // A full single-precision tile fits at depth 64. Avoid splitting
    // the same panels across extra tasks on small square products.
    const bool compact = std::same_as<T, float> && k <= 128;
    const auto height = m < 64 || (m == 64 && !compact) ? 16u : mc;
    const auto width = n < 64 || (n == 64 && !compact) ? panel_cols : nc;
    const auto across = (n + width - 1) / width;
    const auto down = (m + height - 1) / height;
    constexpr std::size_t grain = std::same_as<T, float> ? 196608 : 147456;
    const auto threads = m * n / std::max<std::size_t>(1, grain / k);
    const auto tiles = across * down;
    const auto participants = std::min({threads, tiles, thread_limit()});
    // Keep full cache tiles in the bulk. As the queue drains, give a
    // delayed worker fewer rows and, for long reductions, fewer panels.
    const auto split = participants > 1 && height == mc && (tiles >= 2 * participants || eligible || borrow)
        ? tiles - participants : tiles;
    const auto tail_width = (eligible || borrow) && k >= 512 ?
        std::min(width, k >= 1024 ? panel_cols : 2 * panel_cols) : width;
    const auto groups = width / tail_width;
    const auto tasks = split + 4 * groups * (tiles - split);
    const auto compute = [&](std::size_t ticket) {
        const auto tail = ticket < split ? 0 : ticket - split;
        const auto index = ticket < split ? ticket : split + tail / (4 * groups);
        const auto offset = tail % 4 * 8;
        // Reuse the wider B panels on long products. For shorter
        // reductions, keep the left rows hot and write contiguous tiles.
        const bool vertical = k >= (std::same_as<T, double> ? 512 : 768);
        const auto row = (vertical ? index % down : index / across) * height + offset;
        if (row >= m) return;
        const auto col = (vertical ? index / down : index % across) * width + tail / 4 % groups * tail_width;
        if (col >= n) return;
        const auto rows = std::min(ticket < split ? height : 8, m - row);
        const auto cols = std::min(ticket < split ? width : tail_width, n - col);
        const auto run = [&](std::size_t r, std::size_t c, std::size_t nr, std::size_t nw,
                             bool exact, bool can_pair) {
            const bool use_pair = !exact && !exact_blocks && can_pair;
            const auto output = exact ? Output::direct :
                exact_parts ? Output::exact_parts : Output::guarded;
            compute_tile(a, b, result, first_row + r, first_col + c, nr, nw,
                         input + r * stride, right + c * k, stride,
                         (exact || exact_blocks) ? direct : (use_pair ? paired : regular),
                         use_pair ? pairs.guard : guard, output,
                         use_pair ? &pairs : nullptr, r, padded_m + c, scales, fixed);
        };
        if (!eligible || exact_grid || exact_blocks || all_pairs) {
            run(row, col, rows, cols, exact_grid, all_pairs);
            return;
        }
        // No global proof. Keep homogeneous tiles whole, splitting only
        // those straddling incompatible panels. A rejected entry affects
        // at most its eight rows or sixteen columns.
        const auto* x = peaks.data() + row / 8;
        const auto* y = peaks.data() + row_blocks + col / panel_cols;
        const auto nx = (rows + 7) / 8, ny = (cols + panel_cols - 1) / panel_cols;
        unsigned left_mask = 0, right_mask = 0;
        for (std::size_t i = 0; i < nx; ++i) left_mask |= x[i].grid.mask;
        for (std::size_t j = 0; j < ny; ++j) right_mask |= y[j].grid.mask;
        if (!(left_mask & right_mask)) {
            run(row, col, rows, cols, false, false);
            return;
        }
        const auto gx = bounds(x, x + nx).grid, gy = bounds(y, y + ny).grid;
        if (gx.mask & gy.mask) {
            run(row, col, rows, cols, gx.bits + gy.bits <= budget, true);
            return;
        }
        for (std::size_t i = 0; i < rows; i += 8) {
            for (std::size_t j = 0; j < cols; j += panel_cols) {
                const auto a_grid = x[i / 8].grid, b_grid = y[j / panel_cols].grid;
                run(row + i, col + j, std::min<std::size_t>(8, rows - i), std::min(panel_cols, cols - j),
                    a_grid.bits + b_grid.bits <= budget, (a_grid.mask & b_grid.mask) != 0);
            }
        }
    };
    // Conversion writes only into this task's input panel. It can
    // start once the global grid has been proved and must finish before
    // any output block reads the new representation.
    const auto convert = [&](std::size_t t) noexcept {
        if (t < row_blocks) {
            fixed.rows(left + 8 * t * stride, stride, k, pairs.scales + 8 * t);
        } else {
            const auto j = (t - row_blocks) * panel_cols;
            fixed.columns(right + j * k, k, pairs.scales + padded_m + j);
        }
    };
    if (participants > 1 && (m + n) * k >= 65536) {
        alignas(64) Phase packed{jobs};
        alignas(64) Phase converted{peaks.size()};
        alignas(64) std::atomic<std::size_t> next_panel{};
        execution::parallel_for(jobs + tasks, participants, [&](std::size_t t) {
            if (t < jobs) {
                // Start the strided, wider right panels first. Leave
                // shorter contiguous row jobs to drain the packing queue.
                pack(t);
                packed.complete(prepare);
                return;
            }
            packed.wait();
            if (mode != Mode::product) return;
            // Keep the same workers for the optional conversion. A single
            // worker can finish the queue if the OS delays all the others.
            if (fixed.depth && !converted.ready.load(std::memory_order_acquire)) {
                for (;;) {
                    const auto index = next_panel.fetch_add(1, std::memory_order_relaxed);
                    if (index >= peaks.size()) break;
                    convert(index);
                    converted.complete([] {});
                }
                converted.wait();
            }
            compute(t - jobs);
        });
    } else {
        for (std::size_t i = 0; i < jobs; ++i) pack(i);
        prepare();
        if (fixed.depth)
            for (std::size_t i = 0; i < peaks.size(); ++i) convert(i);
        if (mode == Mode::product) execution::parallel_for(tasks, participants, compute);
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
    constexpr std::size_t max_depth = 16384;
    if (k > max_depth) return false;

    // Budget in doubles, including row padding. Round slab limits down to
    // whole tiles. Give any space saved on a narrow axis to the other one.
    constexpr std::size_t capacity = 3 * 1024 * 1024;
    static_assert(mc * (max_depth + 8) <= capacity / 2 && nc * max_depth <= capacity / 2);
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
    const auto partition = [&](std::size_t height, std::size_t width, LeftMode source) {
        try {
            const auto lhs = source == LeftMode::pack ? round_up(height, 8) * stride : 0;
            const auto panels = round_up(width, panel_cols) / panel_cols;
            // At most eight independent peak slots per B panel when
            // splitting long general products across the team.
            const auto slots = source == LeftMode::general && k >= 2048 ? 8 * panels : panels;
            scratch.reserve(lhs + round_up(width, panel_cols) * k, (height + 7) / 8 + slots);
            if constexpr (std::same_as<T, double>) {
                const auto count = 3 * (round_up(height, 8) + round_up(width, panel_cols));
                if (source != LeftMode::general && PairFactors::eligible(height, width, k) &&
                    scratch.factors.size() < count)
                    scratch.factors = memory::detail::BufferAccess::output<double>(count);
            }
        } catch (const std::bad_alloc&) {
            return false;
        }
        for (std::size_t j = 0; j < n; j += width) {
            for (std::size_t i = 0; i < m; i += height) {
                if (!packed_product(a, b, result, i, j, std::min(m - i, height),
                                    std::min(n - j, width), scratch, source)) return false;
            }
        }
        return true;
    };
    if constexpr (std::same_as<T, double>) {
        // Without row padding or scaling, all the workspace can go to
        // B. A short probe only decides which full check to try first.
        if (m % 8 == 0 && m >= 96 && n >= 96 && k >= 256) {
            const auto extent = capacity / k / nc * nc;
            LeftMode source = LeftMode::pack;
            const auto* first = a.row(0).data();
            if ((panel::irregular(first, true) || panel::irregular(a.row(1).data(), true)) &&
                (panel::irregular(b.row(0).data(), true) || panel::irregular(b.row(1).data(), true))) {
                source = LeftMode::general;
            } else if (k % 4 == 0 && panel::unit_grid(first, 8) &&
                       panel::unit_grid(b.row(0).data(), 8) && !on_grid(first, 1, 8, 0, 0.5, 49)) {
                source = LeftMode::unit;
            }
            // Borrowed rows need no packed storage. Allow up to 192 KiB
            // of row factors before repacking B for another row slab.
            constexpr std::size_t factor_rows = 192 * 1024 / (3 * sizeof(double));
            const auto height = std::min(m, std::max(extent, factor_rows));
            if (source != LeftMode::pack && partition(height, std::min(n, extent), source))
                return true;
        }
    }
    return partition(rows, cols, LeftMode::pack);
}

template bool gemm(MatrixView<float>, MatrixView<float>, Matrix<float>&);
template bool gemm(MatrixView<double>, MatrixView<double>, Matrix<double>&);

}  // namespace radix::linalg::detail::simd
