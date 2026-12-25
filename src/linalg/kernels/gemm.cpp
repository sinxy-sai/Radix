#include "dispatch.hpp"
#include "registers.hpp"
#include "guard.hpp"
#include "pairs.hpp"
#include "panel.hpp"
#include "fixed.hpp"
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
        for (int i = 0; i < 64; ++i) {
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

template<Real T>
void compute_tile(MatrixView<T> a, MatrixView<T> b, Matrix<T>& result,
                  std::size_t row, std::size_t col, std::size_t rows, std::size_t cols,
                  const double* left, const double* right, std::size_t stride, Kernel kernel,
                  Guard guard, bool exact_grid, const PairFactors* factors,
                  std::size_t factor_row, std::size_t factor_col, const double* scales, std::size_t fixed_depth) {
    alignas(64) double high[mc * nc], low[mc * nc];
    const auto k = a.cols();
    const auto depth = fixed_depth ? fixed_depth : (std::same_as<T, float> ? single_depth : kc);
    const auto limit = fixed_depth ? round_up(k, 2) : k;
    static_assert(kc % 2 == 0);
    if constexpr (std::same_as<T, double>) {
        if (factors) factors->seed(high, low, factor_row, factor_col, rows, cols);
    }
    for (std::size_t start = 0; start < limit; start += depth) {
        const auto n = std::min(depth, limit - start);
        // Four signed 16-bit coefficients occupy one double in the workspace.
        const auto offset = fixed_depth ? start / 4 : start;
        for (std::size_t j = 0; j < cols; j += panel_cols) {
            kernel({left + offset, right + j * k + offset * panel_cols, high + j, low + j,
                    stride, rows, n, guard.bias, start == 0 && !factors});
        }
    }
    for (std::size_t i = 0; i < rows; ++i) {
        if (exact_grid) {
            T* out = result.data() + (row + i) * b.cols() + col;
            // The widened sum is exact, even at a binary32 midpoint.
            // A single final conversion suffices, including for signed underflow.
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

// Each task covers the full reduction dimension. Scheduling never changes
// a cell's panel classification, accumulation order or rounding policy.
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
    const bool eligible = std::same_as<T, double> && PairFactors::eligible(m, n, k);
    const auto pairs = eligible ? PairFactors::make(scratch.factors.data(), padded_m + padded_n, k)
                                : PairFactors{};
    const auto budget = 53 - static_cast<int>(std::bit_width(k - 1));
    const auto correct = [&](std::size_t index) noexcept {
        if (index < row_blocks) {
            const auto start = 8 * index;
            for (std::size_t i = start; i < start + 8; ++i) pairs.row(i, left + i * stride, k);
        } else {
            const auto start = (index - row_blocks) * panel_cols;
            pairs.panel(padded_m + start, right + start * k, k);
        }
    };
    const auto pack = [&](std::size_t index) noexcept {
        Peak peak;
        const bool lhs = index < row_blocks;
        const auto start = lhs ? index * 8 : (index - row_blocks) * panel_cols;
        double* data = lhs ? left + start * stride : right + start * k;
        if (lhs) {
            for (std::size_t i = 0; i < 8; ++i) {
                auto* dst = data + i * stride;
                if (start + i < m) peak.copy(dst, a.row(first_row + start + i).data(), k);
                else std::fill_n(dst, k, 0.);
                if (eligible) std::fill(dst + k, dst + round_up(k, 8), 0.);
            }
        } else {
            const auto width = std::min(panel_cols, n - start);
            auto* p = data;
            for (std::size_t t = 0; t < k; ++t, p += panel_cols) {
                peak.copy(p, b.row(t).data() + first_col + start, width);
                std::fill(p + width, p + panel_cols, 0.);
            }
        }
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
        if (eligible) {
            // The measured grid widths need not split the bit budget evenly.
            exact_grid = x.grid.bits + y.grid.bits <= budget;
            if (!exact_grid) {
                // A mixed grid can need corrections from either operand.
                for (std::size_t i = 0; i < peaks.size(); ++i)
                    if (2 * peaks[i].grid.bits <= budget) correct(i);
            }
            all_pairs = (x.grid.mask & y.grid.mask) != 0;
            if (x.grid.scaled || y.grid.scaled) scales = pairs.scales;
            guard = Guard::normalized(k, false, x.grid.headroom + y.grid.headroom);
#ifdef RADIX_HAS_VNNI
            // At least sixteen terms per signed 32-bit accumulation.
            if (exact_grid && x.grid.bits <= 15 && y.grid.bits <= 15 &&
                x.grid.bits + y.grid.bits <= 27 && backend::vnni_enabled()) {
                fixed = FixedGrid::make(x.grid.bits, y.grid.bits);
                direct = fixed512;
                scales = pairs.scales;
            }
#endif
        } else {
            exact_grid = k >= 32 && on_grid(left, m, k, stride, lhs, budget / 2) &&
                         on_grid(right, 1, padded_n * k, 0, rhs, budget - budget / 2);
            guard = Guard::make<T>(lhs * rhs, k);
        }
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
    // Keep full cache tiles in the bulk. As the queue drains, give a
    // delayed worker fewer rows and, for long reductions, fewer panels.
    const auto split = participants > 1 && height == mc && (tiles >= 2 * participants || eligible)
        ? tiles - participants : tiles;
    const auto tail_width = eligible && k >= 512 ? (k >= 1024 ? panel_cols : 2 * panel_cols) : width;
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
            const bool use_pair = !exact && can_pair;
            compute_tile(a, b, result, first_row + r, first_col + c, nr, nw,
                         left + r * stride, right + c * k, stride,
                         exact ? direct : (use_pair ? paired : regular),
                         use_pair ? pairs.guard : guard, exact,
                         use_pair ? &pairs : nullptr, r, padded_m + c, scales, fixed.depth);
        };
        if (!eligible || exact_grid || all_pairs) {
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
        Phase packed{peaks.size()}, converted{peaks.size()};
        std::atomic<std::size_t> next_panel{};
        parallel_for(peaks.size() + tasks, participants, [&](std::size_t t) {
            if (t < peaks.size()) {
                // Start the strided, wider right panels first. Leave
                // shorter contiguous row jobs to drain the packing queue.
                pack(t < panels ? row_blocks + t : t - panels);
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
            compute(t - peaks.size());
        });
    } else {
        for (std::size_t i = 0; i < peaks.size(); ++i) pack(i);
        prepare();
        if (fixed.depth)
            for (std::size_t i = 0; i < peaks.size(); ++i) convert(i);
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
        if constexpr (std::same_as<T, double>) {
            const auto count = 3 * (round_up(rows, 8) + round_up(cols, panel_cols));
            if (PairFactors::eligible(rows, cols, k) && scratch.factors.size() < count)
                scratch.factors = memory::detail::BufferAccess::output<double>(count);
        }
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
