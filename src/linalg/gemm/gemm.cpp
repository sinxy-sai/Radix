#include <radix/core/execution.hpp>
#include "policy.hpp"
#include "symmetry.hpp"
#include "tile.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <new>

namespace radix::linalg::detail::simd {
namespace {

// Only the worker finishing the last ticket publishes the next phase.
// No dependency on how many workers the OS actually started.
struct Phase {
    std::atomic<std::size_t> remaining;
    std::atomic<bool> ready{false};

    template <class Fn> void complete(const Fn& publish) noexcept {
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

// A one-panel product never needs a workspace lease or a worker team.
template <Real T> bool small_product(const Operand<T>& a, const Operand<T>& b, std::span<T> result) {
    alignas(64) double left[8 * 16], right[16 * panel_cols], high[8 * nc], low[8 * nc];
    const auto m = a.rows(), n = b.cols(), k = a.cols();
    Peak lhs, rhs;
    for (std::size_t i = 0; i < m; ++i) lhs.copy(left + i * 16, a.at(i), k);
    for (std::size_t i = m; i < 8; ++i) std::fill_n(left + i * 16, k, 0.);
    for (std::size_t t = 0; t < k; ++t) {
        auto* p = right + t * panel_cols;
        rhs.copy(p, b.at(t), n);
        std::fill(p + n, p + panel_cols, 0.);
    }
    const double x = lhs.range().magnitude(), y = rhs.range().magnitude();
    if (x > 0x1p450 || y > 0x1p450 || x < 0x1p-450 || y < 0x1p-450) return false;
    const auto guard = Guard::make<T>(x * y, k);
    choose_kernel<T>()({left, right, high, low, 16, m, k, guard.bias, true});
    for (std::size_t i = 0; i < m; ++i) finish(a, b, result, i, 0, n, high + i * nc, low + i * nc, guard);
    return true;
}

// Each task covers the full reduction dimension. Scheduling never changes
// a cell's panel classification, accumulation order or rounding policy.
template <Real T>
bool packed_product(const Operand<T>& a, const Operand<T>& b, std::span<T> result, std::size_t first_row,
                    std::size_t first_col, std::size_t m, std::size_t n, Workspace& scratch, LeftMode source,
                    bool symmetric) {
    const PackedPanels<T> p(a, b, first_row, first_col, m, n, scratch, source);
    const auto k = p.k;
    const auto tiles = tile_plan<T>(m, n, k, p.eligible, p.borrow, execution::thread_limit());
    ProductPolicy<T> policy;
    const auto prepare = [&]() noexcept { policy.prepare(p); };
    const auto compute = [&](std::size_t ticket) {
        const auto tile = tiles.at(ticket, m, n);
        if (!tile.rows) return;
        policy.select(p, tile, [&](Tile block, Method method) {
            if (!symmetric) return compute_tile(p, policy, result, block, method);
            upper_panels(first_row + block.row, first_col + block.col, block.rows, block.cols,
                         [&](std::size_t offset, std::size_t h, std::size_t w) {
                             compute_tile(p, policy, result, {block.row, block.col + offset, h, w}, method);
                         });
        });
    };
    if (tiles.participants > 1 && (m + n) * k >= 4096) {
        alignas(64) Phase packed{p.jobs};
        alignas(64) Phase converted{p.peaks.size()};
        alignas(64) std::atomic<std::size_t> next_panel{};
        execution::parallel_for(p.jobs + tiles.tasks, tiles.participants, [&](std::size_t t) {
            if (t < p.jobs) {
                // Start the strided, wider right panels first. Leave
                // shorter contiguous row jobs to drain the packing queue.
                p.pack(t);
                packed.complete(prepare);
                return;
            }
            packed.wait();
            if (policy.mode != Mode::product) return;
            // Keep the same workers for the optional conversion. A single
            // worker can finish the queue if the OS delays all the others.
            if (policy.fixed.depth && !converted.ready.load(std::memory_order_acquire)) {
                for (;;) {
                    const auto index = next_panel.fetch_add(1, std::memory_order_relaxed);
                    if (index >= p.peaks.size()) break;
                    p.convert(policy.fixed, index);
                    converted.complete([] {});
                }
                converted.wait();
            }
            compute(t - p.jobs);
        });
    } else {
        for (std::size_t i = 0; i < p.jobs; ++i) p.pack(i);
        prepare();
        if (policy.fixed.depth)
            for (std::size_t i = 0; i < p.peaks.size(); ++i) p.convert(policy.fixed, i);
        if (policy.mode == Mode::product) execution::parallel_for(tiles.tasks, tiles.participants, compute);
    }
    if (policy.mode == Mode::zero) {
        for (std::size_t i = 0; i < m; ++i)
            std::fill_n(result.data() + (first_row + i) * b.cols() + first_col, n, T{0});
    }
    return policy.mode != Mode::fallback;
}

} // namespace

template <Real T> bool gemm(const Operand<T>& a, const Operand<T>& b, std::span<T> result) {
    const auto m = a.rows(), n = b.cols(), k = a.cols();
    const bool regular = a.contiguous_rows() && b.contiguous_rows();
    if (k > max_packed_depth) return false;
    const bool symmetric = transposes(a, b);
#ifdef RADIX_HAS_AVX512
    // Keep the short path on one worker. The ordinary planner can
    // distribute larger products and reuse the packed panels.
    if (a.contiguous_rows() && m <= 128 && n <= 128 && k <= 128 && n % 8 == 0 &&
        (m * n * k < 65536 || execution::thread_limit() == 1) && backend::use_avx512() &&
        direct512(a, b, result.data(), symmetric)) {
        if (symmetric) reflect_upper(result, m);
        return true;
    }
#endif
    if (regular && m <= 8 && n <= panel_cols && k <= 16) return small_product(a, b, result);
    const auto [stride, rows, cols] = packing_plan(m, n, k);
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
                if (symmetric && i >= j + std::min(n - j, width)) break;
                if (!packed_product(a, b, result, i, j, std::min(m - i, height), std::min(n - j, width),
                                    scratch, source, symmetric))
                    return false;
            }
        }
        if (symmetric) reflect_upper(result, m);
        return true;
    };
    if constexpr (std::same_as<T, double>) {
        // Without row padding or scaling, all the workspace can go to
        // B. A short probe only decides which full check to try first.
        if (a.contiguous_rows() && (b.contiguous_rows() || b.row_step == 1) && m % 8 == 0 && m >= 96 &&
            n >= 96 && k >= 256) {
            const auto extent = packing_capacity / k / nc * nc;
            LeftMode source = LeftMode::pack;
            const auto* first = a.at(0);
            if ((panel::irregular(first, true) || panel::irregular(a.at(1), true)) &&
                (panel::irregular(b.at(0), true) || panel::irregular(regular ? b.at(1) : b.at(0, 1), true))) {
                source = LeftMode::general;
            } else if (regular && k % 4 == 0 && panel::unit_grid(first, 8) && panel::unit_grid(b.at(0), 8) &&
                       !on_grid(first, 1, 8, 0, 0.5, 49)) {
                source = LeftMode::unit;
            }
            // Borrowed rows need no packed storage. Allow up to 192 KiB
            // of row factors before repacking B for another row slab.
            constexpr std::size_t factor_rows = 192 * 1024 / (3 * sizeof(double));
            const auto height = std::min(m, std::max(extent, factor_rows));
            if (source != LeftMode::pack && partition(height, std::min(n, extent), source)) return true;
        }
    }
    return partition(rows, cols, LeftMode::pack);
}

template bool gemm(const Operand<float>&, const Operand<float>&, std::span<float>);
template bool gemm(const Operand<double>&, const Operand<double>&, std::span<double>);

} // namespace radix::linalg::detail::simd
