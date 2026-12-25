#include <radix/linalg.hpp>
#include <radix/core/backend.hpp>
#include <radix/core/constants.hpp>
#include <radix/elementary.hpp>
#include "kernels/dispatch.hpp"
#include "backend/simd/features.hpp"
#include <radix/core/execution.hpp>

#include <algorithm>
#include <array>
#include <cmath>

namespace radix::linalg {
namespace {

// Chunk boundaries and merge order are independent of the worker count.
template<Real T, class Fn>
RADIX_COLD auto parallel_reduce(VectorView<T> x, const Fn& block) {
    constexpr std::size_t grain = 32768;
    const auto chunks = std::min<std::size_t>(64, x.size() / grain);
    using Partial = decltype(block(x, 0));
    std::array<Partial, 64> partials;
    const auto length = x.size() / chunks;
    execution::parallel_for(chunks, chunks, [&](std::size_t i) {
        const auto first = length * i;
        const auto count = i + 1 == chunks ? x.size() - first : length;
        partials[i] = block(x.subspan(first, count), first);
    });
    Partial result;
    for (std::size_t i = 0; i < chunks; ++i) result.merge(partials[i]);
    return result;
}

template<Real T, class Fn>
RADIX_KERNEL_INLINE auto reduce(VectorView<T> x, const Fn& block) {
    // Keep the partial-sum scratch and worker setup off the short-call frame.
    if (x.size() < 65536) return block(x, 0);
    return parallel_reduce(x, block);
}

#ifdef RADIX_HAS_FMA
struct ScaledSquares {
    detail::Accumulator<double> total;
    int exponent{-1022};
    bool special{};

    void merge(ScaledSquares other) noexcept {
        special |= other.special;
        const auto scale = std::max(exponent, other.exponent);
        total.rescale(2 * (exponent - scale));
        other.total.rescale(2 * (other.exponent - scale));
        total.merge(other.total);
        exponent = scale;
    }
};
#endif

template<Real T>
T scalar_norm(VectorView<T> x) noexcept {
    T largest{};
    bool nan = false;
    for (T v : x) {
        if (std::isinf(v)) return constants::infinity<T>;
        nan |= std::isnan(v);
        largest = std::max(largest, std::abs(v));
    }
    if (nan) return constants::quiet_nan<T>;
    if (largest == 0) return T{0};
    const int exponent = std::ilogb(largest);
    detail::Accumulator<double> squares;
    for (T v : x) {
        const double t = std::scalbn(static_cast<double>(v), -exponent);
        squares.product(t, t);
    }
    return static_cast<T>(std::scalbn(elementary::sqrt(squares.approximate()), exponent));
}

}  // namespace

template<Real T>
T sum(VectorView<T> x) {
    if (x.size() < 2) return x.empty() ? T{0} : T{0} + x[0];
    const auto result = reduce(x, [](VectorView<T> chunk, std::size_t) {
#ifdef RADIX_HAS_AVX512
        if constexpr (std::same_as<T, double>) {
            if (chunk.size() >= 128 && backend::avx512_enabled())
                return detail::simd::reduce512<false>(chunk, VectorView<T>{});
        }
#endif
#ifdef RADIX_HAS_FMA
        if (chunk.size() >= 4 && backend::fma_enabled()) return detail::simd::sum(chunk);
#endif
        detail::Accumulator<T> partial;
        for (T v : chunk) partial.add(v);
        return partial;
    });
    return result.finish(x.size(), [&](std::size_t i) { return std::pair{x[i], T{1}}; });
}

template<Real T>
T dot(VectorView<T> a, VectorView<T> b) {
    if (a.size() != b.size()) throw ShapeError("dot requires equal vector lengths");
    if (a.empty()) return T{0};
    if (a.size() == 1) {
        const T p = a[0] * b[0];
        return a[0] == 0 || b[0] == 0 ? T{0} + p : p;
    }
    const auto result = reduce(a, [&](VectorView<T> chunk, std::size_t first) {
        const auto y = b.subspan(first, chunk.size());
#ifdef RADIX_HAS_AVX512
        if constexpr (std::same_as<T, double>) {
            if (chunk.size() >= 128 && backend::avx512_enabled())
                return detail::simd::reduce512<true>(chunk, y);
        }
#endif
#ifdef RADIX_HAS_FMA
        if (chunk.size() >= 4 && backend::fma_enabled()) return detail::simd::dot(chunk, y);
#endif
        detail::Accumulator<T> partial;
        for (std::size_t i = 0; i < chunk.size(); ++i) partial.product(chunk[i], y[i]);
        return partial;
    });
    return result.finish(a.size(), [&](std::size_t i) { return std::pair{a[i], b[i]}; });
}

template<Real T>
T norm(VectorView<T> x) noexcept {
    if (x.size() < 2) return x.empty() ? T{0} : std::abs(x[0]);
#ifdef RADIX_HAS_FMA
    if (x.size() >= 4 && backend::fma_enabled()) {
        try {
            auto fast = detail::simd::norm256<T>;
#ifdef RADIX_HAS_AVX512
            if (backend::avx512_enabled()) fast = detail::simd::norm512<T>;
#endif
            if constexpr (std::same_as<T, float>) {
                if (x.size() >= 64) {
                    const auto total = reduce(x, [fast](VectorView<T> chunk, std::size_t) {
                        return fast(chunk, 1.);
                    }).approximate();
                    if (std::isfinite(total)) {
                        const auto root = elementary::sqrt(total);
                        // At most 256 serial FMAs in a 4096-element block,
                        // plus horizontal folds, tails and partial merges.
                        // All squares are nonnegative. Cover the error of
                        // computing the root and its interval endpoints too.
                        const auto radius = root * ((double(x.size() / 4096) + 384.) * 0x1p-51);
                        const auto lo = static_cast<float>(root - radius);
                        const auto hi = static_cast<float>(root + radius);
                        if (lo == hi) return lo;
                    }
                }
                // Even a size_t-sized sum of binary32 squares fits in binary64.
                const auto total = reduce(x, [](VectorView<T> chunk, std::size_t) {
                    return detail::simd::squares(chunk, 1.);
                }).approximate();
                if (std::isfinite(total)) return static_cast<T>(elementary::sqrt(total));
            } else {
                // Find each scale on the same worker that reads the squares.
                // Reconcile scales in fixed chunk order before taking the root.
                const auto result = reduce(x, [fast](VectorView<T> chunk, std::size_t) {
                    ScaledSquares block;
#ifdef RADIX_HAS_AVX512
                    // Ask for a checked one-pass sum on ordinary magnitudes.
                    // On small totals the relative error of this fixed bias
                    // would grow. Retry with the actual scale in that case.
                    if (chunk.size() >= 128 && chunk.size() % 32 == 0 && backend::avx512_enabled()) {
                        auto trial = detail::simd::norm512(chunk, 0.);
                        if (const auto s = trial.approximate(); s >= double(chunk.size()) / 4096 &&
                                                               std::isfinite(s)) {
                            block.exponent = 0;
                            block.total = trial;
                            return block;
                        }
                    }
#endif
                    const auto largest = detail::simd::maximum(chunk);
                    if (!std::isfinite(largest)) block.special = true;
                    else if (largest != 0) {
                        if (largest >= 0x1p-400 && largest <= 0x1p400) {
                            block.exponent = 0;
                            block.total = chunk.size() >= 64 ? fast(chunk, largest) : detail::simd::squares(chunk, 1.);
                        } else {
                            block.exponent = std::clamp(std::ilogb(largest), -1022, 1022);
                            block.total = detail::simd::squares(chunk, std::scalbn(1., -block.exponent));
                        }
                    }
                    return block;
                });
                if (!result.special) {
                    const auto root = elementary::sqrt(result.total.approximate());
                    return result.exponent == 0 ? root : std::scalbn(root, result.exponent);
                }
            }
        } catch (const std::bad_alloc&) {
            // The nonthrowing norm remains usable without worker storage.
        }
    }
#endif
    return scalar_norm(x);
}

template float sum(VectorView<float>);
template double sum(VectorView<double>);
template float norm(VectorView<float>) noexcept;
template double norm(VectorView<double>) noexcept;
template float dot(VectorView<float>, VectorView<float>);
template double dot(VectorView<double>, VectorView<double>);

}  // namespace radix::linalg
