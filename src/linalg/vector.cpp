#include <radix/linalg.hpp>
#include <radix/core/backend.hpp>
#include "core/numeric/squares.hpp"
#include "kernels/estimate.hpp"
#include "core/backend/simd/features.hpp"
#include <radix/core/execution.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace radix::linalg {
namespace {

// Chunk boundaries and merge order are independent of the worker count.
template <Real T, class Fn> RADIX_COLD auto parallel_reduce(VectorView<T> x, const Fn& block) {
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

template <Real T, class Fn> RADIX_KERNEL_INLINE auto reduce(VectorView<T> x, const Fn& block) {
    // Keep the partial-sum scratch and worker setup off the short-call frame.
    if (x.size() < 65536) return block(x, 0);
    return parallel_reduce(x, block);
}

#ifdef RADIX_HAS_FMA
// The widened products are exact. In each 4096-element block a lane
// performs at most 256 additions. Allow for the horizontal folds, block
// and chunk merges, and rounding of the root and interval endpoints.
inline double square_error(std::size_t n) noexcept {
    return (double(n / 4096) + 384.) * 0x1p-51;
}

inline detail::Accumulator<double> float_squares(VectorView<float> x) noexcept {
#ifdef RADIX_HAS_AVX512
    if (backend::use_avx512()) return detail::simd::norm512(x, 1.);
#endif
    return detail::simd::norm256(x, 1.);
}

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

using detail::VectorOp;

template <VectorOp Op, Real T> RADIX_COLD T replay_sum(VectorView<T> a, const detail::Accumulator<T>& sum) {
    const auto finish = [&](const detail::Accumulator<T>& value) {
        if constexpr (Op == VectorOp::mean)
            return value.finish_mean(a.size(), [&](std::size_t i) { return a[i]; });
        return value.finish(a.size(), [&](std::size_t i) { return std::pair{a[i], T{1}}; });
    };
#ifdef RADIX_HAS_FMA
    if (a.size() >= 32 && sum.lost() && backend::use_fma())
        if (const auto exact = detail::simd::grid_sum(a)) return finish(*exact);
#endif
    return finish(sum);
}

template <VectorOp Op, Real T> T reduce_vector(VectorView<T> a, VectorView<T> b) {
    constexpr bool dot = Op == VectorOp::dot;
    const auto result = reduce(a, [&](VectorView<T> chunk, std::size_t first) {
        const auto y = dot ? b.subspan(first, chunk.size()) : VectorView<T>{};
#ifdef RADIX_HAS_AVX512
        if constexpr (std::same_as<T, double>) {
            if (chunk.size() >= 8 && backend::use_avx512()) return detail::simd::reduce512<dot>(chunk, y);
        }
#endif
#ifdef RADIX_HAS_FMA
        if (chunk.size() >= 4 && backend::use_fma()) {
            if constexpr (!dot) return detail::simd::sum(chunk);
            if constexpr (std::same_as<T, float>) {
                if (chunk.size() >= 64 && chunk.data() == y.data()) {
                    const auto s = float_squares(chunk).approximate();
                    return detail::Accumulator<T>::bounded(s, 0., s * square_error(chunk.size()));
                }
            }
            return detail::simd::dot(chunk, y);
        }
#endif
        detail::Accumulator<T> partial;
        for (std::size_t i = 0; i < chunk.size(); ++i) {
            if constexpr (dot)
                partial.product(chunk[i], y[i]);
            else
                partial.add(chunk[i]);
        }
        return partial;
    });
    if constexpr (dot) {
#ifdef RADIX_HAS_FMA
        if constexpr (std::same_as<T, float>) {
            if (auto value = result.certified(a.size())) return *value;
            if (a.size() >= 64 && backend::use_fma()) return detail::simd::refine_dot(a, b);
        }
#endif
        return result.finish(a.size(), [&](std::size_t i) { return std::pair{a[i], b[i]}; });
    } else {
        const auto value =
            Op == VectorOp::mean ? result.certified_mean(a.size()) : result.certified(a.size());
        if (value) return *value;
        return replay_sum<Op>(a, result);
    }
}

template <VectorOp Op, Real T> RADIX_KERNEL_INLINE T vector_result(VectorView<T> a, VectorView<T> b = {}) {
    constexpr bool dot = Op == VectorOp::dot;
    if constexpr (std::same_as<T, float>) {
        if (a.size() < 16)
            if (auto r = detail::short_float<Op>(a, b)) return *r;
#ifdef RADIX_HAS_FMA
        if (a.size() <= detail::simd::single_block && (!dot || a.size() < 64 || a.data() != b.data()) &&
            backend::use_fma())
            return detail::simd::direct256<Op>(a, b);
#endif
    } else {
        if (a.size() <= 8) {
            if constexpr (!dot) {
                if (auto r = detail::short_double<Op>(a)) return *r;
            }
#ifdef RADIX_HAS_FMA
            else if (backend::use_fma())
                return detail::simd::short_dot(a, b);
#endif
        }
#ifdef RADIX_HAS_AVX512
        if (a.size() >= 8 && a.size() <= detail::simd::double_block && backend::use_avx512())
            return detail::simd::direct512<Op>(a, b);
#endif
    }
    return reduce_vector<Op>(a, b);
}
} // namespace

template <Real T> T mean(VectorView<T> x) {
    if (x.size() < 2) return x.empty() ? std::numeric_limits<T>::quiet_NaN() : T{0} + x[0];
    // midpoint avoids overflow and rounds once. Preserve underflow to
    // negative zero, but give a sum of signed zeros the additive identity.
    if (x.size() == 2) return x[0] == 0 && x[1] == 0 ? T{0} : std::midpoint(x[0], x[1]);
    return vector_result<VectorOp::mean>(x);
}

template <Real T> T sum(VectorView<T> x) {
    if (x.size() < 2) return x.empty() ? T{0} : T{0} + x[0];
    if (x.size() == 2) return T{0} + (x[0] + x[1]);
    return vector_result<VectorOp::sum>(x);
}

template <Real T> T dot(VectorView<T> a, VectorView<T> b) {
    if (a.size() != b.size()) throw ShapeError("dot requires equal vector lengths");
    if (a.empty()) return T{0};
    if (a.size() == 1) return detail::one_product(a[0], b[0]);
    return vector_result<VectorOp::dot>(a, b);
}

template <Real T> static T scaled_norm(VectorView<T> x) noexcept {
    const auto load = [&](std::size_t i) { return x[i]; };
#ifdef RADIX_HAS_FMA
    if (x.size() >= 4 && backend::use_fma()) {
        try {
            if constexpr (std::same_as<T, float>) {
                const auto estimate = reduce(x, [](VectorView<T> chunk, std::size_t) {
                                          return float_squares(chunk);
                                      }).approximate();
                if (radix::detail::is_finite(estimate)) {
                    const auto root = std::sqrt(estimate);
                    const auto radius = root * square_error(x.size());
                    const auto lo = static_cast<float>(root - radius);
                    const auto hi = static_cast<float>(root + radius);
                    if (lo == hi) return lo;
                }
                // Even a size_t-sized sum of binary32 squares fits in binary64.
                const auto total = reduce(
                    x, [](VectorView<T> chunk, std::size_t) { return detail::simd::squares(chunk, 1.); });
                if (auto root = numeric::rounded_root<T>(total, x.size())) return *root;
            } else {
                auto fast = detail::simd::norm256<T>;
#ifdef RADIX_HAS_AVX512
                if (backend::use_avx512()) fast = detail::simd::norm512<T>;
#endif
                // Find each scale on the same worker that reads the squares.
                // Reconcile scales in fixed chunk order before taking the root.
                const auto result = reduce(x, [fast](VectorView<T> chunk, std::size_t) {
                    ScaledSquares block;
                    // A failed high-word check requests an explicit scale.
                    auto trial = fast(chunk, 0.);
                    if (const auto s = trial.approximate(); s >= 0x1p-800 && s <= 0x1p880) {
                        block.exponent = 0;
                        block.total = trial;
                        return block;
                    }
                    const auto largest = detail::simd::maximum(chunk);
                    if (!radix::detail::is_finite(largest))
                        block.special = true;
                    else if (largest != 0) {
                        if (largest >= 0x1p-400 && largest <= 0x1p400) {
                            block.exponent = 0;
                            block.total =
                                chunk.size() >= 64 ? fast(chunk, largest) : detail::simd::squares(chunk, 1.);
                        } else {
                            block.exponent = std::clamp(std::ilogb(largest), -1022, 1022);
                            block.total = detail::simd::squares(chunk, std::scalbn(1., -block.exponent));
                        }
                    }
                    return block;
                });
                if (!result.special) {
                    if (result.total.approximate() == 0.) return T{};
                    if (auto root = numeric::rounded_root<T>(result.total, x.size(), result.exponent))
                        return *root;
                }
            }
            return numeric::exact_norm<T>(x.size(), load);
        } catch (const std::bad_alloc&) {
            // The nonthrowing norm remains usable without worker storage.
        }
    }
#endif
    return numeric::norm<T>(x.size(), load);
}

template <Real T> T norm(VectorView<T> x) noexcept {
    if (x.size() < 2) return x.empty() ? T{0} : std::abs(x[0]);
    if constexpr (std::same_as<T, double>) {
        if (x.size() == 2) {
#ifdef RADIX_HAS_FMA
            if (backend::use_fma()) return numeric::fused_hypot(x[0], x[1]);
#endif
            return numeric::exact_hypot(x[0], x[1]);
        }
    } else if (x.size() < 24) {
        return numeric::short_norm(x.size(), [&](std::size_t i) { return x[i]; });
    }
#ifdef RADIX_HAS_FMA
    if (x.size() <= detail::simd::norm_block && backend::use_fma()) {
#ifdef RADIX_HAS_AVX512
        const auto value =
            backend::use_avx512() ? detail::simd::norm_block512(x) : detail::simd::norm_block256(x);
#else
        const auto value = detail::simd::norm_block256(x);
#endif
        if constexpr (std::same_as<T, float>)
            return value;
        else if (value)
            return *value;
    }
#endif
    return scaled_norm(x);
}

template float mean(VectorView<float>);
template double mean(VectorView<double>);
template float sum(VectorView<float>);
template double sum(VectorView<double>);
template float norm(VectorView<float>) noexcept;
template double norm(VectorView<double>) noexcept;
template float dot(VectorView<float>, VectorView<float>);
template double dot(VectorView<double>, VectorView<double>);

} // namespace radix::linalg
