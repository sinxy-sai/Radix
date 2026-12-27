#include "arithmetic/predicates.hpp"
#include "core/backend/simd/stream.hpp"
#include "core/backend/simd/real256.hpp"

#include <array>
#include <cstring>
#include <limits>

namespace radix::arithmetic::detail {
namespace {
using backend::Op;
using backend::avx2::RealLanes;

// Expand a movemask to four or eight canonical bytes in lane order.
constexpr auto bytes = [] {
    std::array<std::uint64_t, 256> table{};
    for (unsigned mask = 0; mask < 256; ++mask)
        for (unsigned i = 0; i < 8; ++i) table[mask] |= std::uint64_t((mask >> i) & 1) << (8 * i);
    return table;
}();

template <Real T> auto load(VectorView<T> values, std::size_t i) {
    using V = RealLanes<T>;
    return values.size() == 1 ? V::splat(values[0]) : V::load(values.data() + i);
}

__m256i falses(MaskInput m, std::size_t i) {
    const auto v = m.size() == 1 ? _mm256_set1_epi8(static_cast<char>(m[0]))
                                 : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m.data() + i));
    return _mm256_cmpeq_epi8(v, _mm256_setzero_si256());
}
} // namespace

template <Real T> std::size_t compare256(Op op, VectorView<T> x, VectorView<T> y, MaskOutput out) noexcept {
    using V = RealLanes<T>;
    constexpr std::size_t lanes = 32 / sizeof(T);
    const auto end = out.size() / lanes * lanes;
    auto apply = [&](auto test) {
        for (std::size_t i = 0; i < end; i += lanes) {
            const auto m = V::mask(test(load(x, i), load(y, i)));
            std::memcpy(out.data() + i, &bytes[m], lanes);
        }
        return end;
    };
    switch (op) {
        case Op::isfinite:
            return apply([](auto a, auto) {
                return V::template cmp<_CMP_LT_OQ>(V::abs(a), V::splat(std::numeric_limits<T>::infinity()));
            });
        case Op::isinf:
            return apply([](auto a, auto) {
                return V::template cmp<_CMP_EQ_OQ>(V::abs(a), V::splat(std::numeric_limits<T>::infinity()));
            });
        case Op::isnan:
            return apply([](auto a, auto) { return V::template cmp<_CMP_UNORD_Q>(a, a); });
        case Op::signbit:
            return apply([](auto a, auto) { return a; });
        case Op::equal:
            return apply(V::template cmp<_CMP_EQ_OQ>);
        case Op::not_equal:
            return apply(V::template cmp<_CMP_NEQ_UQ>);
        case Op::less:
            return apply(V::template cmp<_CMP_LT_OQ>);
        case Op::less_equal:
            return apply(V::template cmp<_CMP_LE_OQ>);
        case Op::greater:
            return apply(V::template cmp<_CMP_GT_OQ>);
        case Op::greater_equal:
            return apply(V::template cmp<_CMP_GE_OQ>);
        default:
            return 0;
    }
}

std::size_t logical256(Op op, MaskInput x, MaskInput y, MaskOutput out) noexcept {
    const auto end = out.size() / 32 * 32;
    const auto one = _mm256_set1_epi8(1);
    for (std::size_t i = 0; i < end; i += 32) {
        const auto a = falses(x, i), b = falses(y, i);
        const auto mask = op == Op::logical_and   ? _mm256_andnot_si256(_mm256_or_si256(a, b), one)
                          : op == Op::logical_or  ? _mm256_andnot_si256(_mm256_and_si256(a, b), one)
                          : op == Op::logical_xor ? _mm256_and_si256(_mm256_xor_si256(a, b), one)
                                                  : _mm256_and_si256(a, one);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.data() + i), mask);
    }
    return end;
}

template <Real T>
std::size_t select256(MaskInput mask, VectorView<T> x, VectorView<T> y, std::span<T> out) noexcept {
    using V = RealLanes<T>;
    constexpr std::size_t lanes = 32 / sizeof(T);
    const auto end = out.size() / lanes * lanes;
    if (mask.size() == 1) {
        const auto src = mask[0] != std::byte{} ? x : y;
        for (std::size_t i = 0; i < end; i += lanes) V::store(out.data() + i, load(src, i));
        return end;
    }
    backend::simd::stream_groups<lanes>(end, out, x, y, [&](std::size_t i) {
        // Read just the bytes for this register. A partial write to a
        // 64-bit scratch slot followed by a full-width reload stalls.
        const auto packed = [&] {
            if constexpr (lanes == 8)
                return _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mask.data() + i));
            else
                return _mm_loadu_si32(mask.data() + i);
        }();
        const auto test = _mm_cmpeq_epi8(packed, _mm_setzero_si128());
        typename V::V negative;
        if constexpr (std::same_as<T, float>)
            negative = _mm256_castsi256_ps(_mm256_cvtepi8_epi32(test));
        else
            negative = _mm256_castsi256_pd(_mm256_cvtepi8_epi64(test));
        V::store(out.data() + i, V::choose(negative, load(y, i), load(x, i)));
    });
    return end;
}

template std::size_t compare256(Op, VectorView<float>, VectorView<float>, MaskOutput) noexcept;
template std::size_t compare256(Op, VectorView<double>, VectorView<double>, MaskOutput) noexcept;
template std::size_t select256(MaskInput, VectorView<float>, VectorView<float>, std::span<float>) noexcept;
template std::size_t select256(MaskInput, VectorView<double>, VectorView<double>, std::span<double>) noexcept;

} // namespace radix::arithmetic::detail
