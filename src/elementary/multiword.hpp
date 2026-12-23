#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>

namespace radix::elementary::detail {

// Nonnegative, finite, base-2^32 floating point for interval endpoints.
// value = sum(word[i] * 2^(32*(scale+i))). Normalizing by whole words
// leaves 161..192 significant bits. No heap, subnormals or exponent bias.
// Round outward at each operation, including when alignment discards a word.
struct Multiword {
    using Word = std::uint32_t;
    using Long = std::uint64_t;
    static constexpr int width = 6;
    using Words = std::array<Word, width>;
    Words word{};
    int scale{};

    constexpr Multiword() = default;
    constexpr Multiword(Words w, int e) : word(w), scale(e) {}
    explicit Multiword(double x) noexcept {
        assert(x >= 0 && std::isfinite(x));
        if (!x) return;
        int e;
        const Long n = static_cast<Long>(std::ldexp(std::frexp(x, &e), 53));
        const int shift = (e-53) & 31;
        scale = (e-53-shift)/32 - (width-3);
        word[width-3] = static_cast<Word>(n << shift);
        word[width-2] = static_cast<Word>(n >> (32-shift));
        if (shift) word.back() = static_cast<Word>(n >> (64-shift));
        normalize();
    }

    bool zero() const noexcept { return word.back() == 0; }

    friend bool operator<(const Multiword& a, const Multiword& b) noexcept {
        if (a.zero() || b.zero()) return a.zero() && !b.zero();
        if (a.scale != b.scale) return a.scale < b.scale;
        for (int i = width-1; i >= 0; --i)
            if (a.word[i] != b.word[i]) return a.word[i] < b.word[i];
        return false;
    }

    void normalize() noexcept {
        int n = 0;
        while (n < width && word[width-1-n] == 0) ++n;
        if (n == width) { scale = 0; return; }
        if (!n) return;
        for (int i = width-1; i >= n; --i) word[i] = word[i-n];
        std::fill_n(word.begin(), n, 0);
        scale -= n;
    }

    void increment() noexcept {
        for (auto& w : word) if (++w) return;
        word.back() = 1;
        ++scale;
    }

    static Multiword add(const Multiword& a, const Multiword& b, bool up) noexcept {
        if (a.zero()) return b;
        if (b.zero()) return a;
        if (a.scale < b.scale) return add(b, a, up);
        const int n = std::min(width, a.scale-b.scale);
        Multiword r = a;
        Long carry = up && std::any_of(b.word.begin(), b.word.begin()+n, [](Word w) { return w != 0; });
        for (int i = 0; i < width; ++i) {
            carry += Long{a.word[i]} + (i+n < width ? b.word[i+n] : 0);
            r.word[i] = static_cast<Word>(carry);
            carry >>= 32;
        }
        if (carry) {
            const bool lost = r.word[0] != 0;
            for (int i = 1; i < width; ++i) r.word[i-1] = r.word[i];
            r.word.back() = 1;
            ++r.scale;
            if (up && lost) r.increment();
        }
        return r;
    }

    // Caller establishes a >= b. Round the aligned subtrahend in the
    // opposite direction, before cancellation and renormalization.
    static Multiword subtract(const Multiword& a, const Multiword& b, bool up) noexcept {
        if (b.zero()) return a;
        assert(!(a < b));
        const int n = std::min(width, a.scale-b.scale);
        Multiword r = a;
        Long borrow = !up && std::any_of(b.word.begin(), b.word.begin()+n, [](Word w) { return w != 0; });
        for (int i = 0; i < width; ++i) {
            const Long t = Long{a.word[i]} - (i+n < width ? b.word[i+n] : 0) - borrow;
            r.word[i] = static_cast<Word>(t);
            borrow = t >> 63;
        }
        r.normalize();
        return r;
    }

    static Multiword multiply(const Multiword& a, const Multiword& b, bool up) noexcept {
        if (a.zero() || b.zero()) return {};
        Word product[2*width]{};
        for (int i = 0; i < width; ++i) {
            if (!a.word[i]) continue;
            Long carry = 0;
            for (int j = 0; j < width; ++j) {
                carry += Long{a.word[i]} * b.word[j] + product[i+j];
                product[i+j] = static_cast<Word>(carry);
                carry >>= 32;
            }
            product[i+width] = static_cast<Word>(carry);
        }
        const int skip = width - (product[2*width-1] == 0);
        Multiword r;
        r.scale = a.scale + b.scale + skip;
        std::copy_n(product+skip, width, r.word.begin());
        if (up && std::any_of(product, product+skip, [](Word w) { return w != 0; })) r.increment();
        return r;
    }

    Multiword divide(Word d, bool up) const noexcept {
        Multiword r;
        r.scale = scale;
        Long rem = 0;
        for (int i = width-1; i >= 0; --i) {
            const Long v = (rem << 32) | word[i];
            r.word[i] = static_cast<Word>(v / d);
            rem = v % d;
        }
        if (up && rem) r.increment();
        r.normalize();
        return r;
    }

    // Newton's reciprocal iteration from a 53-bit seed. Certify the last
    // iterate using directed products, irrespective of convergence speed.
    static Multiword reciprocal(const Multiword& b, bool up) noexcept {
        assert(!b.zero());
        Multiword d = b;
        d.scale = 1-width;
        const Multiword one(1.), two(2.);
        Multiword t(1. / d.nearest());
        for (int i = 0; i < 2; ++i)
            t = multiply(t, subtract(two, multiply(d, t, true), false), false);
        // t <= 1/d because t0*(2-d*t0) <= 1/d for every t0.
        if (up) {
            const auto residual = subtract(one, multiply(d, t, false), true);
            // 1/d - t = residual/d <= residual as d >= 1.
            t = add(t, residual, true);
        }
        t.scale -= b.scale - d.scale;
        return t;
    }

    // The only conversion to binary64. Retain the guard and sticky bits
    // on the final grid, even when the result is subnormal or overflows.
    double nearest(int shift = 0) const noexcept {
        if (zero()) return 0.;
        const int length = width*32 - std::countl_zero(word.back());
        const int e = scale*32 + shift;
        if (length+e > 1024) return std::numeric_limits<double>::infinity();
        if (length+e < -1074) return 0.;
        const int drop = std::max(length-53, -1074-e);
        const int j = (drop-1)/32, s = (drop-1)%32;
        Long bits = word[j] >> s;
        if (j+1 < width) bits |= Long{word[j+1]} << (32-s);
        if (j+2 < width && s) bits |= Long{word[j+2]} << (64-s);
        auto q = bits >> 1;
        if (bits & 1) {
            Word sticky = word[j] & ((Word{1} << s)-1);
            for (int i = 0; i < j; ++i) sticky |= word[i];
            if (sticky || (q & 1)) ++q;
        }
        return std::ldexp(static_cast<double>(q), e+drop);
    }
};

}  // namespace radix::elementary::detail
