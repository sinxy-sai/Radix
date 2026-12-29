#include "exact.hpp"
#include "integer_rounding.hpp"
#include "core/compiler.hpp"

namespace radix::numeric {
namespace {

using namespace fixed;

unsigned width(Product p) noexcept {
    return static_cast<unsigned>(p.high ? 64 + std::bit_width(p.high) : std::bit_width(p.low));
}

// Align to a 126-bit window, leaving a carry bit. When a smaller
// term extends below the window, round it to odd so it remains on
// the same side of every even integer, including a rounding midpoint.
Product align_product(Product p, int shift) noexcept {
    if (!shift) return p;
    if (shift >= 64) return {0, p.low << (shift - 64)};
    if (shift > 0) return {p.low << shift, (p.high << shift) | (p.low >> (64 - shift))};
    const auto n = -shift;
    if (n >= 128) return {1, 0};
    if (n == 64) return {p.high | Word(p.low != 0), 0};
    if (n > 64) {
        const Word sticky = p.low || (p.high << (128 - n));
        return {(p.high >> (n - 64)) | sticky, 0};
    }
    const Word sticky = (p.low << (64 - n)) != 0;
    return {(p.low >> n) | (p.high << (64 - n)) | sticky, p.high >> n};
}

struct PairSum {
    std::array<Word, 2> words;
    int bits;
    int base;
    bool negative;
    bool complete;
};

template <Real T> PairSum pair_sum(T a, T b, T c, T d) noexcept {
    const Parts<T> x(a), y(b), u(c), v(d);
    auto p = multiply(x.significand(), y.significand()), q = multiply(u.significand(), v.significand());
    const bool first = p.low || p.high, second = q.low || q.high;
    const unsigned i = first ? x.offset() + y.offset() : 0, j = second ? u.offset() + v.offset() : 0;
    const unsigned top = std::max(i + width(p), j + width(q));
    const unsigned base = top > 126 ? top - 126 : 0;
    // Each product has at most 106 bits. The larger one is exact,
    // with at least 20 spare low bits when base>0. If the other term
    // loses bits, it is too small for severe cancellation: the result
    // retains at least 125 bits, well above the 53 needed for rounding.
    if (first) p = align_product(p, int(i) - int(base));
    if (second) q = align_product(q, int(j) - int(base));
    bool negative = ((x.raw ^ y.raw) & Parts<T>::sign) != 0;
    const bool subtract = negative != (((u.raw ^ v.raw) & Parts<T>::sign) != 0);
    if (subtract) {
        if (p.high < q.high || (p.high == q.high && p.low < q.low)) {
            std::swap(p, q);
            negative = !negative;
        }
        p.high -= q.high + (p.low < q.low);
        p.low -= q.low;
    } else {
        p.low += q.low;
        p.high += q.high + (p.low < q.low);
    }
    return {
        {p.low, p.high}, int(width(p)), int(base), negative, (!first || i >= base) && (!second || j >= base)};
}

// Revisit only an unresolved component. The compact estimate above
// retains the exact high 64 bits even if the smaller term was shortened.
template <Real T> RADIX_COLD T full_ratio(T a, T b, T c, T d, T x, T y) noexcept {
    ExactSum<T> num, den;
    num.product(a, b);
    num.product(c, d);
    den.product(x, x);
    den.product(y, y);
    return num.divided_by(den);
}

} // namespace

template <Real T> T rounded_pair(T a, T b, T c, T d) noexcept {
    if (!a || !b) return c && d ? c * d : a * b + c * d;
    if (!c || !d) return a * b;
    const auto p = pair_sum(a, b, c, d);
    if (!p.bits) return T{};
    return fixed::rounded_units<T>(p.words, p.bits + p.base, p.negative, p.base);
}

template <Real T> Complex<T> rounded_division(Complex<T> x, Complex<T> y) noexcept {
    const T a = x.real(), b = x.imag(), c = y.real(), d = y.imag();
    const auto den = pair_sum(c, c, d, d);
    const auto component = [&](T left, T right) {
        const auto num = pair_sum(left, c, right, d);
        const auto result = fixed::quotient<T>(num.words, den.words, num.bits, den.bits, num.negative,
                                               num.base - den.base, num.complete && den.complete);
        if (result) return *result;
        return full_ratio(left, c, right, d, c, d);
    };
    return {component(a, b), component(b, -a)};
}
template float rounded_pair(float, float, float, float) noexcept;
template double rounded_pair(double, double, double, double) noexcept;
template Complex<float> rounded_division(Complex<float>, Complex<float>) noexcept;
template Complex<double> rounded_division(Complex<double>, Complex<double>) noexcept;
} // namespace radix::numeric
