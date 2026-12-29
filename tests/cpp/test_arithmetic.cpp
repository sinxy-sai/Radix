#include <radix/arithmetic.hpp>
#include <radix/core/expression.hpp>
#include "check.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>

namespace ar = radix::arithmetic;

template<radix::Real T>
bool identical(T x, T y) {
    return (std::isnan(x) && std::isnan(y)) || (x == y && std::signbit(x) == std::signbit(y));
}

template<radix::Real T, class UInt>
void run() {
    using L = std::numeric_limits<T>;
    static_assert(ar::isfinite(L::max()) && ar::isfinite(L::denorm_min()));
    static_assert(ar::isinf(-L::infinity()) && !ar::isfinite(L::infinity()));
    static_assert(ar::isnan(L::quiet_NaN()) && !ar::isinf(L::quiet_NaN()));
    static_assert(ar::signbit(-T{}) && !ar::signbit(T{}));
    static_assert(ar::add(T{2}, T{3}) == T{5} && ar::subtract(T{2}, T{3}) == T{-1});
    static_assert(ar::multiply(T{2}, T{3}) == T{6} && ar::divide(T{3}, T{2}) == T{1.5});
    static_assert(ar::abs(T{-2}) == T{2} && !ar::signbit(ar::abs(-T{})));
    static_assert(ar::signbit(ar::copysign(T{}, -T{})) && ar::copysign(T{-1}, T{}) == T{1});
    static_assert(ar::signbit(ar::minimum(-T{}, T{})) && !ar::signbit(ar::maximum(-T{}, T{})));
    static_assert(ar::fmin(T{3}, T{-1}) == T{-1} && ar::fmax(T{3}, T{-1}) == T{3});
    static_assert(ar::clip(T{2}, T{-1}, T{1}) == T{1});
    constexpr auto sign_mask = UInt{1} << (std::numeric_limits<UInt>::digits - 1);
    constexpr auto payload = (std::bit_cast<UInt>(L::quiet_NaN()) & ~sign_mask) | UInt{0x42};
    const auto copy = ar::copysign(std::bit_cast<T>(payload), -T{});
    check(std::bit_cast<UInt>(copy) == (payload | sign_mask), "copysign preserves NaN payload");
    check(std::bit_cast<UInt>(ar::abs(copy)) == payload, "abs preserves NaN payload");
    // Force the runtime paths, including a signaling NaN and a subnormal.
    constexpr auto signaling = std::bit_cast<UInt>(L::infinity()) | UInt{0x42};
    for (UInt word : {UInt{0}, UInt{1}, UInt(payload), UInt(signaling)}) {
        volatile UInt bits = word | sign_mask;
        const T value = std::bit_cast<T>(static_cast<UInt>(bits));
        check(std::bit_cast<UInt>(ar::abs(value)) == word, "runtime abs bit pattern");
        check(std::bit_cast<UInt>(ar::copysign(value, T{})) == word, "runtime copysign bit pattern");
        check(std::bit_cast<UInt>(ar::copysign(T{}, value)) == sign_mask, "runtime sign source");
    }
    const radix::Complex<T> mixed{L::infinity(), L::quiet_NaN()};
    check(!ar::isfinite(mixed) && ar::isinf(mixed) && ar::isnan(mixed), "mixed complex classification");
    const T a[] = {-3, -T{0}, 3, 7};
    const T b[] = {2};
    const T c[] = {1, 2};
    const auto product = ar::multiply<T>(a, b);
    check(product[3] == 14 && radix::memory::is_aligned(product.data()), "aligned product");
    check(ar::subtract<T>(b, a)[0] == 5 && ar::add<T>(a, a)[2] == 6, "elementwise arithmetic");
    check(ar::divide<T>(a, b)[0] == -1.5 && ar::divide<T>({}, b).empty(), "division and empty");
    expect_error<radix::ShapeError>([&] { (void)ar::add<T>(a, c); }, "array length mismatch");
    check(identical(ar::divide(T{1}, -T{0}), -L::infinity()), "negative zero divisor");
    check(std::isnan(ar::divide(T{0}, T{0})), "zero divided by zero");
    check(identical(ar::abs(-T{0}), T{0}), "absolute zero");
    check(identical(ar::fmod(T{-4}, T{2}), -T{0}), "signed remainder");
    check(ar::round(T{-0.5}) == -1 && ar::round(T{0.5}) == 1, "ties away");
    check(ar::round(std::nextafter(T{0.5}, T{0})) == 0, "below half");
    check(ar::fmod(L::max(), L::denorm_min()) == 0, "extreme exponent difference");
    check(identical(ar::fmod(-T{0}, T{3}), -T{0}), "zero dividend");
    check(identical(ar::fmod(T{-1}, L::infinity()), T{-1}), "infinite divisor");
    check(std::isnan(ar::fmod(L::infinity(), T{1})), "infinite dividend");
    check(std::isnan(ar::fmod(T{1}, -T{0})), "negative zero divisor");
    // The rounded quotient can land on the next integer. The remainder
    // must still have the dividend's sign, including at an exact multiple.
    for (T d : {T(0.1), T{1}/3, T{3}, T{5} * L::denorm_min(), std::ldexp(T{1}, L::max_exponent - 6)}) {
        for (T k : {T{1}, T{3}, T{5}, T{31}}) {
            const T m = k * d;
            for (T x : {std::nextafter(m, T{0}), m, std::nextafter(m, L::infinity())}) {
                const T r = std::fmod(x, d);
                check(identical(ar::fmod(x, -d), r), "remainder near multiple");
                check(identical(ar::fmod(-x, d), -r), "negative remainder near multiple");
            }
        }
    }

    check(identical(ar::round(-T{0}), -T{0}), "round negative zero");
    check(identical(ar::round(-L::infinity()), -L::infinity()), "round infinity");
    check(std::isnan(ar::round(L::quiet_NaN())), "round nan");
    T ties[6 * L::digits]{}, rounded_ties[6 * L::digits]{};
    std::size_t count = 0;
    for (int i = 0; i < L::digits; ++i) {
        // Use the two exact integers. MinGW round can round the predecessor
        // of 0.5 to 1 when its intermediate addition rounds up.
        const T upper = std::ldexp(T{1}, i);
        const T tie = upper - T{0.5};
        for (T v : {std::nextafter(tie, T{0}), tie, std::nextafter(tie, L::infinity())}) {
            const T expected = v < tie ? upper - T{1} : upper;
            check(identical(ar::round(v), expected), "round near positive tie");
            check(identical(ar::round(-v), -expected), "round near negative tie");
            ties[count] = v;
            rounded_ties[count++] = expected;
            ties[count] = -v;
            rounded_ties[count++] = -expected;
        }
    }
    const auto tie_results = ar::round<T>(ties);
    for (std::size_t i = 0; i < count; ++i)
        check(identical(tie_results[i], rounded_ties[i]), "array round adjacent to half-integer");

    T storage[73]{};
    for (int i = 1; i <= 72; ++i) storage[i] = T(i) / 8;
    for (std::size_t n = 1; n <= 72; ++n) {
        const radix::VectorView<T> v(storage + 1, n);
        const auto left = ar::subtract<T>(b, v);
        const auto right = ar::divide<T>(v, b);
        const auto both = ar::multiply<T>(v, v);
        const auto rounded = ar::floor<T>(v);
        for (std::size_t i = 0; i < n; ++i) {
            check(identical(left[i], b[0] - v[i]), "broadcast left");
            check(identical(right[i], v[i] / b[0]), "broadcast right");
            check(identical(both[i], v[i] * v[i]), "array operands");
            check(identical(rounded[i], std::floor(v[i])), "unaligned unary");
        }
    }

    std::mt19937_64 rng(2026);
    for (int i = 0; i < 5000; ++i) {
        const T x = std::bit_cast<T>(static_cast<UInt>(rng()));
        const T y = std::bit_cast<T>(static_cast<UInt>(rng()));
        check(ar::isfinite(x) == std::isfinite(x) && ar::isinf(x) == std::isinf(x) &&
              ar::isnan(x) == std::isnan(x) && ar::signbit(x) == std::signbit(x), "scalar classification");
        if (!std::isfinite(x) || !std::isfinite(y)) continue;
        check(identical(ar::floor(x), std::floor(x)), "floor");
        check(identical(ar::ceil(x), std::ceil(x)), "ceil");
        check(identical(ar::trunc(x), std::trunc(x)), "trunc");
        check(identical(ar::round(x), std::round(x)), "round");
        check(identical(ar::rint(x), std::nearbyint(x)), "nearest even");
        check(identical(ar::nextafter(x, y), std::nextafter(x, y)), "adjacent value");
        if (y != 0) {
            check(identical(ar::fmod(x, y), std::fmod(x, y)), "fmod");
            check(identical(ar::ieee_remainder(x,y), std::remainder(x,y)), "nearest remainder");
        }
    }
    radix::Buffer<T> x(1027), y(1027);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = std::bit_cast<T>(static_cast<UInt>(rng()));
        y[i] = std::bit_cast<T>(static_cast<UInt>(rng()));
    }
    const auto [q, r] = ar::divmod<T>(x.span(), y.span());
    const auto nearest = ar::ieee_remainder<T>(x.span(), y.span());
    auto right = y;
    ar::ieee_remainder_into<T>(x.span(), right.span(), right.span());
    const auto next = ar::nextafter<T>(x.span(), y.span());
    const auto even = ar::rint<T>(x.span());
    const auto finite = ar::isfinite<T>(x.span());
    const auto sign = ar::signbit<T>(y.span());
    const auto less = ar::less<T>(x.span(),y.span());
    const auto both = ar::logical_and(finite.span(),sign.span());
    // Broadcast masks on either side, including noncanonical truth bytes.
    const radix::Mask yes[]{static_cast<radix::Mask>(128)};
    const radix::Mask no[]{radix::Mask::no};
    auto inverse = ar::logical_xor(yes, sign.span());
    const auto passthrough = ar::logical_or(sign.span(), no);
    ar::logical_and_into(yes, inverse.span(), inverse.span());
    const auto selected = ar::where<T>(less.span(),x.span(),y.span());
    for (std::size_t i = 0; i < x.size(); ++i) {
        check((finite[i]==radix::Mask::yes)==std::isfinite(x[i]), "classification");
        check((both[i]==radix::Mask::yes)==(std::isfinite(x[i]) && std::signbit(y[i])), "logical and");
        check(inverse[i] == (sign[i] == radix::Mask::yes ? radix::Mask::no : radix::Mask::yes),
              "broadcast logical xor and aliased and");
        check(passthrough[i] == sign[i], "broadcast logical or");
        check(identical(selected[i],x[i]<y[i] ? x[i] : y[i]), "selection");
        const auto pair = ar::divmod(x[i], y[i]);
        check(identical(q[i], pair.first) && identical(r[i], pair.second), "paired division");
        check(identical(nearest[i], std::remainder(x[i], y[i])), "IEEE remainder");
        check(identical(right[i], nearest[i]), "IEEE remainder right alias");
        check(identical(next[i], std::nextafter(x[i], y[i])), "array nextafter");
        check(identical(even[i], std::nearbyint(x[i])), "array nearest even");
    }
    ar::divmod_into<T>(x.span(), y.span(), x.span(), y.span());
    for (std::size_t i = 0; i < x.size(); ++i)
        check(identical(x[i], q[i]) && identical(y[i], r[i]), "division alias");
}

template<radix::Real R>
void complex_arithmetic() {
    using C = radix::Complex<R>;
    static_assert(ar::add(C(1,2),C(2,1)) == C(3,3));
    static_assert(ar::real(ar::subtract(C(1,2),C(2,1))) == -1);
    static_assert(ar::imag(ar::conj(C(1,2))) == -2);
    radix::Buffer<C> x(135), y(135);
    for (std::size_t i=0; i<x.size(); ++i) {
        x[i] = C(R(i)-32, R(i)/4 - 9);
        y[i] = C(R(i)+1, 3-R(i)/2);
    }
    const auto z = ar::multiply<C>(x.span(),y.span());
    const auto parts = ar::real<C>(z.span());
    const auto q = ar::divide<C>(x.span(),y.span());
    for (std::size_t i=0; i<x.size(); ++i) {
        check(parts[i] == (x[i]*y[i]).real(), "complex real component");
        check(q[i] == ar::divide(x[i],y[i]), "complex division scalar and bulk");
    }
    expect_error<radix::ShapeError>([&] {
        ar::conj_into<C>(x.span().first(134),x.span().last(134));
    }, "shifted alias");
    expect_error<radix::ShapeError>([&] {
        ar::imag_into<C>(x.span(),{reinterpret_cast<R*>(x.data()),x.size()});
    }, "component alias");
    expect_error<radix::ShapeError>([&] {
        ar::divide_into<C>(x.span(),y.span().first(1),y.span());
    }, "broadcast alias");
    ar::divide_into<C>(x.span(),y.span(),y.span());
    ar::conj_into<C>(y.span(),y.span());
    for (std::size_t i=0; i<x.size(); ++i) check(y[i] == std::conj(q[i]), "in-place conjugation");
    const R m = std::numeric_limits<R>::max(), u = std::numeric_limits<R>::denorm_min();
    const R eps = std::numeric_limits<R>::epsilon();
    const C a(1+eps,1), b(1-eps,1), exact(-eps*eps,2);
    check(ar::multiply(a,b) == exact, "complex multiplication keeps product residuals");
    check(ar::multiply(C(1+eps,u), C(R(1.5),u)).real() == R(1.5)+eps,
          "tiny product breaks a complex multiplication tie");
    check(identical(ar::divide(C(1,-2),C(1,-2)).imag(), R{}),
          "exact division cancellation returns positive zero");
    check(identical(ar::divide(C(0,0),C(-1,-2)).real(), -R{}) &&
          identical(ar::divide(C(0,0),C(-1,-2)).imag(), R{}),
          "complex division preserves signs of zero products");
    radix::Array<C> left(radix::Shape{1});
    left.span()[0] = a;
    const auto expr = (left * b).eval();
    check(expr.span()[0] == exact, "expression and scalar complex products agree");
    check(ar::multiply(C(m,m),C(2,2)) == C(0,std::numeric_limits<R>::infinity()),
          "overflowing products cancel before rounding");
    check(ar::multiply(C(u,u),C(R(.5),R(.5))) == C(0,u), "subnormal products add before rounding");
    check(ar::divide(C(m,m),C(m,-m)) == C(0,1), "huge complex division");
    check(ar::divide(C(u,u),C(u,-u)) == C(0,1), "subnormal complex division");
}

int main() {
    complex_arithmetic<float>();
    complex_arithmetic<double>();
    run<float, std::uint32_t>();
    run<double, std::uint64_t>();
}
