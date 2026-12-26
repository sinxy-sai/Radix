#pragma once

#include <radix/core/types.hpp>
#include <cmath>
#include <utility>

namespace radix::arithmetic {

template<Real T> T fma(T x, T y, T z) { return std::fma(x,y,z); }
template<Real T> T copysign(T x, T y) { return std::copysign(x,y); }
template<Real T> T nextafter(T x, T y) { return std::nextafter(x,y); }
template<Real T> T ieee_remainder(T x, T y) { return std::remainder(x,y); }
template<Real T> T rint(T x) {
    // Round to nearest even independently of the current rounding mode.
    if (!std::isfinite(x) || !x) return x;
    const T a=std::abs(x), n=std::floor(a), r=a-n;
    return std::copysign(n + T(r>T(.5) || (r==T(.5) && std::fmod(n,T(2))!=0)),x);
}
template<Real T> T minimum(T x, T y) {
    if (std::isnan(x)) return x;
    if (x==0 && y==0) return std::signbit(x) ? x : y;
    return x<y ? x : y;
}
template<Real T> T maximum(T x, T y) { return -minimum(-x,-y); }
template<Real T> T fmin(T x,T y) { return std::isnan(x) ? y : std::isnan(y) ? x : minimum(x,y); }
template<Real T> T fmax(T x,T y) { return -arithmetic::fmin(-x,-y); }
template<Real T> T clip(T x, T lo, T hi) { return minimum(maximum(x,lo),hi); }
template<Real T> std::pair<T,T> divmod(T x,T y) {
    T r = std::fmod(x,y);
    if (!y) return {x/y,r};
    if (std::isnan(r)) return {r,r};
    T q=(x-r)/y;
    if (r!=0 && std::signbit(r)!=std::signbit(y)) { r+=y; q-=1; }
    if (r==0) r=std::copysign(T(0),y);
    return {q==0 ? std::copysign(T(0),x/y) : arithmetic::rint(q), r};
}
template<Real T> T floor_divide(T x,T y) { return divmod(x,y).first; }
template<Real T> T remainder(T x,T y) { return divmod(x,y).second; }
template<Scalar T> bool isfinite(T x) {
    if constexpr (Real<T>) return std::isfinite(x);
    else return std::isfinite(x.real()) && std::isfinite(x.imag());
}
template<Scalar T> bool isinf(T x) {
    if constexpr (Real<T>) return std::isinf(x);
    else return std::isinf(x.real()) || std::isinf(x.imag());
}
template<Scalar T> bool isnan(T x) {
    if constexpr (Real<T>) return std::isnan(x);
    else return std::isnan(x.real()) || std::isnan(x.imag());
}
template<Real T> bool signbit(T x) { return std::signbit(x); }
template<Scalar T> bool equal(T a,T b) { return a==b; }
template<Scalar T> bool not_equal(T a,T b) { return a!=b; }
template<Real T> bool less(T a,T b) { return a<b; }
template<Real T> bool less_equal(T a,T b) { return a<=b; }
template<Real T> bool greater(T a,T b) { return a>b; }
template<Real T> bool greater_equal(T a,T b) { return a>=b; }
constexpr bool logical_and(bool a,bool b) { return a && b; }
constexpr bool logical_or(bool a,bool b) { return a || b; }
constexpr bool logical_xor(bool a,bool b) { return a != b; }
constexpr bool logical_not(bool a) { return !a; }
template<class T> constexpr T where(bool mask,T yes,T no) { return mask ? yes : no; }

} // namespace radix::arithmetic
