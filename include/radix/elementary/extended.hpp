#pragma once

#include <radix/core/types.hpp>
#include <cmath>
#include <numbers>
#include <utility>

namespace radix::elementary {

template<Real T> T hypot(T x,T y) { return std::hypot(x,y); }
template<Real T> T cbrt(T x) { return std::cbrt(x); }
template<Real T> T ldexp(T x,int exponent) { return std::ldexp(x,exponent); }
template<Real T> T scalbn(T x,int exponent) { return std::scalbn(x,exponent); }
template<Real T> std::pair<T,int> frexp(T x) {
    if (!std::isfinite(x) || !x) return {x,0};
    int e=0;
    const auto f=std::frexp(x,&e);
    return {f,e};
}
template<Real T> std::pair<T,T> modf(T x) {
    T whole;
    const auto f=std::modf(x,&whole);
    return {f,whole};
}
template<Real T> T sinpi(T x) {
    T r=std::remainder(x,T(2));
    if (!r || std::abs(r)==1) return std::copysign(T(0),x);
    const T a=std::abs(r), t=a>T(.5) ? T(1)-a : a;
    const auto angle=std::numbers::pi_v<long double> * (t>T(.25) ? T(.5)-t : t);
    return std::copysign(static_cast<T>(t>T(.25) ? std::cos(angle) : std::sin(angle)),r);
}
template<Real T> T cospi(T x) {
    const T a=std::abs(std::remainder(x,T(2)));
    if (a==T(.5)) return T(0);
    const T t=a>T(.5) ? T(1)-a : a;
    const auto angle=std::numbers::pi_v<long double> * (t>T(.25) ? T(.5)-t : t);
    return std::copysign(static_cast<T>(t>T(.25) ? std::sin(angle) : std::cos(angle)), a>T(.5) ? T(-1) : T(1));
}
template<Scalar T> T sinh(T x) { return std::sinh(x); }
template<Scalar T> T cosh(T x) { return std::cosh(x); }
template<Scalar T> T tanh(T x) { return std::tanh(x); }
template<Scalar T> T asinh(T x) { return std::asinh(x); }
template<Scalar T> T acosh(T x) { return std::acosh(x); }
template<Scalar T> T atanh(T x) { return std::atanh(x); }

} // namespace radix::elementary
