#pragma once

#include <atomic>

namespace radix::elementary::detail {

namespace single {
float expm1(float x) noexcept;
float exp2(float x) noexcept;
float sin(float x) noexcept;
float cos(float x) noexcept;
float tan(float x) noexcept;
}  // namespace single

struct Functions {
    using Unary = double (*)(double) noexcept;
    Unary sin, cos, tan, asin, acos, atan;
    double (*atan2)(double, double) noexcept;
    Unary exp, exp2, expm1;
    Unary log, log1p, log2, log10;
    double (*pow)(double, double) noexcept;
};

// Const-initialized so that the API also works during static initialization.
extern std::atomic<const Functions*> selected;

// Both tables are immutable and constant-initialized. The pointer only
// redirects calls, so it does not publish any dynamically built data.
inline const Functions& functions() noexcept {
    return *selected.load(std::memory_order_relaxed);
}

// Use a direct tail call on the native path. The first call still goes
// through the resolver, so unsupported CPUs never enter the FMA object.
extern const Functions native;
double native_exp(double) noexcept;
double native_log(double) noexcept;
double native_log10(double) noexcept;

template<Functions::Unary Functions::*Member>
double fallback(double x) noexcept;

template<Functions::Unary Functions::*Member, Functions::Unary Fast>
inline double dispatch(double x) noexcept {
    if (&functions() == &native) return Fast(x);
    return fallback<Member>(x);
}

}  // namespace radix::elementary::detail
