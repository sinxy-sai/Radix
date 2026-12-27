#pragma once

#include <atomic>
#include <utility>

namespace radix::elementary::detail {

namespace single {
float exp(float x) noexcept;
float log(float x) noexcept;
float log10(float x) noexcept;
float expm1(float x) noexcept;
float exp2(float x) noexcept;
float log1p(float x) noexcept;
float log2(float x) noexcept;
float sin(float x) noexcept;
float cos(float x) noexcept;
float tan(float x) noexcept;
float asin(float x) noexcept;
float acos(float x) noexcept;
float atan(float x) noexcept;
float pow(float x, float y) noexcept;
float atan2(float y, float x) noexcept;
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
double native_exp2(double) noexcept;
double native_expm1(double) noexcept;
double native_log(double) noexcept;
double native_log1p(double) noexcept;
double native_log2(double) noexcept;
double native_log10(double) noexcept;
double native_sin(double) noexcept;
double native_cos(double) noexcept;
std::pair<double, double> native_sincos(double) noexcept;
double native_tan(double) noexcept;
double native_asin(double) noexcept;
double native_acos(double) noexcept;
double native_atan(double) noexcept;

// In a separate function both branches of dispatch_single can tail-call.
// In particular the conversions on the cold branch need no hot stack frame.
template<auto Member, class... Args>
float fallback_single(Args... args) noexcept;

// The float approximation may use the native ISA. Route unsupported
// processors and the first (resolving) call through the double table.
template<auto Member, auto Fast, class... Args>
inline float dispatch_single(Args... args) noexcept {
    const auto& table = functions();
    if (&table == &native) return Fast(args...);
    return fallback_single<Member>(args...);
}

template<Functions::Unary Functions::*Member>
double fallback(double x) noexcept;

template<Functions::Unary Functions::*Member, Functions::Unary Fast>
inline double dispatch(double x) noexcept {
    if (&functions() == &native) return Fast(x);
    return fallback<Member>(x);
}

}  // namespace radix::elementary::detail
