#pragma once

#include <complex>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <span>

namespace radix {

// The compiled kernels have explicit instantiations for these two formats.
template<class T>
concept Real = std::same_as<T, float> || std::same_as<T, double>;

static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<float>::digits == 24
              && sizeof(float) == sizeof(std::uint32_t));
static_assert(std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::digits == 53
              && sizeof(double) == sizeof(std::uint64_t));

template<Real T>
using Complex = std::complex<T>;

template<class T>
concept Scalar = Real<T> || std::same_as<T, Complex<float>> || std::same_as<T, Complex<double>>;

// Recover representable quotients when an intermediate of the platform
// complex division overflows. Scale only exceptional finite operands, leaving
// the ordinary path (including signed zeros) unchanged.
template<Real T>
[[nodiscard]] inline Complex<T> complex_divide(Complex<T> a, Complex<T> b) noexcept {
    const auto value = a / b;
    const auto scale = [](Complex<T> z) { return std::fmax(std::abs(z.real()),std::abs(z.imag())); };
    if (std::isfinite(value.real()) && std::isfinite(value.imag()) &&
        scale(b) <= std::numeric_limits<T>::max()/2) return value;
    if (!std::isfinite(a.real()) || !std::isfinite(a.imag()) ||
        !std::isfinite(b.real()) || !std::isfinite(b.imag()) || !scale(b)) return value;
    if (!b.imag()) return {a.real()/b.real(), a.imag()/b.real()};
    if (!b.real()) return {a.imag()/b.imag(), -a.real()/b.imag()};
    const int ea = scale(a) ? std::ilogb(scale(a)) : 0, eb = std::ilogb(scale(b));
    const T x = std::scalbn(a.real(),-ea), y = std::scalbn(a.imag(),-ea);
    const T u = std::scalbn(b.real(),-eb), v = std::scalbn(b.imag(),-eb);
    const T d = u*u + v*v;
    return {std::scalbn((x*u + y*v)/d, ea-eb), std::scalbn((y*u - x*v)/d, ea-eb)};
}

// A byte-addressable mask avoids the packed vector<bool> specialization.
enum class Mask : std::uint8_t { no, yes };

template<class T>
concept Storage = Scalar<T> || std::same_as<T,Mask> || (std::integral<T> && !std::same_as<T, bool> && sizeof(T) <= 8);

template<Storage T>
using VectorView = std::span<const T>;

}  // namespace radix
