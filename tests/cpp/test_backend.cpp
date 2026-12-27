#include <radix/radix.hpp>
#include "elementary/kernels/dispatch.hpp"
#include "check.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string_view>
#include <iterator>
#if defined(__linux__) && defined(__aarch64__)
#include <sys/prctl.h>
#endif

namespace ar = radix::arithmetic;
namespace el = radix::elementary;

template<radix::Real T>
bool same(T x, T y) {
    return (std::isnan(x) && std::isnan(y)) || (x == y && std::signbit(x) == std::signbit(y));
}

// A single invalid log must not send its three neighbors to scalar math.
// A marker returned by the fallback makes every repaired position visible.
template<radix::Real T>
void check_log_repair() {
    const auto marker = +[](T) { return T{999}; };
    for (int lane = 0; lane < 4; ++lane) {
        T input[]{T{0.25}, T{2}, T{3}, T{10}}, result[4]{};
        input[lane] = -T{0};
        const auto count = radix::backend::prefix<T>(radix::backend::Op::log, input, {}, result, marker);
        check(count == 4, "log vector length");
        for (int i = 0; i < 4; ++i)
            check(same(result[i], i == lane ? marker(input[i]) : el::log(input[i])), "log lane repair");
        el::log_into<T>(input, result);
        for (int i = 0; i < 4; ++i)
            check(same(result[i], el::log(input[i])), "log pole and neighbors");
    }
}

template<radix::Real T>
void run() {
    using L = std::numeric_limits<T>;
    using View = radix::VectorView<T>;
    using Batch = radix::Buffer<T>;
    const T bases[] = {T{0.25}, T{3}, T{5}, T{1}, L::min(), L::max(), T{2}, T{10}, T{11}};
    for (const T exponent : {T{-1}, T{0}, T{0.5}, T{1}, T{2}, T{3.25}}) {
        const auto powers = el::pow<T>(bases, View(&exponent, 1));
        for (std::size_t i = 0; i < std::size(bases); ++i)
            check(same(powers[i], el::pow(bases[i], exponent)), "constant power");
    }
    // Move an exceptional value through each overlapping tail and the
    // final element. Include both size cutoffs.
    T short_inputs[67];
    for (std::size_t n = 1; n <= std::size(short_inputs); ++n) {
        for (std::size_t i = 0; i < n; ++i) short_inputs[i] = bases[i % std::size(bases)];
        for (const T special : {T{0}, -T{0}, T{-1}, L::denorm_min(), -L::denorm_min(),
                                L::infinity(), -L::infinity(), L::quiet_NaN()}) {
            for (std::size_t j = 1; j <= n && j <= 4; ++j) {
                short_inputs[n-j] = special;
                const auto out = el::log<T>(View(short_inputs, n));
                check(out.size() == n, "short log length");
                for (std::size_t i = 0; i < n; ++i)
                    check(same(out[i], el::log(short_inputs[i])), "short log repair");
                short_inputs[n-j] = bases[(n-j) % std::size(bases)];
            }
        }
    }
    const T angles[]{-T{0}, T{0.25}, T{-0.5}, T{0.875}, T{-0.75}, std::nextafter(T{1}, T{0})};
    for (std::size_t n = 1; n <= std::size(short_inputs); ++n) {
        for (std::size_t i = 0; i < n; ++i) short_inputs[i] = angles[i % std::size(angles)];
        for (std::size_t lane = 0; lane < 4 && lane < n; ++lane) {
            const auto j = n - 1 - lane;
            short_inputs[j] = lane == 0 ? L::quiet_NaN() : T{1};
            const auto a = el::acos<T>(View(short_inputs, n)), b = el::atan<T>(View(short_inputs, n));
            for (std::size_t i = 0; i < n; ++i) {
                check(same(a[i], el::acos(short_inputs[i])), "short acos repair");
                check(same(b[i], el::atan(short_inputs[i])), "short atan repair");
            }
            short_inputs[j] = angles[j % std::size(angles)];
        }
    }
    // Mix domain errors and exact endpoints with values requiring the full polynomial.
    for (const T edge : {T{-1}, T{1}, T{-2}, T{2}, L::infinity(), -L::infinity(), L::quiet_NaN()}) {
        for (std::size_t lane = 0; lane < 8; ++lane) {
            T group[]{T{0}, T{0.25}, T{-0.75}, std::nextafter(T{1}, T{0}),
                      -T{0}, T{0.5}, T{-0.5}, std::nextafter(T{-1}, T{0})};
            group[lane] = edge;
            const auto out = el::acos<T>(group);
            for (std::size_t i = 0; i < 8; ++i)
                check(same(out[i], el::acos(group[i])), "mixed acos lanes");
        }
    }
    // Force every bit in the repair mask, including bit 31 and overlaps.
    for (std::size_t n = 1; n <= 32; ++n) {
        for (std::size_t i = 0; i < n; ++i) short_inputs[i] = i % 2 ? T{-1} : -T{0};
        const auto logs = el::log<T>(View(short_inputs, n));
        for (std::size_t i = 0; i < n; ++i)
            check(same(logs[i], el::log(short_inputs[i])), "full log repair mask");
        for (std::size_t i = 0; i < n; ++i) short_inputs[i] = i % 2 ? T{-1} : T{1};
        const auto angles_out = el::acos<T>(View(short_inputs, n));
        for (std::size_t i = 0; i < n; ++i)
            check(same(angles_out[i], el::acos(short_inputs[i])), "full acos repair mask");
    }
    // Deliberately offset the input. Exercise full registers, every tail size,
    // special values, both broadcast directions and the scalar-only path.
    const T edge[] = {-L::infinity(), L::quiet_NaN(), -L::denorm_min(), -T{0}, T{0},
                      L::denorm_min(), L::infinity(), T{-0.5}, T{0.5}, T{710}, T{-746}, T{1024}};
    radix::Buffer<T> storage(131);
    for (std::size_t i = 0; i < storage.size(); ++i) {
        storage[i] = i < std::size(edge) ? edge[i] : (T(i) - T{67}) / T{7};
    }
    for (std::size_t n = 0; n <= 129; ++n) {
        const View x = storage.span().subspan(1, n);
        const View y = storage.span().first(n);
        const T value = T{-2};
        const View one(&value, 1);
        const auto unary = [&](T (*scalar)(T), Batch (*batch)(View), const char* message) {
            const auto result = batch(x);
            check(result.size() == n, "unary size");
            for (std::size_t i = 0; i < n; ++i) check(same(result[i], scalar(x[i])), message);
        };
        const auto binary = [&](T (*scalar)(T, T), Batch (*batch)(View, View), const char* message) {
            const auto z = batch(x, y), left = batch(one, x), right = batch(x, one);
            check(z.size() == n && left.size() == n && right.size() == n, "binary size");
            for (std::size_t i = 0; i < n; ++i) {
                check(same(z[i], scalar(x[i], y[i])), message);
                check(same(left[i], scalar(one[0], x[i])), "broadcast left");
                check(same(right[i], scalar(x[i], one[0])), "broadcast right");
            }
        };
        unary(ar::abs<T>, ar::abs<T>, "abs");
        unary(ar::ceil<T>, ar::ceil<T>, "ceil");
        unary(ar::floor<T>, ar::floor<T>, "floor");
        unary(ar::round<T>, ar::round<T>, "round");
        unary(ar::trunc<T>, ar::trunc<T>, "trunc");
        unary(el::sqrt<T>, el::sqrt<T>, "sqrt");
        unary(el::exp<T>, el::exp<T>, "exp");
        unary(el::exp2<T>, el::exp2<T>, "exp2");
        unary(el::expm1<T>, el::expm1<T>, "expm1");
        unary(el::log<T>, el::log<T>, "log");
        unary(el::log2<T>, el::log2<T>, "log2");
        unary(el::log10<T>, el::log10<T>, "log10");
        unary(el::log1p<T>, el::log1p<T>, "log1p");
        unary(el::sin<T>, el::sin<T>, "sin");
        unary(el::cos<T>, el::cos<T>, "cos");
        unary(el::tan<T>, el::tan<T>, "tan");
        unary(el::asin<T>, el::asin<T>, "asin");
        unary(el::acos<T>, el::acos<T>, "acos");
        unary(el::atan<T>, el::atan<T>, "atan");
        binary(el::atan2<T>, el::atan2<T>, "atan2");
        binary(el::pow<T>, el::pow<T>, "pow");
        binary(ar::add<T>, ar::add<T>, "add");
        binary(ar::subtract<T>, ar::subtract<T>, "subtract");
        binary(ar::multiply<T>, ar::multiply<T>, "multiply");
        binary(ar::divide<T>, ar::divide<T>, "divide");
    }
}

template<radix::Real T>
void check_buffers() {
    namespace be = radix::backend;
    constexpr auto bits = sizeof(T) * 8;
    check(be::operation("log") == be::Op::log && be::operation("?") == be::Op::none, "registry names");
    check(be::select(be::Op::exp, bits, 1) == be::Kernel::scalar, "scalar length");
    for (auto op : {be::Op::add, be::Op::minimum, be::Op::clip, be::Op::multiply_add,
                    be::Op::fma, be::Op::atan2, be::Op::pow})
        check(be::select(op, bits, 4096, true) == be::select(op, bits, 4096), "numeric broadcast path");
    check(be::select(be::Op::where, bits, 4096, true) != be::Kernel::avx512, "mask broadcast guard");
    if (be::cpu_info().sve || be::cpu_info().neon)
        for (auto op : {be::Op::add,be::Op::divide,be::Op::floor,be::Op::round,be::Op::sqrt})
            check(be::select(op, bits, 37) == (be::cpu_info().sve ? be::Kernel::sve : be::Kernel::neon),
              "AArch64 SIMD dispatch");
    if (be::fma_enabled())
        check(be::select(be::Op::log, bits, 4) == be::Kernel::short_fma, "short selection");
    else check(be::select(be::Op::fmod, bits, 4096) == be::Kernel::scalar, "remainder guard");

    for (unsigned n = 0; n < 81; ++n) {
        radix::Buffer<T> a(n), b(n), dst(n);
        const T eps = std::numeric_limits<T>::epsilon(), minus_one = -1;
        std::fill_n(a.data(), n, T{1} + eps);
        std::fill_n(b.data(), n, T{1} - eps);
        const radix::VectorView<T> c(&minus_one, 1);
        ar::multiply_add_into<T>(a, b, c, dst.span());
        for (auto x : dst.span()) check(same(x, T{0}), "two roundings including tail");
        for (unsigned j = 0; j < n; ++j) a[j] = j % 5 ? T(j)/T{32} : -T{0};
        const auto ordinary = el::log<T>(a);
        el::log_into<T>(a, dst.span());
        el::log_into<T>(a, a.span());
        for (unsigned j = 0; j < n; ++j)
            check(same(ordinary[j], dst[j]) && same(ordinary[j], a[j]), "preallocated log and alias");
    }
    T v[] = {1, 2, 3, 4};
    bool caught = false;
    try { ar::add_into<T>({v, 3}, {v + 1, 3}, {v + 1, 3}); }
    catch (const radix::ShapeError&) { caught = true; }
    check(caught && v[1] == 2 && v[3] == 4, "partial overlap before writes");
}

int main(int argc, char** argv) {
    // Select the implementation from an array call alone, without a scalar warm-up.
    const float pair[]{1.f, 2.f};
    const auto first = el::log<float>(pair);
    check(same(first[0], 0.f) && first[1] == 0x1.62e43p-1f, "first short log");
    const std::string_view backend = radix::backend::name();
    const bool fused = radix::backend::fma_enabled();
    std::cout << backend << " fma=" << fused << '\n';
#if defined(__aarch64__) && defined(PR_SVE_GET_VL)
    if (backend == "sve") {
        const int length = prctl(PR_SVE_GET_VL);
        check(length > 0, "SVE vector length");
        std::cout << "SVE bits=" << 8*(length & PR_SVE_VL_LEN_MASK) << '\n';
    }
#endif
    check(!fused || backend == "avx2" || backend == "avx512", "FMA requires AVX2 dispatch");
    if (fused) {
        check(&el::detail::functions() == &el::detail::native, "short log selects native table");
        check_log_repair<float>();
        check_log_repair<double>();
    }
    if (argc > 1) {
        const std::string_view requested = argv[1];
        if (requested == "no-fma") check(!fused, "disabled FMA");
        else if (requested == "fma") check(fused, "enabled FMA");
        else check(backend == requested, "requested backend");
    }
    check_buffers<float>();
    check_buffers<double>();
    run<float>();
    run<double>();
}
