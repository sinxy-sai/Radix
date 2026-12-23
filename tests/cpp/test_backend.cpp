#include <radix/radix.hpp>
#include "check.hpp"

#include <cmath>
#include <limits>
#include <string_view>
#include <iterator>

namespace ar = radix::arithmetic;
namespace el = radix::elementary;

template<radix::Real T>
bool same(T x, T y) {
    return (std::isnan(x) && std::isnan(y)) || (x == y && std::signbit(x) == std::signbit(y));
}

template<radix::Real T>
void run() {
    using L = std::numeric_limits<T>;
    using View = radix::VectorView<T>;
    using Batch = radix::Buffer<T>;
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
        binary(ar::add<T>, ar::add<T>, "add");
        binary(ar::subtract<T>, ar::subtract<T>, "subtract");
        binary(ar::multiply<T>, ar::multiply<T>, "multiply");
        binary(ar::divide<T>, ar::divide<T>, "divide");
    }
}

int main(int argc, char** argv) {
    const std::string_view backend = radix::backend::name();
    std::cout << backend << '\n';
    if (argc > 1) check(backend == argv[1], "requested backend");
    run<float>();
    run<double>();
}
