#include <radix/arithmetic.hpp>
#include "elementwise.hpp"

void bind_numbers(py::module_ m);

template<radix::Real T>
static T multiply_add_scalar(T x, T y, T z) {
    T result;
    radix::arithmetic::multiply_add_into<T>({&x, 1}, {&y, 1}, {&z, 1}, {&result, 1});
    return result;
}

void bind_arithmetic(py::module_ m) {
    bind_numbers(m);
    using namespace radix;
    RADIX_BIND_KERNEL(unary, arithmetic, abs, true);
    RADIX_BIND_KERNEL(unary, arithmetic, trunc, true);
    RADIX_BIND_KERNEL(unary, arithmetic, floor, true);
    RADIX_BIND_KERNEL(unary, arithmetic, ceil, true);
    RADIX_BIND_KERNEL(unary, arithmetic, round, true);
    RADIX_BIND_KERNEL(binary, arithmetic, add, true);
    RADIX_BIND_KERNEL(binary, arithmetic, subtract, true);
    RADIX_BIND_KERNEL(binary, arithmetic, multiply, true);
    RADIX_BIND_KERNEL(binary, arithmetic, divide, true);
    RADIX_BIND_KERNEL(binary, arithmetic, fmod, false);
    using Single = Buffer<float>(*)(VectorView<float>,VectorView<float>,VectorView<float>);
    using Double = Buffer<double>(*)(VectorView<double>,VectorView<double>,VectorView<double>);
    binding::fast_entry<static_cast<Single>(arithmetic::multiply_add<float>),
                        static_cast<Double>(arithmetic::multiply_add<double>),
                        arithmetic::multiply_add_into<float>, arithmetic::multiply_add_into<double>,
                        multiply_add_scalar<float>, multiply_add_scalar<double>, true>(
        m, "multiply_add", std::make_index_sequence<3>{});
    m.def("multiply_add_into", [](py::handle x, py::handle y, py::handle z, py::handle out, py::handle normalize) {
        auto apply = [&]<class T>(py::handle a, py::handle b, py::handle c) -> py::object {
            const auto fn = arithmetic::multiply_add_into<T>;
            if (out.is_none() && binding::ready<T>(a) && binding::ready<T>(b) && binding::ready<T>(c)) {
                const auto left = py::reinterpret_borrow<binding::Array<T>>(a);
                const auto right = py::reinterpret_borrow<binding::Array<T>>(b);
                const auto last = py::reinterpret_borrow<binding::Array<T>>(c);
                if (binding::equal_shape(left, right) && binding::equal_shape(left, last)) {
                    auto result = memory::detail::BufferAccess::output<T>(left.size());
                    binding::compute(fn, binding::values(left), binding::values(right), binding::values(last),
                                     result.span());
                    return binding::restore(std::move(result), left);
                }
            }
            return binding::into<T, true>(fn, out, a, b, c);
        };
        if (binding::ready<double>(x) && binding::ready<double>(y) && binding::ready<double>(z))
            return apply.template operator()<double>(x, y, z);
        if (binding::ready<float>(x) && binding::ready<float>(y) && binding::ready<float>(z))
            return apply.template operator()<float>(x, y, z);
        const auto args = normalize(x, y, z).cast<py::tuple>();
        if (args.size() != 3) throw py::type_error("invalid normalized inputs");
        return py::array_t<float, 0>::check_(args[0])
            ? apply.template operator()<float>(args[0], args[1], args[2])
            : apply.template operator()<double>(args[0], args[1], args[2]);
    });
}
