#include <radix/arithmetic.hpp>
#include "elementwise.hpp"

void bind_numbers(py::module_ m);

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
    m.def("multiply_add_into", [](py::handle x, py::handle y, py::handle z, py::handle out, py::handle normalize) {
        if (out.is_none()) {
            auto scalar = [&]<class T>() -> py::object {
                if (!binding::numpy_scalar<T>(x.ptr()) || !binding::numpy_scalar<T>(y.ptr())
                    || !binding::numpy_scalar<T>(z.ptr())) return {};
                const T a = static_cast<T>(binding::as_double(x)), b = static_cast<T>(binding::as_double(y));
                const T c = static_cast<T>(binding::as_double(z));
                T result;
                arithmetic::multiply_add_into<T>({&a, 1}, {&b, 1}, {&c, 1}, {&result, 1});
                return py::float_(static_cast<double>(result));
            };
            if (auto value = scalar.template operator()<double>()) return value;
            if (auto value = scalar.template operator()<float>()) return value;
        }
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
