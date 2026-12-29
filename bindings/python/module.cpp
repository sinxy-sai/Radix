#include <pybind11/pybind11.h>
#ifdef _WIN32
#include "core/execution/context.hpp"
#include "gpu/driver.hpp"
#endif

namespace py = pybind11;
void bind_core(py::module_ m);
void bind_tensor(py::module_ m);
void bind_tensor_products(py::module_ m);
void bind_reductions(py::module_ m);
void bind_arithmetic(py::module_ m);
void bind_elementary(py::module_ m);
void bind_linalg(py::module_ m);
void bind_complex_products(py::module_ m);
void bind_complex(py::module_ m);

PYBIND11_MODULE(_core, m) {
    m.attr("__version__") = RADIX_VERSION;
#ifdef _WIN32
    py::module_::import("atexit").attr("register")(py::cpp_function(
        [] {
            radix::execution::detail::stop_workers();
            radix::gpu::stop_buffer_cache();
        },
        py::call_guard<py::gil_scoped_release>()));
#endif
    auto core = m.def_submodule("core");
    bind_core(core);
    bind_tensor(core);
    auto tensor = m.def_submodule("tensor");
    bind_tensor_products(tensor);
    bind_reductions(tensor);
    bind_arithmetic(m.def_submodule("arithmetic"));
    bind_elementary(m.def_submodule("elementary"));
    bind_linalg(m.def_submodule("linalg"));
    auto complex = m.def_submodule("complex");
    bind_complex_products(complex);
    bind_complex(complex);
}
