#include <pybind11/pybind11.h>

namespace py = pybind11;
void bind_core(py::module_ m);
void bind_arithmetic(py::module_ m);
void bind_elementary(py::module_ m);
void bind_linalg(py::module_ m);

PYBIND11_MODULE(_core, m) {
    m.attr("__version__") = RADIX_VERSION;
    bind_core(m.def_submodule("core"));
    bind_arithmetic(m.def_submodule("arithmetic"));
    bind_elementary(m.def_submodule("elementary"));
    bind_linalg(m.def_submodule("linalg"));
}
