#include <radix/linalg.hpp>
#include <pybind11/pybind11.h>

void bind_linalg(pybind11::module_ m) {
    m.def("gemm_backend", &radix::linalg::gemm_backend);
    m.def("thread_limit", &radix::linalg::thread_limit);
}
