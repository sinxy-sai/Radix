find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 3.0 CONFIG REQUIRED)
pybind11_add_module(_core NO_EXTRAS
    module.cpp core.cpp tensor.cpp host_plan.cpp gpu.cpp
    arithmetic.cpp predicates.cpp numbers.cpp fixed_point.cpp
    elementary.cpp complex.cpp
    linalg.cpp reductions.cpp factorization.cpp orthogonal.cpp)
target_link_libraries(_core PRIVATE radix::radix)
target_include_directories(_core PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_compile_definitions(_core PRIVATE RADIX_VERSION="${RADIX_VERSION}")
set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
install(TARGETS _core LIBRARY DESTINATION radix RUNTIME DESTINATION radix)
