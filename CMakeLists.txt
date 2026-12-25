cmake_minimum_required(VERSION 3.21)
project(Radix VERSION 0.5.0 LANGUAGES CXX)
set(RADIX_VERSION "${PROJECT_VERSION}.dev16")

option(RADIX_ENABLE_OPENCL "Build the optional dynamically loaded OpenCL GPU backend" ON)
option(RADIX_BUILD_PYTHON "Build the Python extension in a standalone CMake build" OFF)
option(RADIX_BUILD_BENCHMARKS "Build the native benchmark executable" OFF)
option(RADIX_ENABLE_SIMD "Compile SIMD kernels with runtime CPU detection" ON)
option(RADIX_ENABLE_AVX512 "Compile optional AVX-512 kernels" ON)
option(RADIX_ENABLE_FMA "Compile optional FMA3 kernels alongside AVX2" ON)
if(PROJECT_IS_TOP_LEVEL AND NOT SKBUILD)
    include(CTest)
endif()

function(radix_module name)
    set(target radix_${name})
    add_library(${target} STATIC ${ARGN})
    add_library(radix::${name} ALIAS ${target})
    set_target_properties(${target} PROPERTIES EXPORT_NAME ${name}
        POSITION_INDEPENDENT_CODE ON CXX_EXTENSIONS OFF)
    if(NOT name STREQUAL "core")
        target_link_libraries(${target} PUBLIC radix::core)
    endif()
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/src")
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /fp:precise /utf-8)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)
    endif()
endfunction()

find_package(Threads REQUIRED)
radix_module(core
    src/core/memory/aligned.cpp src/core/memory/allocator.cpp src/core/memory/pool.cpp src/core/memory/workspace.cpp
    src/core/array/shape.cpp src/core/array/strides.cpp src/core/array/broadcast.cpp
    src/core/array/iterator.cpp src/core/array/overlap.cpp src/core/array/reduction.cpp
    src/core/execution/executor.cpp src/core/execution/scheduler.cpp src/core/execution/thread_pool.cpp
    src/core/numeric/conversion.cpp src/core/numeric/promotion.cpp src/core/numeric/precision.cpp
    src/backend/simd/features.cpp src/backend/simd/topology.cpp src/backend/registry.cpp)
target_link_libraries(radix_core PUBLIC Threads::Threads)
if(MSVC)
    set_source_files_properties(src/backend/simd/features.cpp src/core/execution/executor.cpp
        PROPERTIES COMPILE_DEFINITIONS _CRT_SECURE_NO_WARNINGS)
endif()
include(cmake/Backends.cmake)
radix_register_kernels(core)
radix_register_fma(core)
target_compile_features(radix_core PUBLIC cxx_std_20)
target_include_directories(radix_core PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>")

radix_module(arithmetic src/arithmetic/arithmetic.cpp src/arithmetic/big_int.cpp
    src/arithmetic/fixed_point.cpp)
radix_register_kernels(arithmetic src/arithmetic/kernels/avx2.cpp)
radix_register_fma(arithmetic src/arithmetic/kernels/remainder.cpp)
radix_register_avx512(arithmetic src/arithmetic/kernels/avx512.cpp)

radix_module(elementary src/elementary/sqrt.cpp src/elementary/exponential.cpp
    src/elementary/trigonometry.cpp src/elementary/dispatch.cpp src/elementary/reduction.cpp src/elementary/adaptive.cpp
    src/elementary/wide.cpp)
target_link_libraries(radix_elementary PRIVATE radix::arithmetic)
radix_register_kernels(elementary src/elementary/kernels/avx2.cpp)
radix_register_avx512(elementary src/elementary/kernels/float512.cpp)
if(radix_fma_flags)
    radix_register_fma(elementary src/elementary/kernels/avx2_fma.cpp src/elementary/native.cpp src/elementary/single.cpp)
else()
    target_sources(radix_elementary PRIVATE src/elementary/native.cpp src/elementary/single.cpp)
endif()

radix_module(linalg src/linalg/vector.cpp src/linalg/matrix.cpp)
target_link_libraries(radix_linalg PRIVATE radix::elementary radix::arithmetic)
radix_register_kernels(linalg)
radix_register_fma(linalg src/linalg/kernels/avx2_fma.cpp src/linalg/kernels/gemm.cpp src/linalg/kernels/gemv.cpp)
radix_register_avx512(linalg src/linalg/kernels/gemm512.cpp)
radix_register_avx512(linalg src/linalg/kernels/reduce512.cpp)
radix_register_vnni(linalg src/linalg/kernels/fixed512.cpp)

radix_module(tensor src/tensor/reduce.cpp src/tensor/program.cpp src/tensor/complex.cpp)
target_link_libraries(radix_tensor PUBLIC radix::linalg radix::elementary radix::arithmetic)
radix_register_kernels(tensor src/tensor/kernels/extrema.cpp)
target_sources(radix_tensor PRIVATE src/backend/opencl/runtime.cpp)
if(RADIX_ENABLE_OPENCL)
    find_path(RADIX_OPENCL_INCLUDE_DIR CL/cl.h HINTS "$ENV{CUDA_PATH}/include" "$ENV{OPENCL_ROOT}/include")
    if(RADIX_OPENCL_INCLUDE_DIR)
        target_include_directories(radix_tensor PRIVATE "${RADIX_OPENCL_INCLUDE_DIR}")
        target_compile_definitions(radix_tensor PRIVATE RADIX_USE_OPENCL)
        target_link_libraries(radix_tensor PRIVATE ${CMAKE_DL_LIBS})
        message(STATUS "Radix OpenCL enabled (runtime device discovery)")
    else()
        message(STATUS "OpenCL headers unavailable, building CPU backend only")
    endif()
endif()

add_library(radix INTERFACE)
add_library(radix::radix ALIAS radix)
target_link_libraries(radix INTERFACE radix::tensor)

if(SKBUILD OR RADIX_BUILD_PYTHON)
    if(SKBUILD AND NOT PROJECT_VERSION VERSION_EQUAL SKBUILD_PROJECT_VERSION)
        message(FATAL_ERROR "Radix versions in CMake and pyproject.toml must agree")
    endif()
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_core NO_EXTRAS bindings/python/module.cpp bindings/python/core.cpp bindings/python/tensor.cpp
        bindings/python/arithmetic.cpp bindings/python/numbers.cpp bindings/python/fixed_point.cpp
        bindings/python/elementary.cpp
        bindings/python/linalg.cpp)
    target_link_libraries(_core PRIVATE radix::radix)
    target_include_directories(_core PRIVATE "${PROJECT_SOURCE_DIR}/src")
    target_compile_definitions(_core PRIVATE RADIX_VERSION="${RADIX_VERSION}")
    install(TARGETS _core LIBRARY DESTINATION radix RUNTIME DESTINATION radix)
endif()

if(BUILD_TESTING AND PROJECT_IS_TOP_LEVEL AND NOT SKBUILD)
    add_subdirectory(tests/cpp)
endif()
if(RADIX_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

if(PROJECT_IS_TOP_LEVEL AND NOT SKBUILD)
    include(CMakePackageConfigHelpers)
    write_basic_package_version_file(RadixConfigVersion.cmake COMPATIBILITY SameMinorVersion)
    install(TARGETS radix radix_core radix_arithmetic radix_elementary radix_linalg radix_tensor
        EXPORT RadixTargets ARCHIVE DESTINATION lib)
    install(DIRECTORY include/ DESTINATION include)
    configure_package_config_file(cmake/RadixConfig.cmake.in RadixConfig.cmake
        INSTALL_DESTINATION lib/cmake/Radix)
    install(EXPORT RadixTargets NAMESPACE radix:: FILE RadixTargets.cmake DESTINATION lib/cmake/Radix)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/RadixConfig.cmake" DESTINATION lib/cmake/Radix)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/RadixConfigVersion.cmake" DESTINATION lib/cmake/Radix)
    install(FILES LICENSE DESTINATION share/licenses/Radix)
endif()
