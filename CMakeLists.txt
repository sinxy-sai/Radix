cmake_minimum_required(VERSION 3.21)
project(Radix VERSION 0.5.0 LANGUAGES CXX)
set(RADIX_VERSION "${PROJECT_VERSION}.dev2")

option(RADIX_BUILD_PYTHON "Build the Python extension in a standalone CMake build" OFF)
option(RADIX_BUILD_BENCHMARKS "Build the native benchmark executable" OFF)
option(RADIX_ENABLE_SIMD "Compile SIMD kernels with runtime CPU detection" ON)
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

radix_module(core src/core/memory.cpp src/backend/dispatch.cpp)
if(MSVC)
    set_source_files_properties(src/backend/dispatch.cpp PROPERTIES COMPILE_DEFINITIONS _CRT_SECURE_NO_WARNINGS)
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

radix_module(elementary src/elementary/sqrt.cpp src/elementary/exponential.cpp
    src/elementary/trigonometry.cpp src/elementary/dispatch.cpp src/elementary/reduction.cpp src/elementary/adaptive.cpp
    src/elementary/wide.cpp)
target_link_libraries(radix_elementary PRIVATE radix::arithmetic)
radix_register_kernels(elementary src/elementary/kernels/avx2.cpp)
if(radix_fma_flags)
    radix_register_fma(elementary src/elementary/kernels/avx2_fma.cpp src/elementary/native.cpp)
else()
    target_sources(radix_elementary PRIVATE src/elementary/native.cpp)
endif()

find_package(Threads REQUIRED)
radix_module(linalg src/linalg/vector.cpp src/linalg/matrix.cpp src/linalg/parallel.cpp)
target_link_libraries(radix_linalg PRIVATE radix::elementary radix::arithmetic Threads::Threads)
if(MSVC)
    set_source_files_properties(src/linalg/parallel.cpp PROPERTIES COMPILE_DEFINITIONS _CRT_SECURE_NO_WARNINGS)
endif()
radix_register_kernels(linalg)
radix_register_fma(linalg src/linalg/kernels/avx2_fma.cpp)

add_library(radix INTERFACE)
add_library(radix::radix ALIAS radix)
target_link_libraries(radix INTERFACE radix::arithmetic radix::elementary radix::linalg)

if(SKBUILD OR RADIX_BUILD_PYTHON)
    if(SKBUILD AND NOT PROJECT_VERSION VERSION_EQUAL SKBUILD_PROJECT_VERSION)
        message(FATAL_ERROR "Radix versions in CMake and pyproject.toml must agree")
    endif()
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_core NO_EXTRAS bindings/python/module.cpp bindings/python/core.cpp
        bindings/python/arithmetic.cpp bindings/python/numbers.cpp bindings/python/elementary.cpp
        bindings/python/linalg.cpp)
    target_link_libraries(_core PRIVATE radix::radix)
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
    install(TARGETS radix radix_core radix_arithmetic radix_elementary radix_linalg
        EXPORT RadixTargets ARCHIVE DESTINATION lib)
    install(DIRECTORY include/ DESTINATION include)
    configure_package_config_file(cmake/RadixConfig.cmake.in RadixConfig.cmake
        INSTALL_DESTINATION lib/cmake/Radix)
    install(EXPORT RadixTargets NAMESPACE radix:: FILE RadixTargets.cmake DESTINATION lib/cmake/Radix)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/RadixConfig.cmake" DESTINATION lib/cmake/Radix)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/RadixConfigVersion.cmake" DESTINATION lib/cmake/Radix)
    install(FILES LICENSE DESTINATION share/licenses/Radix)
endif()
