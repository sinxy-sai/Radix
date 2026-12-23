cmake_minimum_required(VERSION 3.21)
project(Radix VERSION 0.3.0 LANGUAGES CXX)

option(RADIX_BUILD_PYTHON "Build the Python extension in a standalone CMake build" OFF)
option(RADIX_BUILD_BENCHMARKS "Build the native benchmark executable" OFF)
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

radix_module(core src/core/memory.cpp)
target_compile_features(radix_core PUBLIC cxx_std_20)
target_include_directories(radix_core PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>")

radix_module(arithmetic src/arithmetic/arithmetic.cpp)
radix_module(elementary src/elementary/sqrt.cpp src/elementary/exponential.cpp
    src/elementary/trigonometry.cpp src/elementary/reduction.cpp)

add_library(radix INTERFACE)
add_library(radix::radix ALIAS radix)
target_link_libraries(radix INTERFACE radix::arithmetic radix::elementary)

if(SKBUILD OR RADIX_BUILD_PYTHON)
    if(SKBUILD AND NOT PROJECT_VERSION VERSION_EQUAL SKBUILD_PROJECT_VERSION)
        message(FATAL_ERROR "Radix versions in CMake and pyproject.toml must agree")
    endif()
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_core NO_EXTRAS bindings/python/module.cpp bindings/python/core.cpp
        bindings/python/arithmetic.cpp bindings/python/elementary.cpp)
    target_link_libraries(_core PRIVATE radix::radix)
    target_compile_definitions(_core PRIVATE RADIX_VERSION="${PROJECT_VERSION}")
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
    install(TARGETS radix radix_core radix_arithmetic radix_elementary
        EXPORT RadixTargets ARCHIVE DESTINATION lib)
    install(DIRECTORY include/ DESTINATION include)
    install(EXPORT RadixTargets NAMESPACE radix:: FILE RadixConfig.cmake DESTINATION lib/cmake/Radix)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/RadixConfigVersion.cmake" DESTINATION lib/cmake/Radix)
    install(FILES LICENSE DESTINATION share/licenses/Radix)
endif()
