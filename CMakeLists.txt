cmake_minimum_required(VERSION 3.20)
project(Radix VERSION 0.1.0 LANGUAGES CXX)

add_library(radix STATIC
    src/scalar.cpp
    src/linalg.cpp
    src/signal.cpp
)
add_library(radix::radix ALIAS radix)
target_compile_features(radix PUBLIC cxx_std_20)
target_include_directories(radix PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>"
)
set_target_properties(radix PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_EXTENSIONS OFF)
if(MSVC)
    target_compile_options(radix PRIVATE /W4 /fp:precise /utf-8)
else()
    target_compile_options(radix PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)
endif()

if(SKBUILD)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_core bindings/python.cpp)
    target_link_libraries(_core PRIVATE radix::radix)
    target_compile_definitions(_core PRIVATE RADIX_VERSION="${PROJECT_VERSION}")
    install(TARGETS _core LIBRARY DESTINATION radix RUNTIME DESTINATION radix)
elseif(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    include(CTest)
    if(BUILD_TESTING)
        add_executable(radix_tests tests/native.cpp)
        target_link_libraries(radix_tests PRIVATE radix::radix)
        add_test(NAME radix_native COMMAND radix_tests)
    endif()
    install(TARGETS radix EXPORT RadixTargets ARCHIVE DESTINATION lib)
    install(DIRECTORY include/ DESTINATION include)
    install(EXPORT RadixTargets NAMESPACE radix:: FILE RadixConfig.cmake DESTINATION lib/cmake/Radix)
endif()
