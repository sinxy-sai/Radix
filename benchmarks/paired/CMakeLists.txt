# Compile one copy of the driver against each checkout's own headers
# and libraries. Only the operations shared by the two releases are used.
cmake_minimum_required(VERSION 3.21)
project(RadixComparison LANGUAGES CXX)
set(RADIX_SOURCE "${CMAKE_CURRENT_LIST_DIR}/../.." CACHE PATH "Radix source tree under test")
get_filename_component(tree "${RADIX_SOURCE}" REALPATH)
if(NOT EXISTS "${tree}/include/radix/radix.hpp")
    message(FATAL_ERROR "RADIX_SOURCE must point to a Radix source tree")
endif()
add_subdirectory("${tree}" library EXCLUDE_FROM_ALL)
get_directory_property(version DIRECTORY "${tree}" DEFINITION RADIX_VERSION)
add_executable(radix_compare ../compare.cpp)
target_include_directories(radix_compare PRIVATE "${tree}/src")
target_link_libraries(radix_compare PRIVATE radix::elementary radix::arithmetic)
target_compile_definitions(radix_compare PRIVATE
    RADIX_COMPARE_HAS_FMA_QUERY RADIX_COMPARE_REUSE
    RADIX_BUILD_ID="${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}-$<CONFIG>"
    RADIX_VERSION="${version}")
if(MSVC)
    target_compile_options(radix_compare PRIVATE /fp:precise)
else()
    target_compile_options(radix_compare PRIVATE -fno-fast-math -ffp-contract=off)
endif()
