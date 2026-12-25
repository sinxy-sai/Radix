add_executable(radix_bench native.cpp)
target_link_libraries(radix_bench PRIVATE radix::radix)
target_compile_definitions(radix_bench PRIVATE
    RADIX_BUILD_ID="${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}-$<CONFIG>"
    RADIX_VERSION="${RADIX_VERSION}")

add_executable(radix_compare compare.cpp)
target_link_libraries(radix_compare PRIVATE radix::radix)
target_include_directories(radix_compare PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_compile_definitions(radix_compare PRIVATE
    RADIX_COMPARE_HAS_FMA_QUERY RADIX_COMPARE_PATHS
    RADIX_BUILD_ID="${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}-$<CONFIG>"
    RADIX_VERSION="${RADIX_VERSION}")
if(MSVC)
    target_compile_options(radix_compare PRIVATE /fp:precise)
else()
    target_compile_options(radix_compare PRIVATE -fno-fast-math -ffp-contract=off)
endif()
