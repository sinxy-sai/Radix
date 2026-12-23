add_executable(radix_bench native.cpp)
target_link_libraries(radix_bench PRIVATE radix::radix)
target_compile_definitions(radix_bench PRIVATE
    RADIX_BUILD_ID="${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}-$<CONFIG>"
    RADIX_VERSION="${PROJECT_VERSION}")
