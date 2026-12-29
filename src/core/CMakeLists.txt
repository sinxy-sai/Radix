radix_module(core
    memory/aligned.cpp memory/allocator.cpp memory/pool.cpp memory/workspace.cpp
    array/program.cpp array/plan.cpp array/shape.cpp array/strides.cpp array/broadcast.cpp
    array/iterator.cpp array/map.cpp array/overlap.cpp array/reduction.cpp
    execution/executor.cpp execution/scheduler.cpp execution/thread_pool.cpp
    numeric/complex.cpp numeric/exact.cpp numeric/products.cpp numeric/conversion.cpp
    numeric/promotion.cpp numeric/precision.cpp
    # CPU dispatch is shared by all modules, even without a device runtime.
    backend/simd/features.cpp backend/simd/topology.cpp backend/registry.cpp)
target_link_libraries(radix_core PUBLIC Threads::Threads)
if(MSVC)
    set_source_files_properties(backend/simd/features.cpp execution/executor.cpp
        PROPERTIES COMPILE_DEFINITIONS _CRT_SECURE_NO_WARNINGS)
endif()
radix_register_kernels(core)
radix_register_fma(core numeric/hypot_fma.cpp numeric/complex_fma.cpp)
radix_register_avx512(core backend/simd/interleaved512.cpp)
target_compile_features(radix_core PUBLIC cxx_std_20)
target_include_directories(radix_core PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>")
