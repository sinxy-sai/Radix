radix_module(elementary hypot.cpp decompose.cpp cbrt.cpp hyperbolic.cpp sqrt.cpp
    exponential.cpp trigonometry.cpp turns.cpp dispatch.cpp
    complex/functions.cpp complex/inverse.cpp complex/log.cpp complex/power.cpp
    complex/root.cpp complex/rotation.cpp complex/scaling.cpp
    refinement/reduction.cpp refinement/adaptive.cpp refinement/wide.cpp)
target_link_libraries(radix_elementary PRIVATE radix::arithmetic)
radix_register_kernels(elementary kernels/avx2/portable.cpp kernels/decompose.cpp)
radix_register_avx512(elementary kernels/single/avx512.cpp)
set(scalar_sources scalar/native.cpp scalar/single/power.cpp scalar/single/angles.cpp)
if(radix_fma_flags)
    radix_register_fma(elementary kernels/avx2/fma.cpp
        kernels/complex_inverse256.cpp kernels/complex_log256.cpp kernels/complex_power256.cpp
        kernels/complex_root256.cpp kernels/complex_rotation256.cpp scalar/native_extended.cpp
        ${scalar_sources})
else()
    target_sources(radix_elementary PRIVATE ${scalar_sources})
endif()
