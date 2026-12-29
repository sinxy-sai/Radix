radix_module(arithmetic scalar.cpp vector.cpp complex.cpp fixed_point.cpp predicates.cpp
    integer/big_int.cpp integer/magnitude.cpp integer/conversion.cpp integer/division.cpp
    integer/shift.cpp)
radix_register_kernels(arithmetic kernels/avx2.cpp kernels/predicates256.cpp
    kernels/complex256.cpp)
radix_register_fma(arithmetic kernels/remainder.cpp kernels/fma.cpp
    kernels/complex_fma.cpp)
radix_register_avx512(arithmetic kernels/avx512.cpp kernels/predicates512.cpp kernels/complex512.cpp)
