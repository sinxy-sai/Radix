radix_module(linalg vector.cpp matrix.cpp views.cpp complex.cpp
    factorization/lu.cpp factorization/determinant.cpp factorization/exact_factor.cpp factorization/solve.cpp
    factorization/substitution.cpp factorization/refinement.cpp factorization/certification.cpp
    factorization/certified_step.cpp factorization/equilibration.cpp
    factorization/inverse.cpp factorization/cholesky.cpp factorization/tridiagonal.cpp
    orthogonal/kernels.cpp orthogonal/qr.cpp orthogonal/svd.cpp
    orthogonal/two_columns.cpp orthogonal/bidiagonal.cpp
    orthogonal/symmetric.cpp orthogonal/tridiagonal.cpp
    orthogonal/least_squares.cpp)
target_link_libraries(radix_linalg PRIVATE radix::arithmetic)
radix_register_kernels(linalg)
radix_register_fma(linalg
    kernels/reduce256.cpp kernels/gemv256.cpp kernels/matrix256.cpp
    gemm/gemm.cpp gemm/stream256.cpp gemm/structured256.cpp
    factorization/kernels/update256.cpp factorization/kernels/lu256.cpp factorization/kernels/sweep256.cpp
    factorization/kernels/cholesky256.cpp factorization/kernels/correction256.cpp
    orthogonal/vector256.cpp)
radix_register_avx512(linalg
    kernels/gemv512.cpp kernels/reduce512.cpp gemm/gemm512.cpp gemm/direct512.cpp
    factorization/kernels/correction512.cpp factorization/kernels/update512.cpp
    factorization/kernels/lu512.cpp factorization/kernels/sweep512.cpp factorization/kernels/cholesky512.cpp
    orthogonal/vector512.cpp)
radix_register_vnni(linalg gemm/fixed512.cpp)
