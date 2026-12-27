// Built to PTX, embedded in radix_backend and loaded through the driver API.
// Arithmetic must use the same no-contraction and gradual-underflow flags as NVRTC.
using Index = unsigned long long;

#define BINARY(NAME, SUFFIX, T, EXPR)                                                       \
extern "C" __global__ void NAME##_##SUFFIX(const T* a, const T* b, T* dst, Index n) {        \
    const Index i = Index(blockIdx.x)*blockDim.x+threadIdx.x;                               \
    if (i<n) dst[i] = EXPR;                                                                 \
}
#define TERNARY(NAME, SUFFIX, T, EXPR)                                                       \
extern "C" __global__ void NAME##_##SUFFIX(const T* a, const T* b, const T* c, T* dst, Index n) { \
    const Index i = Index(blockIdx.x)*blockDim.x+threadIdx.x;                               \
    if (i<n) dst[i] = EXPR;                                                                 \
}
#define POINTWISE(SUFFIX, T, FMA)                      \
    BINARY(add, SUFFIX, T, a[i]+b[i])                  \
    BINARY(subtract, SUFFIX, T, a[i]-b[i])             \
    BINARY(multiply, SUFFIX, T, a[i]*b[i])             \
    BINARY(divide, SUFFIX, T, a[i]/b[i])               \
    TERNARY(multiply_add, SUFFIX, T, a[i]*b[i]+c[i])   \
    TERNARY(fma, SUFFIX, T, FMA(a[i],b[i],c[i]))
POINTWISE(f32, float, __fmaf_rn)
POINTWISE(f64, double, __fma_rn)

// Same partial layout, merging order and error bound as the generated dot.
// Binary32 products fit exactly in double. The error of a binary64 product
// is recovered by explicit FMA unless the host must replay a tiny product.
struct Partial {
    double hi, lo, lost, replay;

    __device__ void correct(double t) {
        const double l=lo+t, u=l-lo;
        lost+=fabs((lo-(l-u))+(t-u));
        lo=l;
    }
    __device__ void add(double x) {
        const double s=hi+x, v=s-hi;
        correct((hi-(s-v))+(x-v));
        hi=s;
    }
};

template<class T>
__device__ void dot(const T* a, const T* b, Partial* parts, Index n) {
    __shared__ Partial tile[128];
    const unsigned lane=threadIdx.x;
    Partial s{};
    for (Index j=Index(blockIdx.x)*128+lane; j<n; j+=Index(gridDim.x)*128) {
        const double x=a[j], y=b[j], p=x*y;
        s.add(p);
        if constexpr (sizeof(T)==sizeof(double)) {
            if (x!=0 && y!=0 && fabs(p)<0x1p-969) s.replay=1;
            s.correct(__fma_rn(x,y,-p));
        }
    }
    tile[lane]=s;
    __syncthreads();
    for (unsigned jump=64; jump; jump>>=1) {
        if (lane<jump) {
            const Partial other=tile[lane+jump];
            s.add(other.hi);
            s.add(other.lo);
            s.lost+=other.lost;
            s.replay+=other.replay;
            tile[lane]=s;
        }
        __syncthreads();
    }
    if (!lane) parts[blockIdx.x]=s;
}

extern "C" __global__ void dot_f32(const float* a, const float* b, Partial* dst, Index n) {
    dot(a,b,dst,n);
}
extern "C" __global__ void dot_f64(const double* a, const double* b, Partial* dst, Index n) {
    dot(a,b,dst,n);
}
