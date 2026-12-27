#pragma once

namespace radix::gpu::source {

// Each addition has two error-free transforms. Bound all discarded bits
// before deciding whether the host must replay a dot product.
inline constexpr auto accumulator = R"(
typedef struct { acc_t hi,lo,lost,pad; } partial_t;
FN partial_t zero_acc(){partial_t v={0,0,0,0};return v;}
FN partial_t add_term(partial_t a,acc_t b) {
#ifdef __METAL_VERSION__
    // Possible flush-to-zero in a sum or its residual. A non-finite bound
    // requests replay from the original input bits on the host.
    uint bits=as_type<uint>(b)&0x7fffffffu;
    if(bits && bits<0x0d800000u) a.lost=as_type<float>(0x7f800000u);
#endif
    acc_t s=a.hi+b,v=s-a.hi,t=(a.hi-(s-v))+(b-v);
    acc_t l=a.lo+t,u=l-a.lo;
    a.lost+=fabs((a.lo-(l-u))+(t-u));
    a.hi=s;a.lo=l;
    return a;
}
)";

} // namespace radix::gpu::source
