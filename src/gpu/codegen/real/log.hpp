#pragma once

namespace radix::gpu::source {
inline constexpr auto real_logarithm = R"(
// A low word can itself land on a midpoint. Retain the sign of
// the cubic term until the last rounding of x-x^2/2+x^3/3.
FN real rdx_log_tiny(real x){
    if(!x)return x;
    pair_t tail=dd_mul(dd_prod(x,x),pair_make((real)-0.5f,x/3));
    return dd_scale_odd(x,dd_fast(tail.x,tail.y),0,-1);
}
FN real rdx_log_base(real x,int base){
    word_t m=rdx_bits(x)&(RDX_SIGN-1);
    if(!m)return -rdx_value(RDX_INF);
    if((rdx_bits(x)&RDX_SIGN)||isnan(x))return cx_nan();
    if(m==RDX_INF)return x;
    if(!base&&fabs(x-1)<rdx_scale(1,-RDX_F+3))return rdx_log_tiny(x-1);
#if RDX_F == 52
    pair_t p=dd_log_base(rdx_log_grid(dd_real(x),0),base);
    return rdx_close(p,0,0x1p35)?rdx_log_retry(x,base):dd_round(p);
#else
    pair_t p=dd_log_base(dd_log_positive(dd_real(x),0),base);
    return rdx_close(p,0,64)?rdx_log_retry(x,base):dd_round(p);
#endif
}
FN real rdx_log(real x){return rdx_log_base(x,0);}
FN real rdx_log2(real x){return rdx_log_base(x,2);}
FN real rdx_log10(real x){return rdx_log_base(x,10);}
FN real rdx_log1p(real x){
    if(x<=-1)return x==-1?-rdx_value(RDX_INF):cx_nan();
    if(!isfinite(x))return x;
    word_t mag=rdx_bits(x)&(RDX_SIGN-1);
    if(mag<((word_t)(RDX_BIAS-RDX_F-3)<<RDX_F))return x;
    if(mag<((word_t)(RDX_BIAS-RDX_F+3)<<RDX_F))return rdx_log_tiny(x);
#if RDX_F == 52
    pair_t p=rdx_log_increment(dd_real(x));
    return rdx_close(p,0,0x1p36)?rdx_log_retry(x,1):dd_round(p);
#else
    pair_t p=fabs(x)<=(real)0.25f?dd_log1p_small(dd_real(x)):dd_log_positive(dd_sum(1,x),0);
    return rdx_close(p,0,64)?rdx_log_retry(x,1):dd_round(p);
#endif
}
)";
} // namespace radix::gpu::source
