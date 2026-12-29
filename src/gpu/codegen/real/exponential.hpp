#pragma once

namespace radix::gpu::source {

inline constexpr auto real_exponential = R"(
FN real rdx_exp_value(real x,int binary){
    if(isnan(x))return x;
#if RDX_F == 52
    if(fabs(x)>(binary?1076:750))return x<0?0:rdx_value(RDX_INF);
    cx_exponential_t m=rdx_exp_grid(x,0,binary,0);
    real guard=0;
#else
    cx_exponential_t m=cx_exponential(dd_real(x),binary);
    real guard=binary?32:32+4*fabs(x);
#endif
    return rdx_close(m.m,m.k,guard)?rdx_exp_retry(x,m.k,binary):dd_scale(m.m,m.k);
}
FN real rdx_exp(real x){return rdx_exp_value(x,0);}
FN real rdx_exp2(real x){return rdx_exp_value(x,1);}
)";
inline constexpr auto real_increment = R"(
FN real rdx_expm1(real x){
    if(isnan(x))return x;
#if RDX_F == 52
    if(x>710)return rdx_value(RDX_INF);
    if(x< -40)return -1;
    if(fabs(x)<0x1p-55)return x;
    cx_exponential_t m=rdx_exp_grid(x,0,0,1);
    real guard=fabs(x)<0.125?0x1p39:0;
    return rdx_close(m.m,m.k,guard)?rdx_exp_retry(x,m.k,2):dd_scale(m.m,m.k);
#else
    if(fabs(x)<=(real)0.375f){
        if(rdx_bits(fabs(x))<((word_t)(RDX_BIAS-RDX_F-3)<<RDX_F))return x;
        pair_t tail=dd_mul(dd_prod(x,x),dd_exp_tail(dd_real(x)));
        pair_t y=dd_add(dd_real(x),tail);
        return rdx_close(y,0,48)?rdx_exp_retry(x,0,2):dd_round(y);
    }
    if(x< -(RDX_F+2))return -1;
    cx_exponential_t m=cx_exponential(dd_real(x),0);
    pair_t y=dd_add(m.m,dd_real(-rdx_scale(1,-m.k)));
    return rdx_close(y,m.k,96+8*fabs(x))?rdx_exp_retry(x,m.k,2):dd_scale(y,m.k);
#endif
}
)";
inline constexpr auto real_hyperbolic = R"(
FN real rdx_hyperbolic(real x,int op){
    if(isnan(x))return x;
    real v=fabs(x);
    if(rdx_bits(v)<((word_t)(RDX_BIAS-(RDX_F+4)/2)<<RDX_F))return op==1?(real)1:x;
#if RDX_F == 52
    // Use expm1(2v)/(expm1(2v)+2) to avoid subtraction near zero
    // and the reciprocal in the usual exp(v) +/- exp(-v) form.
    if(op==2){
        if(v>20)return copysign((real)1,x);
        cx_exponential_t t=rdx_exp_grid(2*v,0,0,1);
        pair_t d=dd_add(t.m,dd_real(rdx_scale(2,-t.k)));
        pair_t y=dd_div(t.m,d);
        real z=rdx_close(y,0,0x1p39)?rdx_hyper_retry(v,(t.k+1)>>1,op):dd_round(y);
        return copysign(z,x);
    }
    if(v<(real)0x1p-7f){
#else
    if(v<(real)0.5f){
#endif
        pair_t t=dd_neg(dd_prod(v,v));
        pair_t a=dd_cos(t),b=dd_times(dd_sinc(t),x);
        pair_t y=op==0?b:op==1?a:dd_div(b,a);
        if(rdx_close(y,0,64)){
            real r=rdx_hyper_retry(v,0,op);
            return op==1?r:copysign(r,x);
        }
        return dd_round(y);
    }
    if(op==2&&v>RDX_F+2)return copysign((real)1,x);
#if RDX_F == 52
    if(v>711)return copysign(rdx_value(RDX_INF),op==1?(real)1:x);
    cx_exponential_t m=rdx_exp_grid(v,0,0,0);
#else
    cx_exponential_t m=cx_exponential(dd_real(v),0);
#endif
    pair_t t=dd_real(0);
    if(m.k<=RDX_F+3)
        t=dd_div(dd_real(rdx_scale(1,-2*m.k)),m.m);
    pair_t sum=dd_add(m.m,t),diff=dd_sub(m.m,t);
    pair_t y=op==1?sum:op==2?dd_div(diff,sum):diff;
    int k=op==2?0:m.k-1;
    real guard=RDX_F==23?(real)64+8*v:(v<(real)0.25f?(real)0x1p39f:(real)0x1p34f);
    real z=rdx_close(y,k,guard)?rdx_hyper_retry(v,m.k,op):dd_scale(y,k);
    return op==1?z:copysign(z,x);
}
FN real rdx_sinh(real x){return rdx_hyperbolic(x,0);}
FN real rdx_cosh(real x){return rdx_hyperbolic(x,1);}
FN real rdx_tanh(real x){return rdx_hyperbolic(x,2);}
)";
} // namespace radix::gpu::source
