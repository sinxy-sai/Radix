#pragma once
namespace radix::gpu::source {

inline constexpr auto real_pi = R"(
FN real rdx_rotate_pi(real x,int cosine){
    word_t mag=rdx_bits(x)&(RDX_SIGN-1);
    if(mag>=RDX_INF)return cx_nan();
    if(mag<((word_t)(RDX_BIAS-RDX_F-3)<<RDX_F)){
        if(cosine)return 1;
        if(!mag)return x;
        int k=rdx_exponent(x);
        return dd_scale(dd_times(dd_pi_2(),rdx_scale(x,1-k)),k);
    }
    // Remove even integers first. Both subtractions are exact even
    // when all representable inputs in the binade are integers.
    real a=rdx_value(mag);
    real t=a-2*trunc(a*(real)0.5f);
    // Keep the nearest float below one quarter on the lower side.
    // Adding 1/2 before truncation could move it to the next quadrant.
    int n=(int)(2*t);
    if(2*t-(real)n>=(real)0.5f)++n;
    t-=n*(real)0.5f;
    n+=cosine;
    if(t==0&&!(n&1))return cosine?(real)0:copysign((real)0,x);
    pair_t r=dd_times(dd_pi_2(),2*t);
#if RDX_F == 52
    pair_t y=rdx_grid_rotation(rdx_octant(r),n&1);
    real guard=rdx_circle_guard(y);
#else
    pair_t q=dd_mul(r,r);
    pair_t y=n&1?dd_cos(q):dd_mul(r,dd_sinc(q));
    real guard=48;
#endif
    real v=rdx_close(y,0,guard)?td_round(td_circle(td_times(td_pi_2(),2*t),n&1,0)):dd_round(y);
    if(n&2)v=-v;
    return !cosine&&x<0?-v:v;
}
FN real rdx_sinpi(real x){return rdx_rotate_pi(x,0);}
FN real rdx_cospi(real x){return rdx_rotate_pi(x,1);}
)";
inline constexpr auto real_circular = R"(
FN real rdx_rotate(real x,int op){
    word_t mag=rdx_bits(x)&(RDX_SIGN-1);
    if(mag>=RDX_INF)return cx_nan();
    if(mag<((word_t)(RDX_BIAS-(RDX_F+3)/2)<<RDX_F))return op==1?(real)1:x;
    cx_phase_t p=cx_reduce(rdx_value(mag),0);
    int n=p.q+op;
#if RDX_F == 52
    rdx_octant_t a=rdx_octant(p.r);
    if(op==2){
        pair_t c=rdx_grid_rotation(a,1),s=rdx_grid_rotation(a,0);
        pair_t y=p.q&1?dd_div(dd_neg(c),s):dd_div(s,c);
        real z=rdx_close(y,0,rdx_circle_guard(s))?rdx_trig_retry(fabs(x),p.q,op):dd_round(y);
        return x<0?-z:z;
    }
    pair_t y=rdx_grid_rotation(a,n&1);
    real guard=rdx_circle_guard(y);
#else
    pair_t r=p.r, q=dd_mul(r,r);
    if(op==2){
        pair_t c=dd_cos(q),s=dd_mul(r,dd_sinc(q));
        pair_t y=p.q&1?dd_div(dd_neg(c),s):dd_div(s,c);
        real z=rdx_close(y,0,512)?rdx_trig_retry(fabs(x),p.q,op):dd_round(y);
        return x<0?-z:z;
    }
    pair_t y=n&1?dd_cos(q):dd_mul(r,dd_sinc(q));
    real guard=512;
#endif
    real z=rdx_close(y,0,guard)?rdx_trig_retry(fabs(x),n,op):dd_round(y);
    if(n&2)z=-z;
    return !op&&x<0?-z:z;
}
FN real rdx_sin(real x){return rdx_rotate(x,0);}
FN real rdx_cos(real x){return rdx_rotate(x,1);}
FN real rdx_tan(real x){return rdx_rotate(x,2);}
)";
} // namespace radix::gpu::source
