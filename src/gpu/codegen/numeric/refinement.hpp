#pragma once

namespace radix::gpu::source {

// Re-evaluate rare ambiguous results with a third nonoverlapping word.
// Keep the series out of the ordinary path where possible. On gfx1103,
// both HIP and OpenCL returned inconsistent results in neighbouring
// lanes when only part of a wave entered an out-of-line refinement.
inline constexpr auto rounding_guard = R"(
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define RDX_SLOW __device__ __noinline__
#elif defined(__HIP__) || defined(__HIP_DEVICE_COMPILE__)
#define RDX_SLOW __attribute__((device,always_inline)) inline
#elif defined(__AMDGCN__) || defined(__AMD__)
#define RDX_SLOW static inline __attribute__((always_inline))
#elif defined(__OPENCL_VERSION__) || defined(__OPENCL_C_VERSION__)
#define RDX_SLOW static __attribute__((noinline))
#else
#define RDX_SLOW FN
#endif

// Compare the remaining low word with half a spacing on its side
// of the candidate. Account separately for a subnormal output grid.
FN int rdx_close(pair_t v,int k,real budget){
    if(!v.x||!isfinite(v.x))return 0;
    pair_t p=dd_fast(v.x,v.y);
    // A large shift can still yield a finite component after
    // multiplication by a tiny sine. Test the product exponent.
    int e=(int)((rdx_bits(p.x)&(RDX_SIGN-1))>>RDX_F)+k;
    if(e< -RDX_F||e>2*RDX_BIAS)return 0;
    real u=(real)0.5f/(real)RDX_ONE;
    // The last polynomial coefficients have single-word precision.
    // Their contribution in binary64 is < 2^-24 ulp on the reduced
    // interval. Include the error in subtracting multiples of pi/2.
#if RDX_F == 52
    budget+=(real)0x1p32f;
#endif
    real radius=(budget*u)*(u*fabs(p.x));
    if(e<=0){
        int j=k+RDX_BIAS+RDX_F-1;
        real h=fabs(rdx_scale(p.x,j));
        real l=rdx_scale(p.x<0?-p.y:p.y,j);
        // A rounded-up h may already be integral with l close to
        // -1/2. Both sides of that integer are rounding boundaries.
        return fabs(fabs((h-trunc(h))+l)-(real)0.5f)<=rdx_scale(radius,j);
    }
    word_t b=rdx_bits(p.x);
    real step=fabs(rdx_value(((rdx_bits(p.y)^b)&RDX_SIGN)?b-1:b+1)-p.x);
    return fabs((real)0.5f*step-fabs(p.y))<=radius;
}
FN real td_scale(td_t x,int k){return dd_scale_odd(x.h,pair_make(x.m,x.l),k,0);}
FN td_t td_neg(td_t x){return td_make(-x.h,-x.m,-x.l);}
FN td_t td_pair(pair_t a){return td_make(a.x,a.y,0);}
FN td_t td_quotient(td_t a,td_t b){
    real h=a.h/b.h;
    td_t diff=td_add(a,td_times(b,-h));
    real m=diff.h/b.h;
    diff=td_add(diff,td_times(b,-m));
    return td_normalize(h,m,diff.h/b.h);
}
FN td_t td_pi_2(){
#if RDX_F==23
    return td_make(RDX_PI*(real)0.5f,RDX_HALF_PI_LO,-1.7151245100058819e-15f);
#else
    return td_make(RDX_PI*(real)0.5f,RDX_HALF_PI_LO,-1.4973849048591698e-33);
#endif
}
FN td_t td_ln2(){
#if RDX_F==23
    return td_make(RDX_LN2,RDX_LN2_LO,-8.78318373858934e-17f);
#else
    return td_make(RDX_LN2,RDX_LN2_LO,5.707708438416212e-34);
#endif
}
)";

// The even and odd series share the same backwards recurrence.
// For |x| <= pi/4 the tail after term 24 is below 2^-96.
inline constexpr auto precise_circle = R"(
FN td_t td_circle(td_t x,int cosine,int hyperbolic){
    td_t q=td_multiply(x,x), p=td_real(1);
    if(!hyperbolic)q=td_neg(q);
    #pragma unroll 1
    for(int i=(RDX_F==23?24:40)+(cosine?0:1);i>1;i-=2)
        p=td_add(td_real(1),td_divide(td_multiply(q,p),(real)(i*(i-1))));
    return cosine?p:td_multiply(x,p);
}
)";

inline constexpr auto precise_phase = R"(
// Form the fractional quadrant from the same product window used by
// cx_reduce. Delay rounding until after multiplication by pi/2.
FN td_t td_phase(real x,int quadrant,int binary){
    if(x<(real)0.5f)return binary?td_times(td_ln2(),x):td_real(x);
    cx_window_t w=cx_window(x,binary);
#if RDX_F == 23
    real u=(real)0x1p-16f;
    td_t a=td_pair(dd_fast((real)(w.h>>16),(real)(w.h&65535u)*u));
    td_t b=td_pair(dd_fast((real)(w.l>>16),(real)(w.l&65535u)*u));
    td_t c=td_pair(dd_fast((real)(w.u>>16),(real)(w.u&65535u)*u));
    td_t d=td_add(a,td_times(td_add(b,td_times(c,u*u)),u*u));
#else
    real u=(real)0x1p-32f;
    td_t a=td_pair(dd_fast((real)w.h,(real)w.l*u));
    td_t b=td_pair(dd_fast((real)w.u,(real)w.v*u));
    td_t d=td_add(a,td_times(b,u*u));
#endif
    td_t rem=td_times(d,w.up?-u:u);
    int shift=((int)w.q-quadrant)&3;
    if(shift)rem=td_add(rem,td_real(shift==1?1:-1));
    return td_multiply(rem,td_pi_2());
}
RDX_SLOW real rdx_trig_retry(real x,int n,int op){
    td_t r=td_phase(x,n-(op==1),0);
    if(op!=2)return td_round(td_circle(r,n&1,0));
    td_t c=td_circle(r,1,0),s=td_circle(r,0,0);
    return td_round(n&1?td_quotient(td_neg(c),s):td_quotient(s,c));
}
)";

inline constexpr auto precise_logarithm = R"(
// After reduction |t| <= 3 - 2 sqrt(2), gaining five bits per term.
FN td_t td_odd_series(td_t t,int circular){
    td_t q=td_multiply(t,t),w=t,s=t;
    if(circular)q=td_neg(q);
    int end=circular?(RDX_F==23?71:135):(RDX_F==23?35:69);
    #pragma unroll 1
    for(int j=3;j<=end;j+=2){
        w=td_multiply(w,q);
        s=td_add(s,td_divide(w,(real)j));
    }
    return s;
}
FN td_t td_log_reduced(td_t d){
    td_t t=td_quotient(d,td_add(td_real(2),d));
    return td_times(td_odd_series(t,0),2);
}
FN td_t td_shift(td_t a,int k){
    return td_make(rdx_scale(a.h,k),rdx_scale(a.m,k),rdx_scale(a.l,k));
}
FN td_t td_log_positive(td_t x,int extra){
    int k=rdx_exponent(x.h);
    td_t m=td_shift(x,-k);
    if(m.h<(real)0.70710678f){m=td_times(m,2);--k;}
    td_t s=td_log_reduced(td_add(m,td_real(-1)));
    return td_add(s,td_times(td_ln2(),(real)(k+extra)));
}
FN td_t td_log_increment(td_t x){
    if(fabs(x.h)<=(real)0.25f)return td_log_reduced(x);
    return td_log_positive(td_add(td_real(1),x),0);
}
RDX_SLOW real rdx_log_retry(real x,int base){
    if(base==1)return td_round(td_log_increment(td_real(x)));
    td_t r=td_log_positive(td_real(x),0);
    if(base==2)r=td_quotient(r,td_ln2());
    if(base==10)r=td_quotient(r,td_log_positive(td_real(10),0));
    return td_round(r);
}
)";

inline constexpr auto precise_exponential = R"(
FN td_t td_exp_reduced(td_t r,int increment){
    td_t p=td_real(1);
    #pragma unroll 1
    for(int j=RDX_F==23?20:34;j>=2;--j)
        p=td_add(td_real(1),td_divide(td_multiply(r,p),(real)j));
    td_t m=td_multiply(r,p);
    return increment?m:td_add(td_real(1),m);
}
FN td_t td_exp(real x,int k,int binary){
    td_t r=binary?td_times(td_ln2(),x-(real)k):
                  td_add(td_real(x),td_times(td_ln2(),(real)(-k)));
    return td_exp_reduced(r,0);
}
RDX_SLOW real rdx_exp_retry(real x,int k,int op){
    if(op==2&&!k)return td_round(td_exp_reduced(td_real(x),1));
    td_t y=td_exp(x,k,op==1);
    if(op==2)y=td_add(y,td_real(-rdx_scale(1,-k)));
    return td_scale(y,k);
}
)";

inline constexpr auto precise_hyperbolic = R"(
RDX_SLOW real rdx_hyper_retry(real v,int k,int op){
    td_t a,b;
    if(!k){
        td_t x=td_real(v);
        a=td_circle(x,1,1);
        b=td_circle(x,0,1);
    }else{
        td_t m=td_exp(v,k,0),t=td_real(0);
        if(k<=RDX_F+3)t=td_quotient(td_real(rdx_scale(1,-2*k)),m);
        a=td_add(m,t);
        b=td_add(m,td_neg(t));
    }
    if(op==2)return td_round(td_quotient(b,a));
    return td_scale(op==0?b:a,k?k-1:0);
}
)";

inline constexpr auto precise_inverse = R"(
FN td_t td_root(td_t a){
    real h=sqrt(a.h);
    td_t d=td_add(a,td_pair(dd_prod(-h,h)));
    real m=d.h/(2*h);
    d=td_add(d,td_pair(dd_prod(-2*h,m)));
    return td_normalize(h,m,fma(-m,m,d.h)/(2*h));
}
FN td_t td_angle(td_t y,td_t x,int negative){
    int swap=y.h>x.h;
    td_t n=swap?x:y,d=swap?y:x;
    int near_one=n.h>d.h*(real)0.41421356f;
    td_t u=near_one?td_add(n,td_neg(d)):n;
    td_t v=near_one?td_add(n,d):d;
    td_t r=td_odd_series(td_quotient(u,v),1);
    int k=near_one;
    if(swap){k=2-k;r=td_neg(r);}
    if(negative){k=4-k;r=td_neg(r);}
    return k?td_add(td_times(td_pi_2(),(real)k*(real)0.5f),r):r;
}
RDX_SLOW real rdx_inverse_retry(real x,int op){
    real a=fabs(x);
    td_t u=td_real(a),v=td_real(1);
    if(op!=2){
        v=td_root(td_multiply(td_pair(dd_sum(1,-a)),td_pair(dd_sum(1,a))));
        if(op==1)return td_round(td_angle(v,u,x<0));
    }
    return copysign(td_round(td_angle(u,v,0)),x);
}
RDX_SLOW real rdx_inverse_hyper_retry(real x,int op){
    real a=fabs(x);
    td_t val;
    if(op==2){
        td_t t=td_quotient(td_real(2*a),td_pair(dd_sum(1,-a)));
        val=td_times(td_log_increment(t),(real)0.5f);
    }else if(a>rdx_scale(1,RDX_F+2)){
        val=td_log_positive(td_real(a),1);
    }else if(op){
        td_t b=td_pair(dd_sum(a,-1));
        td_t root=td_root(td_multiply(b,td_pair(dd_sum(a,1))));
        val=td_log_increment(td_add(b,root));
    }else{
        td_t v=td_pair(dd_prod(a,a)),one=td_real(1);
        td_t t=td_quotient(v,td_add(one,td_root(td_add(one,v))));
        val=td_log_increment(td_add(td_real(a),t));
    }
    return copysign(td_round(val),x);
}
)";

} // namespace radix::gpu::source
