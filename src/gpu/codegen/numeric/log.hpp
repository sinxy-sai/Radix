#pragma once

#include "compensated.hpp"

namespace radix::gpu::source {

// The series in u^2 has coefficients 1/(2j+1) for atanh(u).
// Negating the square gives atan(u) with the same coefficients.
inline void emit_log_series(Kernel& out, bool wide) {
    const auto odd = [](int n) { return 2. * n + 1.; };
    if (wide)
        reciprocal_series<double>(out, "dd_atanc", 0, 1, 12, 23, odd);
    else
        reciprocal_series<float>(out, "dd_atanc", 0, 1, 6, 11, odd);
    out << R"(
#if RDX_F == 23
#define DD_PI2_LOG2 pair_make(2.26618004f,3.24614469e-8f)
#define DD_PI2_LOG10 pair_make(0.682188153f,2.36540139e-8f)
#define DD_TAN_PI8 pair_make(0.414213568f,-5.5990883e-9f)
#define DD_LOG2E pair_make(1.44269502f,1.92596303e-8f)
#define DD_LOG10E pair_make(0.434294492f,-1.010304995e-8f)
#else
#define DD_PI2_LOG2 pair_make(2.266180070913597,-1.7290587296149343e-16)
#define DD_PI2_LOG10 pair_make(0.6821881769209207,-3.4292220243961786e-17)
#define DD_TAN_PI8 pair_make(0.41421356237309503,1.4349369327986523e-17)
#define DD_LOG2E pair_make(1.4426950408889634,2.0355273740931033e-17)
#define DD_LOG10E pair_make(0.4342944819032518,1.098319650216765e-17)
#endif

// |x/(2+x)| <= sqrt(2)-1 divided by sqrt(2)+1.
FN pair_t dd_log1p_small(pair_t x){
    pair_t u=dd_div(x,dd_add(dd_real(2),x));
    return dd_mul(cx_scale(u,2),dd_atanc(dd_mul(u,u)));
}
FN pair_t dd_shift(pair_t p,int k){
    return pair_make(rdx_scale(p.x,k),rdx_scale(p.y,k));
}
FN pair_t dd_log_positive(pair_t x,int extra){
    int k=rdx_exponent(x.x);
    pair_t m=dd_shift(x,-k);
    if(m.x<(real)0.70710678f){m=cx_scale(m,2);--k;}
    pair_t d=dd_fast(m.x-1,m.y);
    return dd_add(dd_ln2((real)(k+extra)),dd_log1p_small(d));
}

FN pair_t cx_log_increment(pair_t t){
    if(t.x<(real)0.375f)return dd_log1p_small(t);
    return dd_log_positive(dd_add(dd_real(1),t),0);
}
FN pair_t dd_log_base(pair_t x,int base){
    return base==2?dd_mul(x,DD_LOG2E):base==10?dd_mul(x,DD_LOG10E):x;
}

// Reduce the argument to within pi/16 of 0, pi/8 or pi/4.
// Use the two coordinates directly so the cancellation in n-d
// takes place before division. The sign of y is applied last.
FN pair_t dd_atan_small(pair_t r){
    return dd_mul(r,dd_atanc(dd_neg(dd_mul(r,r))));
}
FN pair_t dd_angle(pair_t y,pair_t x,int neg,int base){
    int swap=y.x>x.x;
    pair_t n=swap?x:y,d=swap?y:x;
    int k=0;
    pair_t u=n,v=d;
    if(n.x>d.x*(real)0.66817864f){
        k=2;
        u=dd_sub(n,d);
        v=dd_add(d,n);
    }else if(n.x>d.x*(real)0.19891237f){
        k=1;
        pair_t t=DD_TAN_PI8;
        u=dd_sub(n,dd_mul(d,t));
        v=dd_add(d,dd_mul(n,t));
    }
    pair_t r=dd_atan_small(dd_div(u,v));
    if(swap){k=4-k;r=dd_neg(r);}
    if(neg){k=8-k;r=dd_neg(r);}
    // Convert the small remainder separately. Avoid rounding an
    // almost half-way angle before the final change of base.
    r=dd_log_base(r,base);
    pair_t offset=base==2?DD_PI2_LOG2:base==10?DD_PI2_LOG10:dd_pi_2();
    return k?dd_add(dd_times(offset,(real)k*(real)0.25f),r):r;
}


)";
}

inline constexpr auto complex_argument = R"(
// Form one more residual for small angles. For example
// 1/(1-2^-p) is only O(2^-2p) above an exact halfway value.
// Retain the sign of that residue by rounding the low word to odd.
FN real cx_tiny_angle(real n,pair_t d,int k,int base){
    pair_t t=dd_div(dd_real(n),d);
    if(base)return dd_scale(dd_log_base(t,base),k);
    real h=t.x;
    pair_t rem=dd_add(dd_real(fma(-h,d.x,n)),dd_prod(-h,d.y));
    real l=rem.x/d.x;
    real correction=(fma(-l,d.x,rem.x)+fma(-l,d.y,rem.y))/d.x;
    real cubic=rdx_scale(h*h*h,2*k)/(real)3;
    pair_t u=dd_sum(l,correction-cubic);
    return dd_scale_odd(h,u,k,-1);
}

RDX_SLOW real cx_argument_retry(real y,pair_t x,int neg,int base){
    td_t t=td_angle(td_real(y),td_pair(x),neg);
    if(base==2)t=td_quotient(t,td_ln2());
    if(base==10)t=td_quotient(t,td_log_positive(td_real(10),0));
    return td_round(t);
}

FN real cx_argument(pair_t a,real v,int base){
    real x=fabs(a.x),y=fabs(v);
    word_t ax=rdx_bits(x),ay=rdx_bits(y);
    int neg=(rdx_bits(a.x)&RDX_SIGN)!=0;
    if(isnan(x)||isnan(y))return x+y;
    if(!ax||!ay||isinf(x)||isinf(y)){
        real units=(!ay||(isinf(x)&&!isinf(y)))?0:
                   isinf(x)?(real)0.5f:1;
        if(neg)units=2-units;
        pair_t phi=dd_log_base(dd_times(dd_pi_2(),units),base);
        return copysign(dd_round(phi),v);
    }
    int ex=rdx_exponent(x),ey=rdx_exponent(y);
    pair_t u=neg?dd_neg(a):a;
    real phi;
    if(!neg&&ex-ey>=RDX_F-1){
        phi=cx_tiny_angle(rdx_scale(y,-ey),dd_shift(u,-ex),ey-ex,base);
    }else{
        int k=ax>ay?ex:ey;
        if(k>=-2&&k<=2)k=0;
        real b=rdx_scale(y,-k);
        pair_t d=dd_shift(u,-k);
#if RDX_F == 52
        pair_t p=dd_log_base(rdx_grid_angle(dd_real(b),d,neg),base);
#else
        pair_t p=dd_angle(dd_real(b),d,neg,base);
#endif
        phi=rdx_close(p,0,128)?cx_argument_retry(b,d,neg,base):dd_round(p);
    }
    return copysign(phi,v);
}
FN real rdx_atan2(real y,real x){return cx_argument(dd_real(x),y,0);}
)";

} // namespace radix::gpu::source
