#pragma once

namespace radix::gpu::source {

inline constexpr auto positive_power = R"(
// For a dyadic result on a rounding boundary, no transcendental
// approximation can decide which neighbor is even. Keep all bits
// through the midpoint when the odd part of the power is short.
RDX_SLOW real rdx_small_power(real v,int k,int n){
    td_t p=td_real(v),r=td_real(1);
    for(int j=n;j;j>>=1){
        if(j&1)r=td_multiply(r,p);
        if(j>1)p=td_multiply(p,p);
    }
    return dd_scale_odd(r.h,pair_make(r.m,r.l),n*k,0);
}

// The ambiguous interval is narrow except for an exact halfway
// power. Recover a third word of log(x) and exp(a*log(x)) there.
// Keep the two integer multiples of ln 2 together before subtracting.
RDX_SLOW real rdx_power_retry(real x,real a,int k){
    int e=rdx_exponent(x);
    real v=rdx_scale(x,-e);
    // Write a=n/2^d in lowest terms. If x^a is a dyadic
    // midpoint, all d square roots of x must be exact, and for
    // an odd factor >=3 the numerator n cannot exceed 34.
    if(a>1&&a<32){
        real t=v,b=a;
        int shift=e;
        while(b<32&&b!=trunc(b)){
            if(shift&1){t*=2;--shift;}
            real h=sqrt(t);
            if(fma(h,h,-t)!=0)break;
            t=h;
            shift/=2;
            b*=2;
        }
        if(b==trunc(b))return rdx_small_power(t,shift,(int)b);
    }
    if(v<(real)0.70710678f){v*=2;--e;}
    td_t s=td_log_reduced(td_real(v-1));
    td_t f=td_add(td_times(td_real(a),(real)e),td_real((real)(-k)));
    td_t r=td_add(td_times(s,a),td_multiply(f,td_ln2()));
    return td_scale(td_exp_reduced(r,0),k);
}

FN real rdx_power_result(real x,real a,cx_exponential_t m){
    int k=m.k;
    real guard=(RDX_F==23?(real)64:(real)0x1p34f)*(real)(1+(k<0?-k:k));
    if(rdx_close(m.m,k,guard))return rdx_power_retry(x,a,k);
    return dd_scale(m.m,k);
}
// A real base also occurs on either complex axis. Power-of-two
// bases reduce exactly in base 2 and small integer exponents may
// end at a midpoint, so avoid introducing logarithms in those cases.
FN real rdx_positive_power(real x,real a){
    if(x==1)return 1;
    if(a==1)return x;
    if(a==-1)return (real)1/x;
    if(a==2)return x*x;
    if(a==(real)0.5f)return sqrt(x);
    int k=rdx_exponent(x);
    real v=rdx_scale(x,-k);
    if(v==(real)0.5f){
        if(fabs(a)>4096)return ((x<1)!=(a<0))?0:rdx_value(RDX_INF);
        pair_t u=dd_prod(a,(real)(k-1));
        cx_exponential_t m=cx_exponential(u,1);
        return rdx_power_result(x,a,m);
    }
    if(a>=1&&a<=64&&a==trunc(a))return rdx_small_power(v,k,(int)a);
    // The closest base to one has |log(x)| >= 2^(-RDX_F-1).
    // Test a directly before the product can overflow.
    if(fabs(a)>(RDX_F==23?(real)0x1p36f:(real)0x1p65f))
        return ((x<1)!=(a<0))?0:rdx_value(RDX_INF);
#if RDX_F==52
    pair_t t=dd_times(rdx_log_grid(dd_real(x),0),a);
    if(fabs(t.x)>750)return t.x<0?0:rdx_value(RDX_INF);
    cx_exponential_t m=rdx_exp_grid(t.x,t.y,0,0);
#else
    pair_t logt=dd_log_positive(dd_real(x),0);
    cx_exponential_t m=cx_exponential(dd_times(logt,a),0);
#endif
    return rdx_power_result(x,a,m);
}
)";

inline constexpr auto real_power = R"(
FN real rdx_pow(real x,real a){
    if(x==1||a==0)return 1;
    if(isnan(x)||isnan(a))return cx_nan();
    real t=fabs(x);
    if(isinf(a)){
        if(t==1)return 1;
        return ((t<1)!=(a<0))?0:rdx_value(RDX_INF);
    }
    int negative=(rdx_bits(x)&RDX_SIGN)!=0;
    int integer=trunc(a)==a;
    int odd=negative&&integer&&2*trunc(a*(real)0.5f)!=a;
    real v;
    if(!t||isinf(t))v=((t<1)!=(a<0))?0:rdx_value(RDX_INF);
    else if(negative&&!integer)return cx_nan();
    else v=rdx_positive_power(t,a);
    return odd?-v:v;
}
)";

} // namespace radix::gpu::source
