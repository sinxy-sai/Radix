#pragma once

namespace radix::gpu::source {

inline constexpr auto polar_magnitude = R"(
// Compare the exact sum of squares with the square of a midpoint.
// The latter fits in two words, also for subnormal output candidates.
FN real cx_hypot_mid(real x,real y,word_t lower){
    int e=(int)(lower>>RDX_F);
    word_t digits=2*((lower&(RDX_ONE-1))|(e?RDX_ONE:0))+1;
    cx_term_t p={cx_times(digits,digits),2*((e?e:1)-RDX_BIAS-RDX_F-1),0};
    cx_term_t m=cx_normalize(p,p.e);
    cx_term_t s=cx_combine(cx_term(x,x),cx_term(y,y));
    int up=s.e!=m.e?s.e>m.e:
           s.m.hi!=m.m.hi?s.m.hi>m.m.hi:
           s.m.lo!=m.m.lo?s.m.lo>m.m.lo:(int)(lower&1);
    return rdx_value(lower+up);
}
FN real rdx_hypot(real x,real y){
    word_t u=rdx_bits(fabs(x)),v=rdx_bits(fabs(y));
    if(u==RDX_INF||v==RDX_INF)return rdx_value(RDX_INF);
    if(u>RDX_INF||v>RDX_INF)return x+y;
    real a=rdx_value(u>v?u:v),b=rdx_value(u>v?v:u);
    if(!u||!v)return a;
    int k=rdx_exponent(a);
    if(k-rdx_exponent(b)>(RDX_F+4)/2)return a;
    real h=rdx_scale(a,-k),l=rdx_scale(b,-k);
    real p=h*h,q=l*l,t=p+q;
    real tail=(q-(t-p))+(fma(h,h,-p)+fma(l,l,-q));
    real r=sqrt(t),correction=(fma(-r,r,t)+tail)*((real)0.5f/r);
#if RDX_F == 23
    real guard=(real)0x1p-41f;
#else
    real guard=(real)0x1p-99;
#endif
    real lo=r+(correction-guard),hi=r+(correction+guard);
    word_t candidate;
    if((int)(rdx_bits(lo)>>RDX_F)+k<=1){
        // Near underflow the original components are both multiples
        // of the least subnormal. Work on that grid only once.
        int unit=k+RDX_BIAS+RDX_F-1;
        real s=rdx_scale(r,unit);
        word_t j=(word_t)s;
        if(s==(real)j&&correction<0)--j;
        real d=(s-(real)j)-(real)0.5f+rdx_scale(correction,unit);
        if(fabs(d)>rdx_scale(guard,unit))return rdx_value(j+(d>0));
        candidate=j;
    }else{
        candidate=rdx_bits(lo)+((word_t)k<<RDX_F);
        if(candidate>=RDX_INF)return rdx_value(RDX_INF);
        if(lo==hi)return rdx_value(candidate);
    }
    return cx_hypot_mid(a,b,candidate);
}
)";

} // namespace radix::gpu::source
