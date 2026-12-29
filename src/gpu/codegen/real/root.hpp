#pragma once
namespace radix::gpu::source {

// Scale the operand into [1,8). The final root is always normal,
// including for a subnormal input. Use the low bits of an integer
// cube only when the floating comparison cannot resolve a midpoint.
inline constexpr auto real_cbrt = R"(
FN real rdx_cbrt(real x){
    word_t a=rdx_bits(x)&(RDX_SIGN-1);
    if(!a||a>=RDX_INF)return x;
    int e=rdx_exponent(x)-1;
    int k=(e+3*(RDX_BIAS+RDX_F))/3-(RDX_BIAS+RDX_F);
    real n=rdx_scale(rdx_value(a),-3*k);
#if RDX_F == 23
    real y=exp2(log2(n)*(real)0.333333343f);
    real h=y*y;
    real s=fma(-y,fma(y,y,-h),fma(-h,y,n));
    y+=s/(3*h);
#else
    // A binary32 seed has an exact square in binary64. One
    // reciprocal correction and the quadratic term in the inverse
    // Taylor series bring its error below one spacing.
    float v=exp2(log2((float)n)*0.333333343f);
    real y=(real)v,h=y*y;
    real s=fma(-h,y,n);
    real u0=(real)(1.f/(3.f*(float)h));
    real inv=fma(u0,fma(-3*h,u0,1.),u0);
    real d=s*inv;
    y+=fma(-d,d*(3*y*u0),d);
#endif
    real u=(real)0.5f/(real)RDX_ONE;
    h=y*y;
    s=fma(-y,fma(y,y,-h),fma(-h,y,n));
    if(s!=0){
        real d=copysign(u,s);
        // For h=RN(y*y), y in [1,2], |y*y-h| <= 2u. Near
        // n=(y+d)^3 the two rounded residuals and omitted terms
        // 3d(y*y-h)+3yd^2+d^3 contribute less than 56u^2.
        real r=fma(-3*d,h,s);
        int above=r>0;
        if(fabs(r)<=60*u*u){
            // In units of u^3 the true distance is <128/u, below
            // the signed word limit. n/u^3 is a multiple of 2^wordbits.
            // The midpoint divided by u is odd, so a tie is impossible.
            word_t q=(word_t)(y*(real)(RDX_ONE*2));
            q=d>0?q+1:q-1;
            above=(q*q*q&RDX_SIGN)!=0;
        }
        if(above==(d>0))y+=2*d;
    }
    return copysign(rdx_scale(y,k),x);
}
)";
} // namespace radix::gpu::source
