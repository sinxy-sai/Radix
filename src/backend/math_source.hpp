#pragma once

namespace radix::gpu::source {

// All backends compile this source with implicit contraction disabled.
// The base-2 decomposition also works on devices without a frexp overload.
inline constexpr auto scale_ops = R"(
FN int rdx_exponent(real x) {
    x=fabs(x);
    if(x==0 || !isfinite(x)) return 0;
    int e=0;
    while(x>=(real)0x1p32f){x*=(real)0x1p-32f; e+=32;}
    while(x<(real)0x1p-32f){x*=(real)0x1p32f; e-=32;}
    while(x>=1){x*=(real)0.5f; ++e;}
    while(x<(real)0.5f){x*=2; --e;}
    return e;
}
FN real rdx_scale(real x,int e) {
    if(x==0 || !isfinite(x)) return x;
    // Avoid repeated rounding on the subnormal grid. This factor is
    // applied last so any intermediate subnormal necessarily rounds to zero.
    real last=(real)1;
    if(e< -64){last=(real)0x1p-64f;e+=64;}
    while(e>32){x*=(real)0x1p32f;e-=32;}
    while(e< -32){x*=(real)0x1p-32f;e+=32;}
    real k=1;
    while(e>0){k*=2;--e;}
    while(e<0){k*=(real)0.5f;++e;}
    return (x*k)*last;
}
)";

inline constexpr auto real_ops = R"(
FN real rdx_mantissa(real a){return rdx_scale(a,-rdx_exponent(a));}
FN int rdx_scale_exponent(real b){
    if(isnan(b) || b< -4096)return -4096;
    return b>4096?4096:(int)b;
}
FN real rdx_ldexp(real a,real b){
    if(isnan(b))return b;
    return rdx_scale(a,rdx_scale_exponent(b));
}
FN real rdx_fractional(real a){return copysign(isinf(a)?(real)0:a-trunc(a),a);}
FN real rdx_integral(real a){return trunc(a);}
FN real rdx_rint(real a) {
    if(!isfinite(a))return a;
    real n=floor(fabs(a)), r=fabs(a)-n;
    return copysign(n+(real)(r>(real)0.5f || (r==(real)0.5f && fmod(n,(real)2)!=0)),a);
}
FN real rdx_remainder(real x,real y) {
    real r=fmod(x,y);
    if(isnan(r))return r;
    if(r==0)return copysign((real)0,y);
    return (r<0)!=(y<0)?r+y:r;
}
FN real rdx_floor_divide(real x,real y) {
    real r=fmod(x,y);
    if(y==0)return x/y;
    if(isnan(r))return r;
    real q=(x-r)/y;
    if(r!=0 && ((r<0)!=(y<0)))q-=1;
    return q==0?copysign((real)0,x/y):rdx_rint(q);
}
FN real rdx_minimum(real x,real y){
    if(isnan(x))return x;
    if(x==0 && y==0)return copysign((real)1,x)<0?x:y;
    return x<y?x:y;
}
FN real rdx_maximum(real x,real y){return -rdx_minimum(-x,-y);}
FN real rdx_fmin(real x,real y){return isnan(x)?y:(isnan(y)?x:rdx_minimum(x,y));}
FN real rdx_fmax(real x,real y){return -rdx_fmin(-x,-y);}
FN real rdx_clip(real x,real lo,real hi){return rdx_minimum(rdx_maximum(x,lo),hi);}
FN real rdx_sinpi(real x){
    real r=fmod(x,(real)2), a=fabs(r);
    if(a==0 || a==1)return copysign((real)0,x);
    if(a>1){a=2-a;r=-r;}
    real t=a>(real)0.5f?1-a:a;
    return copysign(t>(real)0.25f?cos(RDX_PI*((real)0.5f-t)):sin(RDX_PI*t),r);
}
FN real rdx_cospi(real x){
    real a=fabs(fmod(x,(real)2));
    if(a>1)a=2-a;
    if(a==(real)0.5f)return (real)0;
    real t=a>(real)0.5f?1-a:a;
    real v=t>(real)0.25f?sin(RDX_PI*((real)0.5f-t)):cos(RDX_PI*t);
    return a>(real)0.5f?-v:v;
}
)";

inline constexpr auto complex_extra = R"(
FN pair_t cx_scale(pair_t z,real k){return pair_make(z.x*k,z.y*k);}
FN pair_t cx_i(pair_t z){return pair_make(-z.y,z.x);}
FN pair_t cx_mi(pair_t z){return pair_make(z.y,-z.x);}
FN pair_t cx_exp2(pair_t z){return cx_exp(cx_scale(z,RDX_LN2));}
FN pair_t cx_log2(pair_t z){return cx_scale(cx_log(z),1/RDX_LN2);}
FN pair_t cx_log10(pair_t z){return cx_scale(cx_log(z),1/RDX_LN10);}
FN pair_t cx_log1p(pair_t z){
    if(fabs(z.x)>(real)0.5f || fabs(z.y)>(real)0.5f)return cx_log(pair_make(1+z.x,z.y));
    return pair_make((real)0.5f*log1p(z.x*(2+z.x)+z.y*z.y),atan2(z.y,1+z.x));
}
FN pair_t cx_expm1(pair_t z){
    if(fabs(z.x)>(real)0.5f || fabs(z.y)>(real)0.5f){pair_t r=cx_exp(z);r.x-=1;return r;}
    real s=sin(z.y*(real)0.5f);
    return pair_make(expm1(z.x)*cos(z.y)-2*s*s,exp(z.x)*sin(z.y));
}
FN pair_t cx_pow(pair_t a,pair_t b){
    if(b.x==0 && b.y==0)return pair_make(1,0);
    if(a.x==0 && a.y==0 && b.y==0 && b.x>0)return pair_make(0,0);
    if(b.y==0)return cx_exp(cx_scale(cx_log(a),b.x));
    return cx_exp(cx_mul(cx_log(a),b));
}
FN pair_t cx_sinh(pair_t z){return cx_mi(cx_sin(cx_i(z)));}
FN pair_t cx_cosh(pair_t z){return cx_cos(cx_i(z));}
FN pair_t cx_tanh(pair_t z){
    real x=fabs(z.x), y=z.y;
    if(x>(real)10){
        real t=exp(-2*x), d=1+2*t*cos(2*y)+t*t;
        return pair_make(copysign((1-t*t)/d,z.x),2*t*sin(2*y)/d);
    }
    real u=sinh(z.x), v=cos(y), d=u*u+v*v;
    return pair_make(u*cosh(z.x)/d,v*sin(y)/d);
}
FN pair_t cx_tan(pair_t z){return cx_mi(cx_tanh(cx_i(z)));}
FN pair_t cx_atanh(pair_t z){
    real x=fabs(z.x), y=fabs(z.y), m=x>y?x:y;
    if(isinf(x)||isinf(y))
        return pair_make(copysign((real)0,z.x),copysign(RDX_PI*(real)0.5f,z.y));
    if(m>(real)0x1p32f) {
        real u=x/m, v=y/m, d=u*u+v*v;
        return pair_make(copysign((u/d)/m,z.x),
                         copysign((real)0.5f*atan2((2*v)/m,-d),z.y));
    }
    real r=hypot(1-x,y);
    // Compute a difference of logs near the poles, where 4*x/r^2
    // can overflow even though the answer is small.
    real re=r<(real)0x1p-16f?(real)0.5f*(log(hypot(1+x,y))-log(r)):
            (real)0.25f*log1p((x/r)*((real)4/r));
    real im=(real)0.5f*atan2(2*y,(1-x)*(1+x)-y*y);
    if(y==0 && x==1)im=0;
    return pair_make(copysign(re,z.x),copysign(im,z.y));
}
FN pair_t cx_atan(pair_t z){return cx_mi(cx_atanh(cx_i(z)));}
// Elliptic coordinates. Obtain A-1 and A-|x| without subtracting
// nearly equal distances, including on either side of a branch cut.
FN pair_t cx_asin_acos(pair_t z,int cosine){
    real x=fabs(z.x), y=fabs(z.y);
    if(x>(real)0x1p32f || y>(real)0x1p32f) {
        // The omitted relative terms are O(1/|z|^2). Avoid forming
        // distances, their sums or their product at the top of the range.
        real re=cosine?atan2(y,z.x):atan2(z.x,y);
        real im=cx_log(z).x+RDX_LN2;
        return pair_make(re,copysign(im,cosine?-z.y:z.y));
    }
    real p=hypot(x+1,y), q=hypot(x-1,y), a=p*(real)0.5f+q*(real)0.5f;
    real delta=y==0?(real)0:y*((y/(p+x+1)+y/(q+fabs(x-1)))*(real)0.5f);
    real b=x>1?delta:1-x+delta, h=x>1?x-1+delta:delta;
    real c=sqrt(b)*sqrt(a+x), s=sqrt(h)*sqrt(a+1);
    real re=cosine?atan2(c,z.x):atan2(z.x,c);
    real im=h>(real)1?log(a)+log1p(s/a):log1p(h+s);
    if(h==0 && x<1)im=y/sqrt((1-x)*(1+x));
    return pair_make(re,copysign(im,cosine?-z.y:z.y));
}
FN pair_t cx_asin(pair_t z){return cx_asin_acos(z,0);}
FN pair_t cx_acos(pair_t z){return cx_asin_acos(z,1);}
FN pair_t cx_asinh(pair_t z){return cx_mi(cx_asin(cx_i(z)));}
FN pair_t cx_acosh(pair_t z){
    pair_t a=cx_acos(z);
    return pair_make(fabs(a.y),copysign(a.x,z.y));
}
)";

} // namespace radix::gpu::source
