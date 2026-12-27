#pragma once

#include "complex_exp2.hpp"

namespace radix::gpu::source {

inline constexpr auto complex_ops = R"(
FN pair_t cx_add(pair_t a,pair_t b){return pair_make(a.x+b.x,a.y+b.y);}
FN pair_t cx_sub(pair_t a,pair_t b){return pair_make(a.x-b.x,a.y-b.y);}
// Compute a*b+c*d when an intermediate product has overflowed.
// Normalize each pair separately so neither diagonal loses its low bits.
FN real cx_scaled_product(real a,real b,real c,real d){
    if(!a||!b)return c*d;
    if(!c||!d)return a*b;
    int ea=rdx_exponent(a), eb=rdx_exponent(b), ec=rdx_exponent(c), ed=rdx_exponent(d);
    int k=ea+eb>ec+ed?ea+eb:ec+ed;
    a=rdx_scale(a,-ea); b=rdx_scale(b,ea-k);
    c=rdx_scale(c,-ec); d=rdx_scale(d,ec-k);
    real p=a*b, q=c*d, s=p+q, t=s-p;
    real e=((p-(s-t))+(q-t))+(fma(a,b,-p)+fma(c,d,-q));
    return rdx_scale(s+e,k);
}
FN pair_t cx_mul(pair_t a,pair_t b){
    real r=a.x*b.x-a.y*b.y, i=a.x*b.y+a.y*b.x;
    if((!isfinite(r)||!isfinite(i))&&isfinite(a.x)&&isfinite(a.y)&&isfinite(b.x)&&isfinite(b.y)){
        if(!isfinite(r))r=cx_scaled_product(a.x,b.x,-a.y,b.y);
        if(!isfinite(i))i=cx_scaled_product(a.x,b.y,a.y,b.x);
    }
    return pair_make(r,i);
}
FN pair_t cx_div(pair_t a,pair_t b){
    real s=fabs(b.x)>fabs(b.y)?fabs(b.x):fabs(b.y);
    if((isinf(b.x)||isinf(b.y)) && isfinite(a.x) && isfinite(a.y)) {
        real u=copysign((real)isinf(b.x),b.x), v=copysign((real)isinf(b.y),b.y);
        return pair_make(copysign((real)0,a.x*u+a.y*v),copysign((real)0,a.y*u-a.x*v));
    }
    if(s==(real)0)return pair_make(a.x/b.x,a.y/b.x);
    real u=b.x/s,v=b.y/s,d=u*u+v*v;
    real x=a.x/s,y=a.y/s;
    real r=x*u+y*v,t=y*u-x*v;
    if(isfinite(r) && isfinite(t))return pair_make(r/d,t/d);
    if(!isfinite(a.x)||!isfinite(a.y)||!isfinite(s))return pair_make(r/d,t/d);
    if(b.y==(real)0)return pair_make(a.x/b.x,a.y/b.x);
    if(b.x==(real)0)return pair_make(a.y/b.y,-a.x/b.y);
    // Only the exceptional path scales before adding. The exponent
    // difference is applied after division, avoiding inf/inf and inf-inf.
    int ea=rdx_exponent(fabs(a.x)>fabs(a.y)?fabs(a.x):fabs(a.y)),eb=rdx_exponent(s);
    x=rdx_scale(a.x,-ea); y=rdx_scale(a.y,-ea);
    u=rdx_scale(b.x,-eb); v=rdx_scale(b.y,-eb); d=u*u+v*v;
    return pair_make(rdx_scale((x*u+y*v)/d,ea-eb),rdx_scale((y*u-x*v)/d,ea-eb));
}
FN pair_t cx_neg(pair_t a){return pair_make(-a.x,-a.y);}
FN pair_t cx_conj(pair_t a){return pair_make(a.x,-a.y);}
#define RDX_EXP_LIMIT ((real)(RDX_F==23?80:700))
FN real cx_scale_component(real v,real m,int k){
    int e=rdx_exponent(v);
    return rdx_scale(rdx_scale(v,-e)*m,k+e);
}
// exp(x)*2^adjust times two direction components. Scale last to
// preserve signed zeros and tiny factors magnified by a large exponent.
FN pair_t cx_scaled_exp(real x,real a,real b,int adjust){
    int k=x>1500?2200:(x< -1500?-2200:(int)(x/RDX_LN2));
    real r=fabs(x)>1500?(real)0:fma(-(real)k,RDX_LN2_LO,fma(-(real)k,RDX_LN2,x));
    real m=exp(r);
    return pair_make(cx_scale_component(a,m,k+adjust),cx_scale_component(b,m,k+adjust));
}
FN real cx_phase_sin(real y){
    return (rdx_bits(y)&(RDX_SIGN-1))<RDX_ONE ? y : sin(y);
}
FN pair_t cx_exp(pair_t a){
    if(fabs(a.x)>RDX_EXP_LIMIT && isfinite(a.y))
        return cx_scaled_exp(a.x,cos(a.y),cx_phase_sin(a.y),0);
    real e=exp(a.x);return pair_make(e*cos(a.y),a.y==(real)0?a.y:e*sin(a.y));
}
FN pair_t cx_log(pair_t a){
    real x=fabs(a.x),y=fabs(a.y),s=x>y?x:y;
    if(isinf(x)||isinf(y))return pair_make(isinf(x)?x:y,atan2(a.y,a.x));
    real r=(x>y?y:x)/s;
    return pair_make(s==(real)0?log(s):log(s)+(real)0.5f*log1p(r*r),atan2(a.y,a.x));
}
FN pair_t cx_sqrt(pair_t a){
    real x=fabs(a.x),y=fabs(a.y),s=x>y?x:y;
    if(isinf(a.y))return pair_make(y,a.y);
    if(isinf(a.x)) {
        if(a.x>0)return pair_make(x,isnan(a.y)?a.y:copysign((real)0,a.y));
        return pair_make(isnan(a.y)?y:(real)0,copysign(x,a.y));
    }
    if(isnan(x)||isnan(y))return pair_make(x+y,x+y);
    if(s==(real)0)return pair_make((real)0,a.y);
    real r=sqrt(s)*sqrt((hypot(x/s,y/s)+x/s)*(real)0.5f);
    return a.x>=(real)0?pair_make(r,(a.y/r)*(real)0.5f):
                          pair_make((y/r)*(real)0.5f,copysign(r,a.y));
}
FN pair_t cx_sin(pair_t a){
    if(fabs(a.y)>RDX_EXP_LIMIT && isfinite(a.x)){
        real c=cos(a.x);
        return cx_scaled_exp(fabs(a.y),cx_phase_sin(a.x),a.y<0?-c:c,-1);
    }
    return pair_make(sin(a.x)*cosh(a.y),cos(a.x)*sinh(a.y));
}
FN pair_t cx_cos(pair_t a){
    if(fabs(a.y)>RDX_EXP_LIMIT && isfinite(a.x)){
        real s=cx_phase_sin(a.x);
        return cx_scaled_exp(fabs(a.y),cos(a.x),a.y<0?s:-s,-1);
    }
    return pair_make(cos(a.x)*cosh(a.y),-sin(a.x)*sinh(a.y));
}

FN pair_t cx_scale(pair_t z,real k){return pair_make(z.x*k,z.y*k);}
FN pair_t cx_i(pair_t z){return pair_make(-z.y,z.x);}
FN pair_t cx_mi(pair_t z){return pair_make(z.y,-z.x);}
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
        real t=exp(-2*x), s, c;
        if((rdx_bits(y)&(RDX_SIGN-1))>=RDX_INF-RDX_ONE && isfinite(y)){
            real a=sin(y), b=cos(y);
            s=2*a*b; c=b*b-a*a;
        }else{s=sin(2*y);c=cos(2*y);}
        real d=1+2*t*c+t*t;
        return pair_make(copysign((1-t*t)/d,z.x),2*t*s/d);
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

inline void emit_complex_ops(Kernel& out, bool wide, const tensor::TypedProgram& p) {
    out << (wide ? "#define RDX_LN2_LO 2.3190468138462996e-17\n"
                 : "#define RDX_LN2_LO (-1.904654299957768e-9f)\n");
    out << pair_type << complex_ops;
    for (const auto& step : p.code()) {
        if (step.instruction.op == tensor::Operation::exp2 && complex_type(step.compute)) {
            emit_complex_exp2(out, wide);
            break;
        }
    }
}

} // namespace radix::gpu::source
