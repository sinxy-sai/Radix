#pragma once

namespace radix::gpu::source {

// Operate on the stored significand. In particular no floating multiply
// can flush a subnormal during frexp, or round twice during ldexp.
inline constexpr auto scale_ops = R"(
#define RDX_ONE ((word_t)1<<RDX_F)
#define RDX_INF ((word_t)(2*RDX_BIAS+1)<<RDX_F)
#define RDX_SIGN ((word_t)(2*RDX_BIAS+2)<<RDX_F)
FN int rdx_normalize(word_t m){
    return rdx_clz(m)-((int)(sizeof(word_t)*8)-RDX_F-1);
}
FN int rdx_exponent(real x){
    word_t m=rdx_bits(x)&(RDX_SIGN-1);
    if(!m || m>=RDX_INF)return 0;
    int e=(int)(m>>RDX_F);
    return (e?e:1-rdx_normalize(m))+(1-RDX_BIAS);
}
FN real rdx_scale(real x,int shift){
    word_t bits=rdx_bits(x), sign=bits&RDX_SIGN, m=bits&(RDX_SIGN-1);
    if(!m || m>=RDX_INF || !shift)return x;
    int e=(int)(m>>RDX_F);
    if(!e){
        int n=rdx_normalize(m);
        e=1-n;
        m<<=n;
    }
    m&=RDX_ONE-1;
    e+=shift;
    if(e>2*RDX_BIAS)return rdx_value(sign|RDX_INF);
    if(e>0)return rdx_value(sign|((word_t)e<<RDX_F)|m);
    if(e< -RDX_F)return rdx_value(sign);
    int n=1-e;
    m|=RDX_ONE;
    word_t midpoint=(word_t)1<<(n-1);
    word_t rounded=((m+midpoint-1)+((m>>n)&1))>>n;
    return rdx_value(sign|rounded);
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
    word_t ix=rdx_bits(x), iy=rdx_bits(y);
    word_t ax=ix&(RDX_SIGN-1), ay=iy&(RDX_SIGN-1);
    if(!ax || !ay)return x/y;
    if(ax>=RDX_INF || ay>RDX_INF)return rdx_value(RDX_INF|1);
    int neg=((ix^iy)&RDX_SIGN)!=0;
    if(ax<ay)return neg?(real)-1:(real)0;

    // Divide normalized significands. Some devices give a quotient
    // within a few ulps, then FMA recovers the residual without underflow.
    real a=rdx_value(ax), b=rdx_value(ay);
    int ea=rdx_exponent(a), eb=rdx_exponent(b);
    a=rdx_scale(a,-ea);
    b=rdx_scale(b,-eb);
    real v=a/b;
    v+=fma(-v,b,a)/b;
    real delta=fma(-v,b,a);
    real adj=rdx_value(delta<0?rdx_bits(v)-1:rdx_bits(v)+1);
    if(2*fabs(delta)>fabs(adj-v)*b){
        v=adj;
        delta=fma(-v,b,a);
    }
    int e=ea-eb;
    real ratio=rdx_scale(v,e);
    real q=trunc(ratio);
    if(q!=ratio){
        if(neg)q+=1;
    }else if(q<=(real)(RDX_ONE*2)){
        if(neg && delta>0)q+=1;
        if(!neg && delta<0)q-=1;
    }else if(rdx_bits(q)&1){
        // Only an odd candidate can cross a midpoint when flooring an
        // already integral floating quotient. Compare in the scaled binade.
        real gap=v-rdx_value(rdx_bits(v)-1);
        if(fma(gap*(real)0.5f,b,neg?-delta:delta)<rdx_scale(b,-e))
            q=rdx_value(neg?rdx_bits(q)+1:rdx_bits(q)-1);
    }
    return neg?-q:q;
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

} // namespace radix::gpu::source
