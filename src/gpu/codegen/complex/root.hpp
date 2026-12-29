#pragma once

namespace radix::gpu::source {

inline constexpr auto complex_root = R"(
// For m halfway between two candidates, compare 4 m^2 (m^2 +/- x)
// to y^2. Split m^4 into the two products of m^2 and its own words.
// This reuses the four-term comparison from complex division.
FN real cx_root_mid(real x,real y,word_t lower,int large){
    int e=(int)(lower>>RDX_F);
    word_t digits=2*((lower&(RDX_ONE-1))|(e?RDX_ONE:0))+1;
    cx_term_t t={cx_times(digits,digits),2*((e?e:1)-RDX_BIAS-RDX_F-1),0};
    int xe=rdx_exponent(x);
    word_t mx=rdx_bits(x)?(rdx_bits(rdx_scale(x,-xe))&(RDX_ONE-1))|RDX_ONE:0;
    cx_chunk_t a=cx_chunk(t,t.m.lo,2+t.e,0);
    cx_chunk_t b=cx_chunk(t,t.m.hi,2+t.e+CX_W,0);
    cx_chunk_t c=cx_chunk(t,mx,xe+1-RDX_F,large);
    cx_chunk_t d=cx_chunk(cx_term(y,y),1,0,1);
    int side=cx_sign4(a,b,c,d);
    return rdx_value(lower+(side<0||(!side&&(lower&1))));
}

FN real cx_root_round(real x,real y,real h,real l,int shift,int large){
#if RDX_F == 23
    real guard=h*(real)0x1p-38f;
#else
    real guard=h*(real)0x1p-95;
#endif
    int e=(int)(rdx_bits(h)>>RDX_F)+shift;
    if(e<=1){
        // The reciprocal and the product can together move the leading
        // estimate past an entire subnormal step. Renormalize first.
        real rounded=h+l;
        l-=rounded-h;
        h=rounded;
        e=(int)(rdx_bits(h)>>RDX_F)+shift;
    }
    if(e<=1){
        if(e< -RDX_F)return 0;
        // Use units of the smallest subnormal. No preliminary
        // rounding to the normal precision is allowed at a half step.
        int unit=shift+RDX_BIAS+RDX_F-1;
        real s=rdx_scale(h,unit);
        word_t q=(word_t)s;
        if(s==(real)q&&l<0&&q)--q;
        real d=(s-(real)q)-(real)0.5f+rdx_scale(l,unit);
        if(fabs(d)>rdx_scale(guard,unit))return rdx_value(q+(d>0));
        return cx_root_mid(x,y,q,large);
    }
    real lo=h+(l-guard),hi=h+(l+guard);
    word_t candidate=rdx_bits(lo)+((word_t)shift<<RDX_F);
    if(lo==hi)return rdx_value(candidate);
    return cx_root_mid(x,y,candidate,large);
}

FN pair_t cx_sqrt(pair_t z){
    real x=fabs(z.x),y=fabs(z.y);
    if(isinf(z.y))return pair_make(y,z.y);
    if(isinf(z.x)){
        if(z.x>0)return pair_make(x,isnan(z.y)?z.y:copysign((real)0,z.y));
        return pair_make(isnan(z.y)?y:(real)0,copysign(x,z.y));
    }
    if(isnan(x)||isnan(y))return pair_make(x+y,x+y);
    if(!(rdx_bits(x)|rdx_bits(y)))return pair_make(0,z.y);
    // Normalize by an even power. A tiny y can be ignored in
    // hypot but still determines every bit of the small component.
    int k=rdx_exponent(rdx_bits(x)>rdx_bits(y)?x:y)>>1;
    int ey=rdx_exponent(y),tiny=ey-2*k< -(RDX_F+9);
    real a=rdx_scale(x,-2*k),b=tiny?(real)0:rdx_scale(y,-2*k);
    real numerator=tiny?rdx_scale(y,-ey):b;
    real xx=a*a,yy=b*b,s=xx+yy,v=s-xx;
    real tail=((xx-(s-v))+(yy-v))+(fma(a,a,-xx)+fma(b,b,-yy));
    real r=sqrt(s),dr=(fma(-r,r,s)+tail)*((real)0.25f/r);
    real h=(a+r)*(real)0.5f,t=sqrt(h),inv=(real)0.5f/t;
    real dt=inv*(fma(-t,t,h)+((a-(2*h-r))*(real)0.5f+dr));
    real major=cx_root_round(x,y,t,dt,k,1),minor=0;
    if(rdx_bits(y)){
        real u=numerator*inv;
        real du=inv*fma(-2*dt,u,fma(-2*t,u,numerator));
        minor=cx_root_round(x,y,u,du,tiny?ey-k:k,0);
    }
    return (rdx_bits(z.x)&RDX_SIGN)?pair_make(minor,copysign(major,z.y)):
                                   pair_make(major,copysign(minor,z.y));
}
)";

} // namespace radix::gpu::source
