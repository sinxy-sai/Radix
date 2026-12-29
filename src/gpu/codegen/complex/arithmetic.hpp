#pragma once

namespace radix::gpu::source {

inline constexpr auto complex_dot = R"(
FN int cx_infinite(pair_t z){return isinf(z.x)||isinf(z.y);}
FN real cx_direction_part(real x,int unbounded){
    if(unbounded)return copysign((real)(isinf(x)!=0),x);
    return isnan(x)?copysign((real)0,x):x;
}
FN pair_t cx_direction(pair_t z,int unbounded){
    return pair_make(cx_direction_part(z.x,unbounded),cx_direction_part(z.y,unbounded));
}
// On the ordinary path the FMA errors are exact, up to an absolute
// subnormal term. Include both product errors and the TwoSum tail.
typedef struct {real hi,lo,scale;} cx_dot_t;
FN cx_dot_t cx_dot(real a,real b,real c,real d){
    real p=a*b,q=c*d,s=p+q,t=s-p;
    real v=((p-(s-t))+(q-t))+(fma(a,b,-p)+fma(c,d,-q));
    cx_dot_t r={s,v,fabs(p)+fabs(q)};
    return r;
}
)";

inline constexpr auto complex_multiply = R"(

FN int cx_subnormal(real x){
    word_t mag=rdx_bits(x)&(RDX_SIGN-1);
    return mag && mag<RDX_ONE;
}
FN real cx_product(real a,real b,real c,real d){
    cx_dot_t t=cx_dot(a,b,c,d);
#if RDX_F == 23
    real guard=fma(t.scale,(real)0x1p-41f,(real)0x1p-120f);
#else
    real guard=fma(t.scale,(real)0x1p-99,(real)0x1p-1016);
#endif
    real low=t.hi+(t.lo-guard),high=t.hi+(t.lo+guard);
    if(low==high)return low;
    return cx_rounded(cx_combine(cx_term(a,b),cx_term(c,d)));
}

FN pair_t cx_mul(pair_t a,pair_t b){
    if(!isfinite(a.x)||!isfinite(a.y)||!isfinite(b.x)||!isfinite(b.y)){
        int u=cx_infinite(a),v=cx_infinite(b);
        if(!u&&!v)return pair_make(cx_nan(),cx_nan());
        a=cx_direction(a,u);
        b=cx_direction(b,v);
        real inf=rdx_value(RDX_INF);
        return pair_make(inf*(a.x*b.x-a.y*b.y),inf*(a.x*b.y+a.y*b.x));
    }
    // Some devices flush subnormal operands. They can still produce
    // a normal result when paired with a large exponent.
    if(cx_subnormal(a.x)||cx_subnormal(a.y)||cx_subnormal(b.x)||cx_subnormal(b.y))
        return pair_make(cx_rounded(cx_combine(cx_term(a.x,b.x),cx_term(-a.y,b.y))),
                         cx_rounded(cx_combine(cx_term(a.x,b.y),cx_term(a.y,b.x))));
    return pair_make(cx_product(a.x,b.x,-a.y,b.y),cx_product(a.x,b.y,a.y,b.x));
}
)";

inline constexpr auto complex_divide = R"(
FN pair_t cx_div_special(pair_t a,pair_t b){
    if(b.x==0&&b.y==0)return pair_make(a.x/b.x,a.y/b.x);
    if(cx_infinite(b)&&isfinite(a.x)&&isfinite(a.y)){
        b=cx_direction(b,1);
        return pair_make(copysign((real)0,a.x*b.x+a.y*b.y),copysign((real)0,a.y*b.x-a.x*b.y));
    }
    if(cx_infinite(a)&&isfinite(b.x)&&isfinite(b.y)){
        a=cx_direction(a,1);
        real inf=rdx_value(RDX_INF);
        return pair_make(inf*(a.x*b.x+a.y*b.y),inf*(a.y*b.x-a.x*b.y));
    }
    return pair_make(cx_nan(),cx_nan());
}
// Sign of 2*|numerator| - (2*digit+1)*2^unit*denominator.
FN int cx_midpoint(cx_term_t p,cx_term_t q,cx_term_t u,cx_term_t v,
                   word_t sign,word_t digit,int unit){
    word_t factor=2*digit+1;
    cx_chunk_t a=cx_chunk(p,1,1,p.sign!=sign),b=cx_chunk(q,1,1,q.sign!=sign);
    cx_chunk_t c=cx_chunk(u,factor,unit,1),d=cx_chunk(v,factor,unit,1);
    return cx_sign4(a,b,c,d);
}

// Leading-word quotient with a remainder guard. The exact significands
// are a+da and b+db with 0<=da,db<1. Only a midpoint inside the guard
// requires all four original products.
FN real cx_ratio(cx_term_t p,cx_term_t q,cx_term_t u,cx_term_t v,cx_term_t den){
    cx_term_t num=cx_combine(p,q);
    word_t a=num.m.hi,b=den.m.hi;
    if(!a)return rdx_value(num.sign);
    int delta=num.e-den.e;
    int e=delta-(a<b)+RDX_BIAS;
    if(e>2*RDX_BIAS)return rdx_value(num.sign|RDX_INF);
    if(e< -RDX_F)return rdx_value(num.sign);
    int unit=(e>0?e:1)-RDX_BIAS-RDX_F;
    int shift=delta-unit;
    word_t digit=0;
    int compare=0;
    if(shift>=0){
        word_t r=a;
        if(r>=b){r-=b;digit=1;}
        for(int i=0;i<shift;++i){
            word_t y=r<<1;
            word_t bit=(word_t)(y<r||y>=b);
            r=y-(bit?b:0);
            digit=(digit<<1)|bit;
        }
        word_t mid=b>>1, margin=((word_t)1<<shift)+digit+2;
        if(r>mid+margin)compare=1;
        if(r<mid-margin)compare=-1;
    }
    if(!compare)compare=cx_midpoint(p,q,u,v,num.sign,digit,unit);
    if(compare>0||(!compare&&(digit&1)))++digit;
    return cx_encode(e,digit,num.sign);
}

FN pair_t cx_divide_full(pair_t a,pair_t b){
    cx_term_t u=cx_term(b.x,b.x),v=cx_term(b.y,b.y);
    cx_term_t den=cx_combine(u,v);
    return pair_make(cx_ratio(cx_term(a.x,b.x),cx_term(a.y,b.y),u,v,den),
                     cx_ratio(cx_term(a.y,b.x),cx_term(-a.x,b.y),u,v,den));
}

FN pair_t cx_bounds(cx_dot_t n,cx_dot_t d,real inv){
    real q=n.hi*inv;
    real rem=fma(-q,d.hi,n.hi)+fma(-q,d.lo,n.lo);
#if RDX_F == 23
    real guard=n.scale*(real)0x1p-37f;
#else
    real guard=n.scale*(real)0x1p-95;
#endif
    return pair_make(fma(inv,rem-guard,q),fma(inv,rem+guard,q));
}
FN int cx_regular(real x){
    word_t exponent=(rdx_bits(x)&(RDX_SIGN-1))>>RDX_F;
    unsigned limit=RDX_F==23?15:199;
    return exponent-(RDX_BIAS-limit)<=2*limit;
}
FN pair_t cx_div(pair_t a,pair_t b){
    if(!isfinite(a.x)||!isfinite(a.y)||!isfinite(b.x)||!isfinite(b.y)||
       (!(rdx_bits(b.x)&(RDX_SIGN-1))&&!(rdx_bits(b.y)&(RDX_SIGN-1))))
        return cx_div_special(a,b);
    if(cx_regular(a.x)&&cx_regular(a.y)&&cx_regular(b.x)&&cx_regular(b.y)){
        cx_dot_t d=cx_dot(b.x,b.x,b.y,b.y);
        real inv=(real)1/d.hi;
        pair_t r=cx_bounds(cx_dot(a.x,b.x,a.y,b.y),d,inv);
        pair_t i=cx_bounds(cx_dot(a.y,b.x,-a.x,b.y),d,inv);
        if(r.x==r.y&&i.x==i.y&&r.x!=0&&i.x!=0)return pair_make(r.x,i.x);
    }
    return cx_divide_full(a,b);
}
)";

} // namespace radix::gpu::source
