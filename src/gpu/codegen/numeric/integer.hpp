#pragma once

#include "../kernel.hpp"

namespace radix::gpu::source {

// Keep the two products in a pair of native words. This also works for
// binary32 devices without double precision. No fp64 emulation is needed.
inline constexpr auto complex_products = R"(
#if RDX_F == 23
#define CX_W 32
#else
#define CX_W 64
#endif
typedef struct {word_t lo,hi;} cx_words_t;
typedef struct {cx_words_t m; int e; word_t sign;} cx_term_t;

FN cx_words_t cx_words(word_t lo,word_t hi){
    cx_words_t x={lo,hi};
    return x;
}
FN cx_words_t cx_times(word_t a,word_t b){
#if RDX_F == 23
    idx_t p=(idx_t)a*b;
    return cx_words((word_t)p,(word_t)(p>>32));
#else
    word_t mask=0xffffffffu, a0=a&mask, a1=a>>32, b0=b&mask, b1=b>>32;
    word_t p=a0*b0, q=a1*b0+(p>>32), r=a0*b1+(q&mask);
    return cx_words((p&mask)|(r<<32),a1*b1+(q>>32)+(r>>32));
#endif
}

// For a nonzero term the exact value is sign * m * 2^e, where each
// factor in m has a normalized significand, including subnormals.
FN cx_term_t cx_term(real a,real b){
    word_t u=rdx_bits(a),v=rdx_bits(b);
    cx_term_t t;
    t.sign=(u^v)&RDX_SIGN;
    u&=RDX_SIGN-1;
    v&=RDX_SIGN-1;
    if(!u||!v){
        t.m=cx_words(0,0);
        t.e=0;
        return t;
    }
    int e=(int)(u>>RDX_F),f=(int)(v>>RDX_F);
    if(!e){int n=rdx_normalize(u);u<<=n;e=1-n;}
    if(!f){int n=rdx_normalize(v);v<<=n;f=1-n;}
    t.m=cx_times((u&(RDX_ONE-1))|RDX_ONE,(v&(RDX_ONE-1))|RDX_ONE);
    t.e=e+f-2*(RDX_BIAS+RDX_F);
    return t;
}

// Positive shifts use at most 20 bits. When a term is too small
// to fit, round it to odd to preserve the side of every midpoint.
FN cx_words_t cx_align(cx_words_t a,int n){
    if(!n||!(a.lo|a.hi))return a;
    if(n>0)return cx_words(a.lo<<n,(a.hi<<n)|(a.lo>>(CX_W-n)));
    n=-n;
    if(n>=2*CX_W)return cx_words(1,0);
    if(n==CX_W)return cx_words(a.hi|(word_t)(a.lo!=0),0);
    if(n>CX_W)return cx_words((a.hi>>(n-CX_W))|(word_t)((a.lo|(a.hi<<(2*CX_W-n)))!=0),0);
    word_t sticky=(word_t)((a.lo<<(CX_W-n))!=0);
    return cx_words((a.lo>>n)|(a.hi<<(CX_W-n))|sticky,a.hi>>n);
}

// A normalized result has its leading bit at position 2*CX_W-1.
// Its exponent now measures the leading bit rather than the low bit.
FN cx_term_t cx_normalize(cx_term_t t,int unit){
    int n=t.m.hi?rdx_clz(t.m.hi):CX_W+rdx_clz(t.m.lo);
    t.e=unit+2*CX_W-1-n;
    if(n>=CX_W)t.m=cx_words(0,t.m.lo<<(n-CX_W));
    else if(n)t.m=cx_words(t.m.lo<<n,(t.m.hi<<n)|(t.m.lo>>(CX_W-n)));
    return t;
}
FN cx_term_t cx_combine(cx_term_t p,cx_term_t q){
    cx_term_t t;
    t.sign=p.sign;
    t.m=cx_words(0,0);
    t.e=0;
    if(!(p.m.lo|p.m.hi)){
        if(!(q.m.lo|q.m.hi)){t.sign&=q.sign;return t;}
        p.e=q.e;
    }
    if(!(q.m.lo|q.m.hi))q.e=p.e;
    int unit=(p.e>q.e?p.e:q.e)-(2*CX_W-2*RDX_F-4);
    cx_words_t a=cx_align(p.m,p.e-unit), b=cx_align(q.m,q.e-unit);
    if(p.sign==q.sign){
        word_t lo=a.lo+b.lo;
        t.m=cx_words(lo,a.hi+b.hi+(word_t)(lo<a.lo));
    }else{
        if(a.hi<b.hi||(a.hi==b.hi&&a.lo<b.lo)){
            cx_words_t temp=a;a=b;b=temp;t.sign=q.sign;
        }
        t.m=cx_words(a.lo-b.lo,a.hi-b.hi-(word_t)(a.lo<b.lo));
        if(!(t.m.lo|t.m.hi)){t.sign=0;return t;}
    }
    return cx_normalize(t,unit);
}

FN real cx_encode(int e,word_t q,word_t sign){
    word_t scale=(word_t)(e>0?e-1:0)<<RDX_F;
    return rdx_value(sign|(scale+q));
}
FN real cx_rounded(cx_term_t t){
    int e=t.e+RDX_BIAS;
    if(!t.m.hi||e< -RDX_F)return rdx_value(t.sign);
    if(e>2*RDX_BIAS)return rdx_value(t.sign|RDX_INF);
    int drop=CX_W-1-RDX_F+(e>0?0:1-e);
    word_t q=drop==CX_W?0:t.m.hi>>drop;
    word_t guard=(word_t)1<<(drop-1);
    if((t.m.hi&guard)&&((t.m.hi&(guard-1))|t.m.lo|(q&1)))++q;
    return cx_encode(e,q,t.sign);
}

)";

inline constexpr auto complex_comparison = R"(
// A term is a signed product of a double-word significand and a
// single-word digit. The offset covers 4 times the exponent of
// half the smallest subnormal, including binary64.
typedef struct {word_t a,b,c,d;int first,neg;} cx_chunk_t;
FN cx_chunk_t cx_chunk(cx_term_t t,word_t factor,int shift,int neg){
    cx_words_t a=cx_times(t.m.lo,factor), b=cx_times(t.m.hi,factor);
    word_t lo=a.lo, mid=a.hi+b.lo, hi=b.hi+(word_t)(mid<a.hi);
    int k=t.e+shift+4608, r=k%CX_W;
    cx_chunk_t x;
    x.first=k/CX_W;
    x.neg=neg;
    x.a=lo<<r;
    x.b=(mid<<r)|(r?lo>>(CX_W-r):0);
    x.c=(hi<<r)|(r?mid>>(CX_W-r):0);
    x.d=r?hi>>(CX_W-r):0;
    return x;
}
typedef struct {word_t lo;int carry;} cx_digit_t;
FN cx_digit_t cx_accumulate(cx_digit_t s,cx_chunk_t v,int k){
    int i=k-v.first;
    word_t x=i==0?v.a:i==1?v.b:i==2?v.c:i==3?v.d:0;
    if(v.neg){
        s.carry-=s.lo<x;
        s.lo-=x;
    }else{
        s.lo+=x;
        s.carry+=s.lo<x;
    }
    return s;
}
FN int cx_sign4(cx_chunk_t a,cx_chunk_t b,cx_chunk_t c,cx_chunk_t d){
    int low=a.first<b.first?a.first:b.first,high=a.first>b.first?a.first:b.first;
    if(c.first<low)low=c.first;
    if(d.first<low)low=d.first;
    if(c.first>high)high=c.first;
    if(d.first>high)high=d.first;
    word_t seen=0;
    int carry=0;
    for(int i=low;i<=high+3;++i){
        cx_digit_t s={(word_t)carry,carry<0?-1:0};
        s=cx_accumulate(s,a,i);
        s=cx_accumulate(s,b,i);
        s=cx_accumulate(s,c,i);
        s=cx_accumulate(s,d,i);
        carry=s.carry;
        seen|=s.lo;
    }
    return carry<0?-1:(carry>0||seen?1:0);
}

)";
} // namespace radix::gpu::source
