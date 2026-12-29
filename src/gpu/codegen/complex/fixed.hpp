#pragma once

namespace radix::gpu::source {

// Fixed point is only needed when multiplication by a very large power
// can move bits of log|z| or arg(z) across many quadrant boundaries.
// Keep one integer limb and a fractional window long enough for the
// largest possible exponent, plus the final two-word residual.
inline constexpr auto complex_fixed = R"(
#if RDX_F == 23
#define FP_WORDS 10
#else
#define FP_WORDS 37
#endif
#if defined(__METAL_VERSION__)
#define FP_LOCAL thread
#else
#define FP_LOCAL
#endif

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define FP_COLD __device__ __noinline__
#elif defined(__HIP__) || defined(__HIP_DEVICE_COMPILE__)
#define FP_COLD __attribute__((device,noinline))
#elif defined(__OPENCL_VERSION__) || defined(__OPENCL_C_VERSION__)
#define FP_COLD static __attribute__((noinline))
#else
#define FP_COLD FN
#endif
typedef struct {unsigned w[FP_WORDS+1];} fp_t;

FN void fp_clear(FP_LOCAL fp_t *a){
    #pragma unroll 1
    for(int i=0;i<=FP_WORDS;++i)a->w[i]=0;
}
FP_COLD void fp_load(FP_LOCAL fp_t *a,real x,int shift){
    fp_clear(a);
    if(!(rdx_bits(x)&(RDX_SIGN-1)))return;
    int k=rdx_exponent(x);
    idx_t m=RDX_ONE|(rdx_bits(rdx_scale(x,-k))&(RDX_ONE-1));
    int start=32*FP_WORDS+k+shift-1-RDX_F;
    if(start<0){
        if(start<=-64)return;
        m>>=-start;
        start=0;
    }
    int j=start/32,r=start%32;
    if(j<=FP_WORDS)a->w[j]=(unsigned)(m<<r);
    if(j<FP_WORDS)a->w[j+1]=(unsigned)(m>>(32-r));
    if(r&&j+2<=FP_WORDS)a->w[j+2]=(unsigned)(m>>(64-r));
}
FP_COLD void fp_add(FP_LOCAL fp_t *a,FP_LOCAL const fp_t *b,int subtract){
    unsigned mask=0u-(unsigned)subtract;
    idx_t carry=(unsigned)subtract;
    #pragma unroll 1
    for(int i=0;i<=FP_WORDS;++i){
        carry+=(idx_t)a->w[i]+(b->w[i]^mask);
        a->w[i]=(unsigned)carry;
        carry>>=32;
    }
}
FP_COLD void fp_negate(FP_LOCAL fp_t *a){
    idx_t carry=1;
    #pragma unroll 1
    for(int i=0;i<=FP_WORDS;++i){
        carry+=~a->w[i];
        a->w[i]=(unsigned)carry;
        carry>>=32;
    }
}
FN int fp_top(FP_LOCAL const fp_t *a){
    int i=FP_WORDS;
    while(i>=0&&!a->w[i])--i;
    return i;
}
FN unsigned fp_word(FP_LOCAL const fp_t *a,int i){
    return i<0||i>FP_WORDS?0:a->w[i];
}
FP_COLD void fp_shift(FP_LOCAL fp_t *a,int shift){
    if(!shift)return;
    int left=shift>0;
    int n=left?shift:-shift,j=n/32,r=n%32;
    #pragma unroll 1
    for(int i=0;i<=FP_WORDS;++i){
        int k=left?FP_WORDS-i:i;
        unsigned h=fp_word(a,left?k-j:k+j);
        unsigned b=fp_word(a,left?k-j-1:k+j+1);
        a->w[k]=left?(h<<r)|(r?b>>(32-r):0):(h>>r)|(r?b<<(32-r):0);
    }
}

// Sum diagonals of the product into a two-word carry. Discarding
// columns below the guard limb costs at most FP_WORDS low bits in
// units of the last retained limb. Skip known leading zero columns.
FP_COLD void fp_mul(FP_LOCAL fp_t *out,FP_LOCAL const fp_t *a,FP_LOCAL const fp_t *b){
    int m=fp_top(a),n=fp_top(b);
    idx_t carry=0;
    #pragma unroll 1
    for(int k=FP_WORDS-1;k<=2*FP_WORDS;++k){
        int lo=k>n?k-n:0,hi=k<m?k:m;
        unsigned extra=0;
        #pragma unroll 1
        for(int i=lo;i<=hi;++i){
            idx_t p=(idx_t)a->w[i]*b->w[k-i];
            carry+=p;
            extra+=carry<p;
        }
        if(k>=FP_WORDS)out->w[k-FP_WORDS]=(unsigned)carry;
        carry=(carry>>32)|((idx_t)extra<<32);
    }
}
FP_COLD void fp_divide_digit(FP_LOCAL fp_t *a,unsigned n){
    idx_t v=0;
    #pragma unroll 1
    for(int i=fp_top(a);i>=0;--i){
        v=(v<<32)|a->w[i];
        unsigned q=(unsigned)(v/n);
        a->w[i]=q;
        v-=(idx_t)q*n;
    }
}
FP_COLD void fp_times_digit(FP_LOCAL fp_t *a,unsigned n){
    idx_t v=0;
    #pragma unroll 1
    for(int i=0;i<=FP_WORDS;++i){
        v+=(idx_t)a->w[i]*n;
        a->w[i]=(unsigned)v;
        v>>=32;
    }
}

// The denominator lies in [1,4]. Refine the reciprocal by Newton
// iteration. Only the seed uses native floating-point division.
FP_COLD void fp_ratio(FP_LOCAL fp_t *out,FP_LOCAL const fp_t *n,FP_LOCAL const fp_t *d){
    real lead=(real)d->w[FP_WORDS]+(real)d->w[FP_WORDS-1]*(real)0x1p-32f;
    fp_t r,t,q;
    fp_load(&r,(real)1/lead,0);
    #pragma unroll 1
    for(int bits=24;bits<32*FP_WORDS;bits*=2){
        fp_mul(&t,d,&r);
        fp_negate(&t);
        t.w[FP_WORDS]+=2;
        fp_mul(&q,&r,&t);
        r=q;
    }
    fp_mul(out,n,&r);
}

// atan(t) and atanh(t) with |t| <= 1/2. Each term is at least two
// bits smaller than the last. Finish by converting to units of pi/2.
FP_COLD void fp_series(FP_LOCAL fp_t *out,FP_LOCAL const fp_t *a,FP_LOCAL const fp_t *b,int circular){
    fp_t step,power,t,u;
    if(fp_top(a)<0){fp_clear(out);return;}
    fp_ratio(&power,a,b);
    fp_mul(&step,&power,&power);
    *out=power;
    #pragma unroll 1
    for(int j=1;j<=16*FP_WORDS;++j){
        fp_mul(&t,&power,&step);
        if(fp_top(&t)<0)break;
        power=t;
        fp_divide_digit(&t,(unsigned)(2*j+1));
        fp_add(out,&t,circular&&(j&1));
    }
    #pragma unroll 1
    for(int i=0;i<FP_WORDS;++i)u.w[i]=cx_pi_word(40-FP_WORDS+i);
    u.w[FP_WORDS]=0;
    fp_mul(&t,out,&u);
    *out=t;
}

// |z|^2 = 2^e m, 1 <= m < 2. Return the sign separately: only
// the final linear combination can wrap, and only modulo four.
FP_COLD int fp_radius(FP_LOCAL fp_t *out,FP_LOCAL const fp_t *x,FP_LOCAL const fp_t *y,int k){
    fp_t a,b,c;
    fp_mul(&a,x,x);
    fp_mul(&b,y,y);
    fp_add(&a,&b,0);
    int e=2*k;
    if(a.w[FP_WORDS]>=4){fp_shift(&a,-2);e+=2;}
    else if(a.w[FP_WORDS]>=2){fp_shift(&a,-1);++e;}
    b=a;
    --a.w[FP_WORDS];
    ++b.w[FP_WORDS];
    fp_series(&c,&a,&b,0);
    #pragma unroll 1
    for(int i=0;i<FP_WORDS;++i)out->w[i]=cx_ln2_word(40-FP_WORDS+i);
    out->w[FP_WORDS]=0;
    fp_times_digit(out,(unsigned)(e<0?-e:e));
    fp_shift(out,-1);
    fp_add(out,&c,e<0);
    return e<0;
}
FP_COLD void fp_argument(FP_LOCAL fp_t *out,FP_LOCAL const fp_t *lo,FP_LOCAL const fp_t *hi,int swap,int neg){
    // Use atan(t)=pi/4-atan((1-t)/(1+t)) above the first cell.
    fp_t a=*lo,b=*hi;
    fp_shift(&a,1);
    fp_add(&a,&b,1);
    int diagonal=!(a.w[FP_WORDS]>>31);
    if(diagonal){
        a=*hi;
        fp_add(&a,lo,1);
        fp_add(&b,lo,0);
        fp_series(out,&a,&b,1);
        fp_negate(out);
        out->w[FP_WORDS-1]+=0x80000000u;
        if(out->w[FP_WORDS-1]<0x80000000u)++out->w[FP_WORDS];
    }else fp_series(out,lo,hi,1);
    if(swap){fp_negate(out);++out->w[FP_WORDS];}
    if(neg){fp_negate(out);out->w[FP_WORDS]+=2;}
}

// Scale a positive fixed-point value by the significand of a
// floating-point number, then shift by its exponent. For the phase,
// dropping integer bits above the quadrant is exact modulo four.
FP_COLD void fp_term(FP_LOCAL fp_t *out,FP_LOCAL const fp_t *value,real factor,int shift){
    fp_t m;
    int k=rdx_exponent(factor);
    fp_load(&m,factor,-k);
    fp_mul(out,&m,value);
    fp_shift(out,k+shift);
}
FN unsigned fp_lead(FP_LOCAL const fp_t *a,int i,int shift){
    unsigned x=fp_word(a,i);
    return (x<<shift)|(shift?fp_word(a,i-1)>>(32-shift):0);
}
typedef struct {pair_t m;int k;} fp_scaled_t;
FP_COLD fp_scaled_t fp_unpack(FP_LOCAL const fp_t *a,int negative){
    int i=fp_top(a);
    fp_scaled_t z={dd_real(0),0};
    if(i<0)return z;
    int s=rdx_clz((word_t)a->w[i])-(CX_W-32);
    unsigned p=fp_lead(a,i,s),q=fp_lead(a,i-1,s);
    z.k=32*(i-FP_WORDS+1)-s;
#if RDX_F==23
    real unit=(real)0x1p-16f;
    pair_t h=dd_fast((real)(p>>16),(real)(p&65535u)*unit);
    pair_t l=dd_fast((real)(q>>16),(real)(q&65535u)*unit);
#else
    real unit=(real)0x1p-32f;
    unsigned u=fp_lead(a,i-2,s),v=fp_lead(a,i-3,s);
    pair_t h=dd_fast((real)p,(real)q*unit);
    pair_t l=dd_fast((real)u,(real)v*unit);
#endif
    pair_t t=dd_add(h,cx_scale(l,unit*unit));
    z.m=cx_scale(t,negative?-unit:unit);
    return z;
}

FP_COLD pair_t cx_fixed_pow(pair_t z,pair_t w){
    real x=fabs(z.x),y=fabs(z.y);
    int swap=y>x;
    int e=rdx_exponent(swap?y:x)-1;
    fp_t lo,hi,l,t,u,v;
    fp_load(&lo,swap?x:y,-e);
    fp_load(&hi,swap?y:x,-e);
    int ls=fp_radius(&l,&lo,&hi,e);
    fp_argument(&t,&lo,&hi,swap,cx_sign(z.x));
    int ts=cx_sign(z.y),as=cx_sign(w.x),bs=cx_sign(w.y);
    // Remove a common exponent before combining the real terms.
    // Even when the answer saturates, the complex direction matters.
    int a=rdx_exponent(w.x),b=rdx_exponent(w.y);
    int common=a>b?a:b;
    if(common<0)common=0;
    fp_term(&u,&l,w.x,-common);
    fp_term(&v,&t,w.y,-common);
    if(as!=ls)fp_negate(&u);
    fp_add(&u,&v,bs==ts);
    int sign=(int)(u.w[FP_WORDS]>>31);
    if(sign)fp_negate(&u);
    fp_scaled_t energy=fp_unpack(&u,sign);
    int shift=energy.k+common;
    pair_t scale=energy.m;
    if(scale.x){
        if(shift>12)scale=dd_real(sign?-4096:4096);
        else scale=dd_mul(dd_shift(scale,shift),dd_pi_2());
    }
    cx_exponential_t m=cx_exponential(scale,0);

    fp_term(&u,&t,w.x,0);
    fp_term(&v,&l,w.y,0);
    if(as!=ts)fp_negate(&u);
    fp_add(&u,&v,bs!=ls);
    int up=(int)(u.w[FP_WORDS-1]>>31);
    int q=(int)((u.w[FP_WORDS]+(unsigned)up)&3u);
    u.w[FP_WORDS]=0u-(unsigned)up;
    if(up)fp_negate(&u);
    fp_scaled_t phase=fp_unpack(&u,up);
    if(!phase.m.x)return cx_axial_product(m,z,w,q);
    return cx_power_product(m,dd_mul(phase.m,dd_pi_2()),q,phase.k);
}
)";
} // namespace radix::gpu::source
