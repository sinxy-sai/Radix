#pragma once

#include "kernel.hpp"
#include "core/numeric/ln2_quadrants.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::gpu::source {

// The reduced exponential and circular factors must retain their low
// words through multiplication. Generate the three Horner chains from
// the same coefficients on every device, including float-only devices.
template <class T> inline void exp2_series(Kernel& out, const char* name, int start, int step) {
    const auto literal = [&](T x) {
        if constexpr (sizeof(T) == 8)
            out << "rdx_value(" << std::bit_cast<std::uint64_t>(x) << "ULL)";
        else
            out << "rdx_value(" << std::bit_cast<std::uint32_t>(x) << "u)";
    };
    const auto coefficient = [&](int n, bool pair) {
        // The factorials through 22! are exactly representable in double.
        double d = 1.;
        for (int k = 2; k <= n; ++k) d *= k;
        if (step == 2 && (n & 2)) d = -d;
        const auto hi = static_cast<T>(1. / d);
        if (pair) out << "pair_make(";
        literal(hi);
        if (pair) {
            out << ',';
            literal(static_cast<T>(std::fma(-double(hi), d, 1.) / d));
            out << ')';
        }
    };
    constexpr bool wide = sizeof(T) == 8;
    const int end = step == 1 ? (wide ? 18 : 12) : (wide ? 22 : 14) + start;
    const int split = step == 1 ? 8 : 12 + start;
    out << "FN pair_t " << name << "(pair_t r){\nreal t=";
    coefficient(end, false);
    out << ";\n";
    for (int n = end - step; n >= split; n -= step) {
        out << "t=fma(t,r.x,";
        coefficient(n, false);
        out << ");\n";
    }
    out << "pair_t p=pair_make(t,0);\n";
    for (int n = split - step; n >= start; n -= step) {
        out << "p=exp2_step(r,p,";
        coefficient(n, true);
        out << ");\n";
    }
    out << "return p;}\n";
}

inline void emit_exp2_series(Kernel& out, bool wide) {
    out << R"(
FN pair_t exp2_sum(real a,real b){
    real s=a+b;return pair_make(s,b-(s-a));
}
FN pair_t exp2_mul(pair_t a,pair_t b){
    real h=a.x*b.x;
    return pair_make(h,fma(a.x,b.x,-h)+fma(a.x,b.y,a.y*b.x));
}
// |r*p| < |c|/2, so c.x-h recovers the full product correction.
FN pair_t exp2_step(pair_t r,pair_t p,pair_t c){
    real h=fma(r.x,p.x,c.x), e=fma(r.x,p.x,c.x-h);
    return pair_make(h,fma(r.x,p.y,fma(r.y,p.x,c.y+e)));
}
FN pair_t exp2_ln2(real x){
    real h=x*RDX_LN2;
    return pair_make(h,fma(x,RDX_LN2,-h)+x*RDX_LN2_LO);
}
FN pair_t exp2_neg(pair_t x){return pair_make(-x.x,-x.y);}
FN real exp2_scale(pair_t a,pair_t b,int k){
    pair_t p=exp2_mul(a,b);
    real h=p.x+p.y;
    word_t bits=rdx_bits(h), mag=bits&(RDX_SIGN-1);
    int e=(int)(mag>>RDX_F)+k;
    if(e>0 && e<=2*RDX_BIAS)return rdx_value(bits+((word_t)k<<RDX_F));
    // The rounded significand can be exactly halfway between adjacent
    // subnormals. The residual determines which side to retain.
    if(e<=0 && e>=-RDX_F){
        word_t mid=(word_t)1<<(-e);
        real tail=p.y-(h-p.x);
        if(tail!=0 && (((mag|RDX_ONE)&(mid+mid-1))==mid))
            h=rdx_value((rdx_bits(tail)^bits)&RDX_SIGN?bits-1:bits+1);
    }
    return rdx_scale(h,k);
}
)";
    const auto series = wide ? exp2_series<double> : exp2_series<float>;
    series(out, "exp2_mantissa", 0, 1);
    series(out, "exp2_cos", 0, 2);
    series(out, "exp2_sinc", 1, 2);
    out << (wide ? "#define RDX_HALF_PI_LO 6.123233995736766e-17\n"
                 : "#define RDX_HALF_PI_LO (-4.371138828673793e-8f)\n");
}

// Emit only for programs containing complex exp2. Binary32 never
// reaches the lower 30 words of the binary64 reduction table.
inline void emit_complex_exp2(Kernel& out, bool wide) {
    emit_exp2_series(out, wide);
    out << "FN unsigned ln2_word(int i){switch(i){\n";
    for (std::size_t i = wide ? 3 : 30; i < numeric::ln2_quadrants.size(); ++i)
        out << "case " << i << ": return " << numeric::ln2_quadrants[i] << "u;\n";
    out << "default: return 0u;}}\n";
    out << R"(
typedef struct {pair_t r; int q;} exp2_phase_t;
FN exp2_phase_t exp2_rotation(real y){
    word_t bits=rdx_bits(fabs(y));
    idx_t m=(bits&(RDX_ONE-1))|RDX_ONE;
    int point=1280+RDX_F+RDX_BIAS-(int)(bits>>RDX_F);
    int first=(point-192)/32, shift=point-first*32-192;
    // Window of the product with 2*ln(2)/pi. Omitted low words
    // contribute less than 2^-139. Split the carry before adding.
    idx_t a=(unsigned)m, b=m>>32, prev=0, carry=0;
    unsigned p[8];
    for(int j=0;j<8;++j){
        idx_t t=ln2_word(first+j), u=t*a, v=prev*b;
        idx_t sum=(idx_t)(unsigned)u+(unsigned)v+carry;
        p[j]=(unsigned)sum;
        carry=(u>>32)+(v>>32)+(sum>>32);
        prev=t;
    }
    for(int j=2;j<=6;++j)
        p[j]=(unsigned)(((idx_t)p[j]|((idx_t)p[j+1]<<32))>>shift);
    unsigned up=p[5]>>31, q=(p[6]+up)&3u, flip=0u-up;
    // Complement before conversion to retain small remainders near pi/2.
    // Read the high and low pieces separately. Converting a full 64-bit
    // word to real first would discard the bits needed at a midpoint.
    unsigned h=p[5]^flip, l=p[4]^flip, u=p[3]^flip, v=p[2]^flip;
#if RDX_F == 52
    real unit=(real)0x1p-32f;
    pair_t a0=exp2_sum((real)h,(real)l*unit);
    pair_t b0=exp2_sum((real)u,(real)v*unit);
#else
    real unit=(real)0x1p-16f;
    pair_t a0=exp2_sum((real)(h>>16),(real)(h&65535u)*unit);
    pair_t b0=exp2_sum((real)(l>>16),(real)(l&65535u)*unit);
#endif
    pair_t t=exp2_sum(a0.x,b0.x*(unit*unit));
    real tail=t.y+(a0.y+b0.y*(unit*unit));
    real scale=up?-unit:unit;
    pair_t f=exp2_sum(t.x*scale,tail*scale);
    pair_t r=exp2_mul(f,pair_make(RDX_PI*(real)0.5f,RDX_HALF_PI_LO));
    exp2_phase_t z={exp2_sum(r.x,r.y),(int)q};
    return z;
}
FN exp2_phase_t exp2_reduce(real y){
    if(y>=(real)(RDX_F==23?64:1048576))return exp2_rotation(y);
    pair_t t=exp2_ln2(y);
    real pi2=RDX_PI*(real)0.5f;
    int n=(int)(t.x*((real)1/pi2)+(real)0.5f);
    real q=(real)n, v=q*pi2;
    real low=t.y-(fma(q,pi2,-v)+q*RDX_HALF_PI_LO);
    pair_t r=exp2_sum(t.x-v,low);
    if(fabs(r.x)<y*(RDX_F==23?(real)0x1p-8f:(real)0x1p-26f))return exp2_rotation(y);
    exp2_phase_t z={r,n&3};
    return z;
}

FN pair_t cx_exp2(pair_t z){
    real x=z.x, y=z.y;
    if(!isfinite(y)||isnan(x))return cx_exp(cx_scale(z,RDX_LN2));
    int k=x>2200?2200:(x< -2200?-2200:(int)x);
    real r=fabs(x)<2200?x-(real)k:(real)0;
    if(fabs(r)>(real)0.5f){
        int shift=r<0?-1:1;
        r-=(real)shift;
        k+=shift;
    }
    pair_t m=exp2_mantissa(exp2_ln2(r));
    word_t mag=rdx_bits(y)&(RDX_SIGN-1);
    pair_t one=pair_make(1,0);
    if(!mag)return pair_make(exp2_scale(m,one,k),y);
    if(mag<((word_t)64<<RDX_F)){
        int boost=RDX_BIAS/2;
        pair_t s=exp2_ln2(rdx_scale(y,boost));
        return pair_make(exp2_scale(m,one,k),exp2_scale(m,s,k-boost));
    }
    exp2_phase_t phase=exp2_reduce(fabs(y));
    pair_t a=phase.r, square=exp2_mul(a,a);
    pair_t c=exp2_cos(square), s=exp2_mul(a,exp2_sinc(square));
    if(phase.q&1){pair_t tmp=c;c=exp2_neg(s);s=tmp;}
    if(phase.q&2){c=exp2_neg(c);s=exp2_neg(s);}
    if(y<0)s=exp2_neg(s);
    return pair_make(exp2_scale(m,c,k),exp2_scale(m,s,k));
}
)";
}
} // namespace radix::gpu::source
