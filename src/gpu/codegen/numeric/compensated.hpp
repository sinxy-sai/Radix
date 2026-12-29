#pragma once

#include "../kernel.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::gpu::source {

// Evaluate the low-order coefficients in two words. The remaining
// terms are small enough for ordinary Horner evaluation with FMA.
// Emit the two words of each reciprocal on the host, including for
// devices that cannot represent any double precision literals.
template <class T, class D>
inline void reciprocal_series(Kernel& out, const char* name, int start, int step, int split, int end,
                              D denominator) {
    const auto literal = [&](T x) {
        if constexpr (sizeof(T) == 8)
            out << "rdx_value(" << std::bit_cast<std::uint64_t>(x) << "ULL)";
        else
            out << "rdx_value(" << std::bit_cast<std::uint32_t>(x) << "u)";
    };
    const auto coefficient = [&](int n, bool pair) {
        const double d = denominator(n);
        const auto hi = static_cast<T>(1. / d);
        if (pair) out << "pair_make(";
        literal(hi);
        if (pair) {
            out << ',';
            literal(static_cast<T>(std::fma(-double(hi), d, 1.) / d));
            out << ')';
        }
    };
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
        out << "p=dd_step(r,p,";
        coefficient(n, true);
        out << ");\n";
    }
    out << "return p;}\n";
}

inline void emit_compensated(Kernel& out, bool wide) {
    out << (wide ? "#define RDX_HALF_PI_LO 6.123233995736766e-17\n"
                 : "#define RDX_HALF_PI_LO (-4.371138828673793e-8f)\n");
    out << R"(
FN pair_t dd_fast(real a,real b){
    real s=a+b;return pair_make(s,b-(s-a));
}
FN pair_t dd_mul(pair_t a,pair_t b){
    real h=a.x*b.x;
    return pair_make(h,fma(a.x,b.x,-h)+fma(a.x,b.y,a.y*b.x));
}
// |r*p| < |c|/2, so c.x-h recovers the full product correction.
FN pair_t dd_step(pair_t r,pair_t p,pair_t c){
    real h=fma(r.x,p.x,c.x), e=fma(r.x,p.x,c.x-h);
    return pair_make(h,fma(r.x,p.y,fma(r.y,p.x,c.y+e)));
}
FN pair_t dd_ln2(real x){
    real h=x*RDX_LN2;
    return pair_make(h,fma(x,RDX_LN2,-h)+x*RDX_LN2_LO);
}
FN pair_t dd_neg(pair_t x){return pair_make(-x.x,-x.y);}
FN real dd_scale_tail(pair_t p,int k,int side){
    real h=p.x+p.y;
    word_t bits=rdx_bits(h), mag=bits&(RDX_SIGN-1);
    int e=(int)(mag>>RDX_F)+k;
    if(!mag||mag>=RDX_INF||!k)return h;
    if(e>0 && e<=2*RDX_BIAS)return rdx_value(bits+((word_t)k<<RDX_F));
    // The rounded significand can be exactly halfway between adjacent
    // subnormals. The residual determines which side to retain.
    if(e<=0 && e>=-RDX_F){
        word_t mid=(word_t)1<<(-e);
        real tail=p.y-(h-p.x);
        if(!tail)tail=(real)side;
        if(tail!=0 && (((mag|RDX_ONE)&(mid+mid-1))==mid))
            h=rdx_value((rdx_bits(tail)^bits)&RDX_SIGN?bits-1:bits+1);
    }
    return rdx_scale(h,k);
}
// If l also needs rounding before addition to h, preserve the side
// of the final rounding midpoint with an odd low word.
FN real dd_scale_odd(real h,pair_t l,int k,int side){
    word_t bits=rdx_bits(l.x);
    if(!(bits&1)&&l.y!=0){
        if(!(bits&(RDX_SIGN-1)))l.x=l.y;
        else l.x=rdx_value((bits^rdx_bits(l.y))&RDX_SIGN?bits-1:bits+1);
    }
    return dd_scale_tail(pair_make(h,l.x),k,side);
}
FN real dd_scale(pair_t p,int k){return dd_scale_tail(p,k,0);}
FN real dd_scaled_product(pair_t a,pair_t b,int k){return dd_scale(dd_mul(a,b),k);}
FN pair_t dd_real(real x){return pair_make(x,0);}
FN pair_t dd_sum(real a,real b){
    real s=a+b,t=s-a;
    return pair_make(s,(a-(s-t))+(b-t));
}
FN pair_t dd_add(pair_t a,pair_t b){
    pair_t c=dd_sum(a.x,b.x);
    return dd_fast(c.x,c.y+(a.y+b.y));
}
FN pair_t dd_sub(pair_t a,pair_t b){return dd_add(a,dd_neg(b));}
FN pair_t dd_prod(real a,real b){
    real h=a*b;
    return pair_make(h,fma(a,b,-h));
}
FN pair_t dd_times(pair_t a,real b){
    real h=a.x*b;
    return pair_make(h,fma(a.x,b,-h)+a.y*b);
}
FN pair_t dd_div(pair_t a,pair_t b){
    real inv=(real)1/b.x;
    real q=a.x*inv;
    return dd_fast(q,inv*(fma(-q,b.x,a.x)+fma(-q,b.y,a.y)));
}
FN pair_t dd_root(pair_t a){
    real r=sqrt(a.x);
    return dd_fast(r,(fma(-r,r,a.x)+a.y)*((real)0.5f/r));
}
FN real dd_round(pair_t a){return a.x+a.y;}
// Preserve any residual below a half step in the low word, even
// when cancellation causes the high words to disappear entirely.
FN real dd_finish_sum(pair_t a,pair_t b,int k,int side){
    pair_t s=dd_sum(a.x,b.x),t=dd_sum(a.y,b.y);
    pair_t r=dd_sum(s.y,t.x),h=dd_sum(s.x,r.x);
    pair_t l=dd_add(dd_real(h.y),dd_sum(r.y,t.y));
    return dd_scale_odd(h.x,l,k,side);
}
FN pair_t dd_pi_2(){return pair_make(RDX_PI*(real)0.5f,RDX_HALF_PI_LO);}
)";
}

} // namespace radix::gpu::source
