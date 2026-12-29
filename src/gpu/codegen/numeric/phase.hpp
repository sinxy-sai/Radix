#pragma once

#include "series.hpp"
#include "core/numeric/quadrants.hpp"

namespace radix::gpu::source {

// Read only the table used by the graph. Even the largest binary32
// argument cannot reach the low 30 words of the binary64 tables.
inline void emit_phase(Kernel& out, bool wide, bool natural, bool binary) {
    const auto words = [&](const char* name, const auto& table) {
        out << "FN unsigned " << name << "(int i){switch(i){\n";
        for (std::size_t i = wide ? 3 : 30; i < table.size(); ++i)
            out << "case " << i << ": return " << table[i] << "u;\n";
        out << "default: return 0u;}}\n";
    };
    if (natural) words("cx_pi_word", numeric::two_over_pi);
    if (binary) words("cx_ln2_word", numeric::ln2_quadrants);
    if (natural && binary)
        out << "#define CX_WORD(i,b) ((b)?cx_ln2_word(i):cx_pi_word(i))\n";
    else
        out << "#define CX_WORD(i,b) " << (binary ? "cx_ln2_word" : "cx_pi_word") << "(i)\n";
    out << R"(
typedef struct {pair_t r; int q;} cx_phase_t;
typedef struct{unsigned h,l,u,v,up,q;} cx_window_t;
FN cx_window_t cx_window(real y,int binary){
    word_t bits=rdx_bits(fabs(y));
    idx_t m=(bits&(RDX_ONE-1))|RDX_ONE;
    int point=1280+RDX_F+RDX_BIAS-(int)(bits>>RDX_F);
    int first=(point-192)/32, shift=point-first*32-192;
    // Window of the product with 2/pi or 2*ln(2)/pi. Omitted low words
    // contribute less than 2^-139. Split the carry before adding.
    idx_t a=(unsigned)m, b=m>>32, prev=0, carry=0;
    unsigned p[8];
    for(int j=0;j<8;++j){
        idx_t t=CX_WORD(first+j,binary), u=t*a, v=prev*b;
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
    cx_window_t w={p[5]^flip,p[4]^flip,p[3]^flip,p[2]^flip,up,q};
    return w;
}
FN cx_phase_t cx_full_phase(real y,int binary){
    cx_window_t w=cx_window(y,binary);
    unsigned h=w.h,l=w.l,u=w.u,v=w.v,up=w.up,q=w.q;
#if RDX_F == 52
    real unit=(real)0x1p-32f;
    pair_t a0=dd_fast((real)h,(real)l*unit);
    pair_t b0=dd_fast((real)u,(real)v*unit);
#else
    real unit=(real)0x1p-16f;
    pair_t a0=dd_fast((real)(h>>16),(real)(h&65535u)*unit);
    pair_t b0=dd_fast((real)(l>>16),(real)(l&65535u)*unit);
#endif
    pair_t t=dd_fast(a0.x,b0.x*(unit*unit));
    real tail=t.y+(a0.y+b0.y*(unit*unit));
    real scale=up?-unit:unit;
    pair_t f=dd_fast(t.x*scale,tail*scale);
    pair_t r=dd_mul(f,pair_make(RDX_PI*(real)0.5f,RDX_HALF_PI_LO));
    cx_phase_t z={dd_fast(r.x,r.y),(int)q};
    return z;
}
FN cx_phase_t cx_reduce(real y,int binary){
    if(y>=(real)(RDX_F==23?64:1048576))return cx_full_phase(y,binary);
    pair_t t=binary?dd_ln2(y):dd_real(y);
    real pi2=RDX_PI*(real)0.5f;
    int n=(int)(t.x*((real)1/pi2)+(real)0.5f);
    real q=(real)n, v=q*pi2;
    real low=t.y-(fma(q,pi2,-v)+q*RDX_HALF_PI_LO);
    pair_t r=dd_fast(t.x-v,low);
    if(fabs(r.x)<y*(RDX_F==23?(real)0x1p-8f:(real)0x1p-26f))return cx_full_phase(y,binary);
    cx_phase_t z={r,n&3};
    return z;
}

)";
}

} // namespace radix::gpu::source
