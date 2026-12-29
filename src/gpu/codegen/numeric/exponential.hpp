#pragma once

namespace radix::gpu::source {

inline constexpr auto scaled_exponential = R"(
typedef struct {pair_t m; int k;} cx_exponential_t;

// The reduced argument is within ln(2)/2 of zero. Keep the binary
// exponent separate until after multiplying by the direction.
FN cx_exponential_t cx_exponential(pair_t x,int binary){
    int k;
    pair_t r;
    if(fabs(x.x)>2200){
        k=x.x<0?-4096:4096;
        r=dd_real(0);
    }else{
        real q=binary?x.x:x.x/RDX_LN2;
        // Keep the predecessor of a half-integer on the lower side.
        // q+0.5 could round to one even when q is smaller than 0.5.
        k=(int)q;
        if(fabs(q-(real)k)>=(real)0.5f)k+=q<0?-1:1;
        if(binary)r=dd_add(dd_ln2(x.x-(real)k),dd_ln2(x.y));
        else r=dd_sub(x,dd_ln2((real)k));
    }
    cx_exponential_t m={dd_exp(r),k};
    if(!binary&&fabs(r.x)<(RDX_F==23?(real)0x1p-21f:(real)0x1p-50f)){
        real q=fma(r.x*(real)0.5f,r.x,r.y);
        pair_t t=dd_sum(r.x,q);
        word_t bits=rdx_bits(t.x);
        if(t.y!=0&&!(bits&1))t.x=rdx_value((rdx_bits(t.y)^bits)&RDX_SIGN?bits-1:bits+1);
        m.m=pair_make(1,t.x);
    }
    return m;
}

)";

} // namespace radix::gpu::source
