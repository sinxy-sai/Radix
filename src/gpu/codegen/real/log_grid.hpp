#pragma once

#include "../numeric/grid.hpp"
#include "../numeric/compensated.hpp"
#include "core/backend/tables/log_tables.hpp"

namespace radix::gpu::source {

inline void emit_log_grid(Kernel& out) {
    emit_grid(out, "rdx_log_cells", 256,
              [](int j) { return std::pair{backend::tables::log_packed[j], backend::tables::log_lo[j]}; });
    reciprocal_series<double>(out, "rdx_log_ratio", 1, 1, 4, 11,
                              [](int n) { return double(n & 1 ? n : -n); });
    out << R"(
// log(1+z+tail), |z| <= 1/128, |tail| <= 2^-52.
// Four terms of 1/(1+z) retain the first-order correction.
FN pair_t rdx_near_log(real z,real tail){
    pair_t v=dd_times(rdx_log_ratio(dd_real(z)),z);
    real q=fma(z,fma(z,1-z,-1),1);
    return pair_make(v.x,fma(tail,q,v.y));
}
FN pair_t rdx_log_grid(pair_t x,int extra){
    word_t b=rdx_bits(x.x);
    int adjust=0;
    if(b<RDX_ONE){
        x.x*=0x1p54;
        x.y*=0x1p54;
        b=rdx_bits(x.x);
        adjust=-54;
    }
    int e=(int)(b>>52)-1023;
    int j=(int)(b>>44)&255;
    real packed=rdx_value(rdx_log_cells[j][0]);
    real tail=rdx_value(rdx_log_cells[j][1]);
    real index=trunc(packed);
    real base=packed-index;
    real k=(real)(e+adjust+extra);
    // The two heads lie on a common grid with spacing 2^-36.
    real h=fma(k,0x1.62e42fefa0000p-1,base);
    real l=fma(k,0x1.cf79abc9e3b3ap-40,tail);
    // The reciprocal fits in 9 bits. The reduced argument is
    // an exact multiple of 2^-60 of magnitude less than 0.006.
    real m=rdx_value((b&(RDX_ONE-1))|rdx_bits((real)1));
    real scale=index*(real)0x1p-8f;
    real z=fma(m,scale,-1);
    pair_t r=rdx_near_log(z,rdx_scale(x.y,-e)*scale);
    // Except for a zero cell, the head dominates the remainder.
    pair_t s=dd_fast(h,r.x);
    return dd_fast(s.x,s.y+(l+r.y));
}
FN pair_t rdx_log_increment(pair_t t){
    if(fabs(t.x)<=0x1p-7)return rdx_near_log(t.x,t.y);
    return rdx_log_grid(dd_add(dd_real(1),t),0);
}
)";
}
} // namespace radix::gpu::source
