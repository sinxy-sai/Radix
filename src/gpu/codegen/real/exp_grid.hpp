#pragma once

#include "../numeric/grid.hpp"
#include "core/backend/tables/fused_tables.hpp"

namespace radix::gpu::source {

inline void emit_exp_grid(Kernel& out) {
    emit_grid(out, "rdx_exp_cells", 128, [](int j) {
        const double factor = j < 64 ? 1. : 0.5;
        return std::pair{backend::grid::powers[4 * j] * factor, backend::grid::errors[4 * j] * factor};
    });
    out << R"(
// n=128*k+j, -64 <= j < 64. |r| <= ln(2)/256. The high
// part of ln(2)/128 has 36 significant bits and its product
// with n is exact throughout the selected range.
FN cx_exponential_t rdx_exp_grid(real x,real correction,int binary,int increment){
    real q=x*(binary?(real)128:(real)0x1.71547652b82fep+7);
    int n=(int)(q+copysign((real)0.5f,q));
    int k=(n+64)>>7;
    int j=n&127;
    real a=(real)n;
    pair_t r=binary ? dd_ln2(x-a*0x1p-7)
                   : dd_fast(fma(-a,0x1.62e42fefa0000p-8,x),-a*0x1.cf79abc9e3b3ap-47);
    if(correction!=0)r=dd_fast(r.x,r.y+correction);
    real h=rdx_value(rdx_exp_cells[j][0]),l=rdx_value(rdx_exp_cells[j][1]);
    // Start from zero in the central expm1 cell. Forming 1+x
    // and subtracting 1 could throw away the whole correction.
    real base=increment&&!n?0:h;
    real u=fma(h,r.x,base),v=fma(h,r.x,base-u);
    real s=r.x*r.x;
    real w=fma(h,s*0.5,u);
    v+=fma(h,s*0.5,u-w);
    real p=fma(r.x,1./5040,1./720);
    p=fma(p,r.x,1./120);
    p=fma(p,r.x,1./24);
    p=fma(p,r.x,1./6);
    real tail=fma(r.x*s,p,0.5*fma(r.x,r.x,-s));
    real low=fma(fma(h,r.y,l),1+(r.x+0.5*s),v);
    pair_t m=dd_fast(w,fma(h,tail,low));
    if(increment&&n)m=dd_add(m,dd_real(-rdx_scale(1,-k)));
    cx_exponential_t z={m,k};return z;
}
)";
}

} // namespace radix::gpu::source
