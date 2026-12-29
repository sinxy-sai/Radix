#pragma once

#include "../numeric/grid.hpp"
#include "../numeric/compensated.hpp"
#include "core/backend/tables/atan_grid.hpp"

namespace radix::gpu::source {

inline void emit_inverse_grid(Kernel& out) {
    emit_grid(out, "rdx_atan_cells", 129, [](int j) {
        return std::pair{backend::tables::atan_grid[2 * j], backend::tables::atan_grid[2 * j + 1]};
    });
    reciprocal_series<double>(out, "rdx_atan_ratio", 0, 1, 2, 4, [](int n) { return double(2 * n + 1); });
    out << R"(
// The coarse quotient is only used to pick c=j/128. Retain its
// residual through the rotation so that even t==c is unambiguous.
// |(n/d-c)/(1+c*n/d)| <= 1/256 plus quotient rounding error.
FN pair_t rdx_grid_angle(pair_t y,pair_t x,int negative){
    int swap=y.x>x.x;
    pair_t n=swap?x:y,d=swap?y:x;
    real inv=1/d.x,t=n.x*inv;
    real tail=inv*(fma(-t,d.x,n.x)+fma(-t,d.y,n.y));
    int j=(int)fma(t,128.,0.5);
    real c=j*0x1p-7;
    real v=fma(c,t,1.);
    real vl=fma(c,t,1-v)+c*tail;
    // The predecessor of 1/256 can still select j=1 when the
    // biased index rounds to one. Then t-c is not exact.
    pair_t u=dd_sum(t,-c);
    u.y+=tail;
    pair_t r=dd_div(u,pair_make(v,vl));
    pair_t a=dd_mul(r,rdx_atan_ratio(dd_neg(dd_mul(r,r))));
    pair_t b=pair_make(rdx_value(rdx_atan_cells[j][0]),rdx_value(rdx_atan_cells[j][1]));
    pair_t s=dd_fast(b.x,a.x);
    pair_t z=dd_fast(s.x,s.y+(a.y+b.y));
    if(swap!=negative)z=dd_neg(z);
    if(negative||swap)z=dd_add(swap?dd_pi_2():cx_scale(dd_pi_2(),2),z);
    return z;
}
)";
}

} // namespace radix::gpu::source
