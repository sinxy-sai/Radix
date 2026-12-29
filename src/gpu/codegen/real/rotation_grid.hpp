#pragma once

#include "../numeric/grid.hpp"
#include "core/backend/tables/circular_table.hpp"

namespace radix::gpu::source {

inline void emit_rotation_grid(Kernel& out) {
    emit_grid(out, "rdx_circle_cells", 2 * 129, [](int j) {
        const auto& pair = backend::tables::rotations[j / 2];
        auto cell = j & 1 ? pair.cosine : pair.sine;
        return std::pair{cell.hi, cell.lo};
    });
    out << R"(
// A residual no larger than pi/1024. The complementary sine
// and cosine share the index, square and polynomial tails.
typedef struct {int j,neg; pair_t r; real s,c,t;} rdx_octant_t;
FN rdx_octant_t rdx_octant(pair_t r){
    int neg=r.x<0;
    if(neg)r=dd_neg(r);
    int j=(int)fma(r.x,0x1.45f306dc9c883p7,0.5);
    real n=(real)j;
    pair_t d=dd_fast(fma(-n,0x1.921fb544p-8,r.x),fma(-n,0x1.0b4611a626331p-42,r.y));
    real s=d.x*d.x;
    real c=fma(s*s,fma(s,-1./720,1./24),-0.5*fma(d.x,d.x,-s));
    real t=s*d.x*fma(s,fma(s,-1./5040,1./120),-1./6);
    rdx_octant_t z={j*2,neg,d,s,c,t};return z;
}
FN pair_t rdx_grid_rotation(rdx_octant_t v,int cosine){
    int j=v.j+cosine;
    real a=rdx_value(rdx_circle_cells[j][0]),b=rdx_value(rdx_circle_cells[j^1][0]);
    real al=rdx_value(rdx_circle_cells[j][1]),bl=rdx_value(rdx_circle_cells[j^1][1]);
    if(cosine){b=-b;bl=-bl;}
    real x=v.r.x;
    // For j/2 >= 1 the leading term is at least twice the
    // first correction. For sin in the central cell, a=0,b=1.
    real h=fma(x,b,a),l=fma(x,b,a-h);
    real u=fma(-0.5*v.s,a,h);
    l+=fma(-0.5*v.s,a,h-u);
    real tail=fma(a,v.c,fma(b,v.t,fma(v.r.y,fma(-x,a,b),l)));
    pair_t r=dd_fast(u,fma(fma(x,bl,al),1-0.5*v.s,tail));
    return (!cosine&&v.neg)?dd_neg(r):r;
}
FN real rdx_circle_guard(pair_t y){
    return fabs(y.x)<0.0625 ? 0x1p38 : 0x1p35;
}
)";
}
} // namespace radix::gpu::source
