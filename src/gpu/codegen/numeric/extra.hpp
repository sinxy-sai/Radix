#pragma once

namespace radix::gpu::source {

// A third nonoverlapping word keeps cancellation and the last
// rounding decision separate from the ordinary two-word path.
inline constexpr auto extra_precision = R"(
typedef struct {real h,m,l;} td_t;
FN td_t td_make(real h,real m,real l){
    td_t p={h,m,l};
    return p;
}
FN td_t td_real(real a){return td_make(a,0,0);}
FN td_t td_normalize(real a,real b,real c){
    pair_t t=dd_sum(b,c),u=dd_sum(a,t.x),v=dd_sum(u.y,t.y);
    return td_make(u.x,v.x,v.y);
}
FN td_t td_add(td_t a,td_t b){
    pair_t p=dd_sum(a.h,b.h),q=dd_sum(a.m,b.m);
    pair_t v=dd_sum(p.y,q.x);
    return td_normalize(p.x,v.x,(q.y+v.y)+(a.l+b.l));
}
FN td_t td_times(td_t a,real b){
    pair_t p=dd_prod(a.h,b),q=dd_prod(a.m,b);
    pair_t v=dd_sum(p.y,q.x);
    return td_normalize(p.x,v.x,v.y+fma(a.l,b,q.y));
}
FN td_t td_multiply(td_t a,td_t b){
    td_t p=td_times(a,b.h);
    pair_t u=dd_prod(a.h,b.m),v=dd_sum(p.m,u.x);
    real t=fma(a.m,b.m,fma(a.h,b.l,u.y));
    return td_normalize(p.h,v.x,(v.y+p.l)+t);
}
FN td_t td_divide(td_t a,real b){
    real x=a.h/b;
    pair_t r=dd_sum(fma(-x,b,a.h),a.m);
    pair_t t=dd_sum(r.x,r.y+a.l);
    real y=t.x/b;
    real z=(fma(-y,b,t.x)+t.y)/b;
    return td_normalize(x,y,z);
}
FN real td_round(td_t a){return dd_scale_odd(a.h,pair_make(a.m,a.l),0,0);}
)";

} // namespace radix::gpu::source
