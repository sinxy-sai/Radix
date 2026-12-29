#pragma once

namespace radix::gpu::source {

inline constexpr auto precise_complex_inverse = R"(
// The two inverse families use the same signed distance to the
// unit circle. Form the product before adding y^2 near x=1.
FN td_t cx_precise_delta(real x,real y){
    td_t t=td_multiply(td_pair(dd_sum(x,-1)),td_pair(dd_sum(x,1)));
    return td_add(t,td_pair(dd_prod(y,y)));
}
RDX_SLOW real cx_atanh_retry(real x,real y,int angle){
    if(angle){
        td_t d=cx_precise_delta(x,y);
        int neg=d.h>0;
        return td_round(td_angle(td_real(2*y),neg?d:td_neg(d),neg))*(real)0.5f;
    }
    td_t u=td_pair(dd_sum(x,-1));
    td_t d=td_add(td_multiply(u,u),td_pair(dd_prod(y,y)));
    td_t t=td_quotient(td_real(4*x),d);
    return td_round(td_log_increment(t))*(real)0.25f;
}
RDX_SLOW real cx_asin_retry(real x,real y,int cosine,int neg,int radius){
    td_t t=cx_precise_delta(x,y);
    int inside=t.h<0;
    td_t d=td_root(td_add(td_multiply(t,t),td_pair(dd_prod(2*y,2*y))));
    td_t p=td_root(td_times(td_add(inside?td_neg(t):t,d),(real)0.5f));
    td_t q=td_quotient(td_real(y),p);
    td_t h=inside?q:p,c=inside?p:q;
    td_t square=td_multiply(h,h);
    td_t a=td_root(td_add(td_real(1),square));
    if(radius){
        td_t inc=td_add(h,td_quotient(square,td_add(td_real(1),a)));
        return td_round(td_log_increment(inc));
    }
    td_t b=td_multiply(a,c);
    return td_round(cosine?td_angle(b,td_real(x),neg):td_angle(td_real(x),b,0));
}
)";
} // namespace radix::gpu::source
