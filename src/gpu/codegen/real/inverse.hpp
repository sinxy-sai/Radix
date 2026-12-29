#pragma once

namespace radix::gpu::source {
inline constexpr auto real_inverse = R"(
FN real rdx_asin_acos(real x,int cosine){
    real a=fabs(x);
    if(!(a<=1))return cx_nan();
    if(a==1)return cosine?(x<0?RDX_PI:(real)0):copysign(RDX_PI*(real)0.5f,x);
    if(a<rdx_scale(1,-RDX_F-4))return cosine?RDX_PI*(real)0.5f:x;
    // Form 1-a^2 with its exact residual before taking the root.
    pair_t q=dd_prod(a,a),s=dd_fast(1,-q.x);
    pair_t z=dd_root(dd_fast(s.x,s.y-q.y));
#if RDX_F == 52
    pair_t p=cosine?rdx_grid_angle(z,dd_real(a),x<0):rdx_grid_angle(dd_real(a),z,0);
#else
    pair_t p=cosine?dd_angle(z,dd_real(a),x<0,0):dd_angle(dd_real(a),z,0,0);
#endif
    if(rdx_close(p,0,96))return rdx_inverse_retry(x,cosine);
    return cosine?dd_round(p):copysign(dd_round(p),x);
}
FN real rdx_asin(real x){return rdx_asin_acos(x,0);}
FN real rdx_acos(real x){return rdx_asin_acos(x,1);}
FN real rdx_atan(real x){
    real a=fabs(x);
    if(isnan(x)||a<rdx_scale(1,-RDX_F-3))return x;
    if(a>rdx_scale(1,RDX_F+4))return copysign(RDX_PI*(real)0.5f,x);
#if RDX_F == 52
    pair_t p=rdx_grid_angle(dd_real(a),dd_real(1),0);
#else
    pair_t p=dd_angle(dd_real(a),dd_real(1),0,0);
#endif
    if(rdx_close(p,0,96))return rdx_inverse_retry(x,2);
    return copysign(dd_round(p),x);
}
)";
inline constexpr auto real_inverse_hyperbolic = R"(
#if RDX_F == 23
#define rdx_log_increment cx_log_increment
#define rdx_log_grid dd_log_positive
#endif
FN real rdx_inverse_hyper_result(real x,pair_t p,int op){
    if(rdx_close(p,0,RDX_F==23?96:(real)0x1p36f))return rdx_inverse_hyper_retry(x,op);
    return copysign(dd_round(p),x);
}
FN real rdx_asinh(real x){
    real a=fabs(x);
    if(!isfinite(x)||a<rdx_scale(1,-(RDX_F+4)/2))return x;
    if(a>rdx_scale(1,RDX_F+2))
        return rdx_inverse_hyper_result(x,rdx_log_grid(dd_real(a),1),0);
    // Avoid rounding sqrt(1+x^2)-1 before adding |x|.
    pair_t v=dd_prod(a,a), one=dd_real(1);
    pair_t t=dd_div(v,dd_add(one,dd_root(dd_add(one,v))));
    return rdx_inverse_hyper_result(x,rdx_log_increment(dd_add(dd_real(a),t)),0);
}
FN real rdx_acosh(real x){
    if(!(x>=1))return cx_nan();
    if(x==1)return 0;
    if(isinf(x))return x;
    if(x>rdx_scale(1,RDX_F+2))return rdx_inverse_hyper_result(x,rdx_log_grid(dd_real(x),1),1);
    pair_t a=dd_sum(x,-1);
    pair_t root=dd_root(dd_mul(a,dd_sum(x,1)));
    return rdx_inverse_hyper_result(x,rdx_log_increment(dd_add(a,root)),1);
}
FN real rdx_atanh(real x){
    real a=fabs(x);
    if(!(a<=1))return cx_nan();
    if(a==1)return copysign(rdx_value(RDX_INF),x);
    if(a<rdx_scale(1,-(RDX_F+4)/2))return x;
    pair_t t=dd_div(dd_real(2*a),dd_sum(1,-a));
    return rdx_inverse_hyper_result(x,cx_scale(rdx_log_increment(t),(real)0.5f),2);
}
#if RDX_F == 23
#undef rdx_log_increment
#undef rdx_log_grid
#endif
)";
} // namespace radix::gpu::source
