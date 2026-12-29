#pragma once

namespace radix::gpu::source {

inline constexpr auto precise_direction = R"(
// Leave tiny sin components normalized until after multiplication
// by the exponential or hyperbolic factor. The exponent of an exact
// zero is zero as well, so its sign is handled before any retry.
FN td_t cx_precise_direction(real x,int binary,int sine,int shift){
    if(shift){
        real v=rdx_scale(x,-shift);
        return binary?td_times(td_ln2(),v):td_real(v);
    }
    int q=cx_reduce(fabs(x),binary).q;
    td_t r=td_phase(fabs(x),q,binary);
    int n=q+!sine;
    td_t t=td_circle(r,n&1,0);
    return ((n&2)!=0)!=(sine&&x<0)?td_neg(t):t;
}
)";

inline constexpr auto precise_complex_exp = R"(
RDX_SLOW real cx_exp_retry(pair_t z,int k,int shift,int binary,int sine){
    td_t m=td_exp(z.x,k,binary);
    td_t a=cx_precise_direction(z.y,binary,sine,shift);
    return td_scale(td_multiply(m,a),k+shift);
}
)";

inline constexpr auto precise_complex_increment = R"(
RDX_SLOW real cx_increment_retry(pair_t z,int k){
    int n=cx_reduce(fabs(z.y),0).q;
    td_t r=td_phase(fabs(z.y),n,0);
    // x can cancel the quadratic term of cos even many revolutions
    // from the origin. Evaluate cos(r)-1 as -2 sin(r/2)^2.
    if(!n&&!k){
        td_t c=td_circle(td_times(r,(real)0.5f),0,0);
        td_t a=td_times(td_multiply(c,c),-2);
        td_t b=td_exp_reduced(td_real(z.x),1);
        return td_round(td_add(td_add(a,b),td_multiply(a,b)));
    }
    td_t c=td_circle(r,(n+1)&1,0);
    if((n+1)&2)c=td_neg(c);
    td_t p=td_multiply(c,td_exp(z.x,k,0));
    return td_scale(td_add(p,td_real(-rdx_scale(1,-k))),k);
}
)";

inline constexpr auto precise_complex_trig = R"(
FN td_t cx_precise_hyper(real x,int k,int shift,int sine){
    if(shift)return td_real(rdx_scale(x,-shift));
    real v=fabs(x);
    if(v<=(real)0.75f)return td_circle(td_real(x),!sine,1);
    td_t m=td_exp(v,k+1,0),a=td_real(0);
    if(k<=RDX_F+3)a=td_quotient(td_real(rdx_scale(1,-2*(k+1))),m);
    td_t p=td_add(m,sine?td_neg(a):a);
    return sine&&x<0?td_neg(p):p;
}
RDX_SLOW real cx_trig_retry(pair_t z,int k,int phase_shift,int hyper_shift,int sine,int hyper_sine){
    td_t a=cx_precise_direction(z.x,0,sine,phase_shift);
    td_t b=cx_precise_hyper(z.y,k,hyper_shift,hyper_sine);
    td_t p=td_multiply(a,b);
    // At a halfway product of two small arguments the sign of
    // (y^2-x^2)/6 decides the direction. Equality leaves -x^4/90.
    int side=0;
    if(sine&&hyper_sine){
        side=(fabs(z.y)>fabs(z.x))!=(p.h<0)?1:-1;
        if(!p.l&&p.m)p.l=(real)side;
    }
    return dd_scale_odd(p.h,pair_make(p.m,p.l),k+phase_shift+hyper_shift,side);
}
RDX_SLOW real cx_tangent_retry(pair_t z,int k,int ps,int hs,int imag){
    td_t c=cx_precise_direction(z.y,0,0,0);
    td_t h=cx_precise_hyper(z.x,k,hs,1);
    td_t u=td_times(td_multiply(h,h),rdx_scale(1,2*hs));
    td_t v=td_times(td_multiply(c,c),rdx_scale(1,-2*k));
    td_t n=imag?td_multiply(c,cx_precise_direction(z.y,0,1,ps)):
                td_multiply(h,cx_precise_hyper(z.x,k,0,0));
    return td_scale(td_quotient(n,td_add(u,v)),imag?ps-2*k:hs);
}
)";
} // namespace radix::gpu::source
