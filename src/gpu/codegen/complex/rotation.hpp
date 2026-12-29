#pragma once

namespace radix::gpu::source {

inline constexpr auto complex_circle = R"(
// A scaled sine keeps tiny angles available when a large exponential
// or hyperbolic factor is applied later.
typedef struct {pair_t c,s; int shift;} cx_circle_t;
FN cx_circle_t cx_rotate(cx_phase_t phase,int negative){
    pair_t a=phase.r,square=dd_mul(a,a);
    pair_t c=dd_cos(square),s=dd_mul(a,dd_sinc(square));
    if(phase.q&1){pair_t tmp=c;c=dd_neg(s);s=tmp;}
    if(phase.q&2){c=dd_neg(c);s=dd_neg(s);}
    if(negative)s=dd_neg(s);
    cx_circle_t z={c,s,0};
    return z;
}
FN cx_circle_t cx_circle(real y,int binary){
    word_t mag=rdx_bits(y)&(RDX_SIGN-1);
    if(mag<((word_t)(RDX_BIAS-(RDX_F==23?55:128))<<RDX_F)){
        int k=rdx_exponent(y);
        real v=rdx_scale(y,-k);
        cx_circle_t z={dd_real(1),binary?dd_ln2(v):dd_real(v),k};
        return z;
    }
    return cx_rotate(cx_reduce(fabs(y),binary),y<0);
}
)";

inline constexpr auto complex_exponential = R"(
FN real cx_product_scale(pair_t a,pair_t b,int shift){
    if(!a.x||!b.x)return copysign((real)0,a.x*b.x);
    return dd_scaled_product(a,b,shift);
}
FN real cx_exp_component(pair_t z,cx_exponential_t m,pair_t a,int shift,int binary,int sine){
    if(!a.x)return a.x;
    pair_t p=dd_mul(m.m,a);
    real guard=binary?512:512+8*fabs(z.x);
    if(rdx_close(p,m.k+shift,guard))return cx_exp_retry(z,m.k,shift,binary,sine);
    return dd_scale(p,m.k+shift);
}
FN pair_t cx_exp_components(pair_t z,cx_exponential_t m,cx_circle_t a,int binary){
    return pair_make(cx_exp_component(z,m,a.c,0,binary,0),
                     cx_exp_component(z,m,a.s,a.shift,binary,1));
}
FN pair_t cx_exponential_product(cx_exponential_t m,cx_circle_t d){
    return pair_make(cx_product_scale(m.m,d.c,m.k),
                     cx_product_scale(m.m,d.s,m.k+d.shift));
}
// exp(x) can start at an exact half step above or below one.
// Add the factor's low word to the quadratic term before the linear
// term. The cubic decides the sign when the two second-order terms cancel.
FN real cx_near_unity(real x,pair_t a,int k){
    if(!a.x)return a.x;
    pair_t t=dd_prod(a.x,x);
    pair_t q=dd_prod(t.x*(real)0.5f,x);
    pair_t r=dd_add(dd_real(a.y),q);
    real cubic=x*(q.x/(real)3+(t.y*(real)0.5f+a.y));
    pair_t l=dd_add(t,dd_add(r,dd_real(cubic)));
    return dd_scale_odd(a.x,l,k,0);
}
FN pair_t cx_exp_limit(pair_t z){
    if(isinf(z.x)){
        if(z.x>0)return pair_make(z.x,cx_nan());
        return pair_make(0,copysign((real)0,z.y));
    }
    return pair_make(cx_nan(),z.y==0?z.y:cx_nan());
}
FN pair_t cx_exp(pair_t z){
    if(!isfinite(z.y)||isnan(z.x))return cx_exp_limit(z);
    cx_circle_t a=cx_circle(z.y,0);
    // Below a two-word ulp the circular series decides the last bit.
    if(fabs(z.x)>=(RDX_F==23?(real)0x1p-48f:(real)0x1p-106f)&&
       fabs(z.x)<=(RDX_F==23?(real)0x1p-22f:(real)0x1p-51f))
        return pair_make(cx_near_unity(z.x,a.c,0),cx_near_unity(z.x,a.s,a.shift));
    return cx_exp_components(z,cx_exponential(dd_real(z.x),0),a,0);
}
FN pair_t cx_exp2(pair_t z){
    if(!isfinite(z.y)||isnan(z.x))return cx_exp_limit(z);
    return cx_exp_components(z,cx_exponential(dd_real(z.x),1),cx_circle(z.y,1),1);
}
)";

inline constexpr auto complex_increment = R"(
// In the expression exp(x)*cos(y)-1 the dominant terms can cancel.
// Keep x-y^2/2 separate, then add the tails of exp and cos and their
// cross term. Near the origin scale both leading terms together.
FN real cx_tiny_increment(real x,real y){
    int k=RDX_F==23?96:832;
    real b=rdx_scale(y,k/2);
    pair_t t=dd_add(dd_real(rdx_scale(x,k)),cx_scale(dd_prod(b,b),(real)-0.5f));
    // With T=x-y^2/2 the next term is T^2/2-y^4/12.
    pair_t s=cx_scale(t,rdx_scale(1,-k/2));
    real u=rdx_scale(y,k/4);
    pair_t v=dd_prod(u,u);
    pair_t correction=dd_sub(cx_scale(dd_mul(s,s),(real)0.5f),dd_div(dd_mul(v,v),dd_real(12)));
    if(!t.x&&!correction.x&&rdx_bits(fabs(y)))return rdx_value(RDX_SIGN);
    int side=fabs(s.x)>v.x*(real)0.40824829f?1:-1;
    return dd_finish_sum(t,correction,-k,side);
}
FN real cx_small_increment(real x,real y){
    int limit=RDX_F==23?19:100;
    if(rdx_bits(fabs(x))<((word_t)(RDX_BIAS-2*limit)<<RDX_F)&&
       rdx_bits(fabs(y))<((word_t)(RDX_BIAS-limit)<<RDX_F))
        return cx_tiny_increment(x,y);
    pair_t y2=dd_prod(y,y),c=cx_scale(y2,(real)-0.5f);
    pair_t p=dd_mul(dd_prod(x,x),dd_exp_tail(dd_real(x)));
    pair_t q=dd_mul(dd_mul(y2,y2),dd_cos_tail(y2));
    pair_t cross_term=dd_mul(dd_add(dd_real(x),p),dd_add(c,q));
    pair_t leading=dd_add(dd_real(x),c);
    pair_t tail=dd_add(dd_add(p,q),cross_term);
    return dd_finish_sum(leading,tail,0,0);
}
FN pair_t cx_expm1(pair_t z){
    if(!isfinite(z.x)||!isfinite(z.y)){
        pair_t r=cx_exp(z);
        r.x-=1;
        return r;
    }
    if(!((rdx_bits(z.x)|rdx_bits(z.y))&(RDX_SIGN-1)))return z;
    cx_circle_t a=cx_circle(z.y,0);
    cx_exponential_t m=cx_exponential(dd_real(z.x),0);
    real re,im=cx_exp_component(z,m,a.s,a.shift,0,1);
    if(fabs(z.x)>=(RDX_F==23?(real)0x1p-48f:(real)0x1p-106f)&&
       fabs(z.x)<=(RDX_F==23?(real)0x1p-22f:(real)0x1p-51f))
        im=cx_near_unity(z.x,a.s,a.shift);
    if(fabs(z.x)<=(real)0.25f&&fabs(z.y)<=(real)0.5f)
        re=cx_small_increment(z.x,z.y);
    else if(m.k< -RDX_F-8)re=-1;
    else{
        pair_t p=dd_mul(m.m,a.c);
        pair_t t=dd_add(p,dd_real(-rdx_scale(1,-m.k)));
        // Cancellation around one amplifies the error before the
        // subtraction. Scale the guard by the number of lost bits.
        int loss=rdx_exponent(p.x)-rdx_exponent(t.x);
        real guard=rdx_scale(RDX_F==23?(real)512:(real)0x1p32f,loss>0?loss:0);
        if(!t.x||loss>=RDX_F-6||rdx_close(t,m.k,guard))
            re=cx_increment_retry(z,m.k);
        else re=dd_scale(t,m.k);
    }
    if(fabs(re)<(RDX_F==23?(real)0x1p-12f:(real)0x1p-22f)&&
       fabs(z.x)<=(real)0.25f&&fabs(z.y)<=(real)0.5f&&fabs(z.y)>(real)0.015625f)
        re=cx_increment_retry(z,0);
    return pair_make(re,im);
}
)";

inline constexpr auto complex_trigonometric = R"(
// cosh(x) = c * 2^k and sinh(x) = s * 2^(k+shift). For a tiny
// argument, normalize only sinh. Above the polynomial interval use
// exp(|x|) and its reciprocal with one common exponent.
typedef struct {pair_t c,s; int k,shift;} cx_hyperbolic_t;
FN cx_hyperbolic_t cx_hyperbolic(real x){
    cx_hyperbolic_t z;
    z.k=0;
    z.shift=0;
    real a=fabs(x);
    if(a<=(real)0.75f){
        if(rdx_bits(a)<((word_t)(RDX_BIAS-(RDX_F==23?55:128))<<RDX_F)){
            z.shift=rdx_exponent(x);
            z.s=dd_real(rdx_scale(x,-z.shift));
            z.c=dd_real(1);
        }else{
            pair_t s=dd_prod(-a,a);
            z.c=dd_cos(s);
            z.s=dd_times(dd_sinc(s),x);
        }
    }else{
        cx_exponential_t e=cx_exponential(dd_real(a),0);
        pair_t u=dd_real(0);
        if(e.k<=RDX_F+4)u=cx_scale(dd_div(dd_real(1),e.m),rdx_scale(1,-2*e.k));
        z.k=e.k-1;
        z.c=dd_add(e.m,u);
        z.s=dd_sub(e.m,u);
        if(x<0)z.s=dd_neg(z.s);
    }
    return z;
}

// The exact product of two tiny inputs can land halfway between
// subnormals. The leading relative change in sin(x)*sinh(y) is
// (y^2-x^2)/6, followed by a negative term when |x| == |y|.
FN real cx_cross(cx_circle_t d,cx_hyperbolic_t m,real x,real y){
    if(!d.s.x||!m.s.x)return copysign((real)0,d.s.x*m.s.x);
    pair_t a=dd_prod(d.s.x,m.s.x);
    pair_t b=dd_add(dd_prod(d.s.x,m.s.y),dd_prod(d.s.y,m.s.x));
    b.y=fma(d.s.y,m.s.y,b.y);
    int side=(fabs(y)>fabs(x))!=(a.x<0)?1:-1;
    return dd_finish_sum(a,b,d.shift+m.k+m.shift,side);
}
FN real cx_trig_component(pair_t z,cx_circle_t d,cx_hyperbolic_t m,int sine,int hyper_sine){
    pair_t a=sine?d.s:d.c,b=hyper_sine?m.s:m.c;
    if(!a.x||!b.x)return copysign((real)0,a.x*b.x);
    int ps=sine?d.shift:0,hs=hyper_sine?m.shift:0,k=m.k+ps+hs;
    pair_t p=dd_mul(a,b);
    if(rdx_close(p,k,512+8*fabs(z.y)))
        return cx_trig_retry(z,m.k,ps,hs,sine,hyper_sine);
    if(sine&&hyper_sine)return cx_cross(d,m,z.x,z.y);
    return dd_scale(p,k);
}
FN pair_t cx_sin(pair_t z){
    if(!isfinite(z.x)||isnan(z.y))
        return pair_make(z.x==0?z.x:cx_nan(),z.y==0||isinf(z.y)?z.y:cx_nan());
    cx_circle_t a=cx_circle(z.x,0);
    cx_hyperbolic_t b=cx_hyperbolic(z.y);
    return pair_make(cx_trig_component(z,a,b,1,0),cx_trig_component(z,a,b,0,1));
}
FN pair_t cx_cos(pair_t z){
    if(!isfinite(z.x)||isnan(z.y)){
        real u=z.x==0||z.y==0?-copysign((real)0,z.x)*copysign((real)1,z.y):cx_nan();
        return pair_make(isinf(z.y)?fabs(z.y):cx_nan(),u);
    }
    cx_circle_t a=cx_circle(z.x,0);
    cx_hyperbolic_t b=cx_hyperbolic(z.y);
    return pair_make(cx_trig_component(z,a,b,0,0),-cx_trig_component(z,a,b,1,1));
}
FN pair_t cx_sinh(pair_t z){return cx_mi(cx_sin(cx_i(z)));}
FN pair_t cx_cosh(pair_t z){
    if(isnan(z.y)&&z.x==0)return pair_make(cx_nan(),z.x*copysign((real)1,z.y));
    return cx_cos(cx_i(z));
}

FN pair_t cx_tanh(pair_t z){
    if(!isfinite(z.y)||isnan(z.x)){
        if(isinf(z.x))return pair_make(copysign((real)1,z.x),copysign((real)0,z.y));
        return pair_make(cx_nan(),z.y==0?z.y:cx_nan());
    }
    cx_circle_t a=cx_circle(z.y,0);
    cx_hyperbolic_t b=cx_hyperbolic(z.x);
    // Beyond this point even 1/sinh(x)^2 is below half the
    // smallest subnormal. No reduction of exp(|x|) is needed.
    if(2*b.k>RDX_BIAS+RDX_F+3)
        return pair_make(copysign((real)1,z.x),copysign((real)0,a.s.x)*copysign((real)1,a.c.x));
    pair_t u=cx_scale(dd_mul(b.s,b.s),rdx_scale(1,2*b.shift));
    pair_t v=cx_scale(dd_mul(a.c,a.c),rdx_scale(1,-2*b.k));
    pair_t d=dd_add(u,v);
    pair_t r=dd_div(dd_mul(b.s,b.c),d);
    pair_t i=dd_div(dd_mul(a.s,a.c),d);
    int shift=a.shift-2*b.k;
    real guard=1024+16*fabs(z.x);
    real re=b.s.x==0?z.x:rdx_close(r,b.shift,guard)?
            cx_tangent_retry(z,b.k,a.shift,b.shift,0):dd_scale(r,b.shift);
    real im=a.s.x==0?z.y:rdx_close(i,shift,guard)?
            cx_tangent_retry(z,b.k,a.shift,b.shift,1):dd_scale(i,shift);
    return pair_make(re,im);
}
FN pair_t cx_tan(pair_t z){return cx_mi(cx_tanh(cx_i(z)));}
)";

} // namespace radix::gpu::source
