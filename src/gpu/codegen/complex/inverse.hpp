#pragma once

namespace radix::gpu::source {

inline constexpr auto complex_inverse = R"(
FN pair_t cx_circle_delta(real x,real y){
    // x^2+y^2-1, preserving the distance to either branch point.
    return dd_add(dd_mul(dd_sum(x,-1),dd_sum(x,1)),dd_prod(y,y));
}
FN real cx_axis_ratio(real a,pair_t b,int shift,int side){
    if(!rdx_bits(a))return 0;
    int en=rdx_exponent(a),ed=rdx_exponent(b.x);
    real n=rdx_scale(a,-en);
    pair_t d=dd_shift(b,-ed);
    real h=dd_div(dd_real(n),d).x;
    pair_t r=dd_add(dd_real(fma(-h,d.x,n)),dd_prod(-h,d.y));
    return dd_scale_odd(h,dd_div(r,d),shift+en-ed,side);
}
FN pair_t cx_scaled_norm(real x,real y,int k){
    real a=rdx_scale(x,-k),b=rdx_scale(y,-k);
    return dd_add(dd_prod(a,a),dd_prod(b,b));
}

FN pair_t cx_atanh(pair_t z){
    real x=fabs(z.x),y=fabs(z.y),a,b;
    if(isinf(x)||isinf(y))
        return pair_make(copysign((real)0,z.x),isnan(y)?y:copysign(RDX_PI*(real)0.5f,z.y));
    if(isnan(x)||isnan(y))return pair_make(x==0?z.x:cx_nan(),cx_nan());
    int k=rdx_exponent(x>y?x:y);
    word_t small=(word_t)(RDX_BIAS-RDX_F-10)<<RDX_F;
    word_t axis=(word_t)(RDX_BIAS-2*RDX_F-12)<<RDX_F;
    if(k>=RDX_F-1){
        // atanh(1/z) = 1/z + 1/(3z^3) + ... . Incorporate the
        // cubic into the denominator of the real quotient so even
        // near-midpoint reciprocals keep the low word of x^2+y^2.
        real u=rdx_scale(x,-k),v=rdx_scale(y,-k);
        pair_t d=dd_add(dd_prod(u,u),dd_prod(v,v));
        real cubic=(u*u-3*v*v)/(3*d.x);
        pair_t t=dd_add(d,dd_real(-rdx_scale(cubic,-2*k)));
        a=cx_axis_ratio(x,t,-2*k,cubic>0?1:-1);
        b=dd_round(dd_sub(dd_pi_2(),dd_shift(dd_div(dd_real(v),d),-k)));
    }else if(x==1&&rdx_bits(y)<small){
        if(!rdx_bits(y)){
            a=rdx_value(RDX_INF);
            b=0;
        }else{
            pair_t l=dd_log_positive(dd_real(y),-1);
            a=(real)-0.5f*dd_round(l);
            b=RDX_PI*(real)0.25f;
        }
    }else{
        // 4*re = log1p(4x / ((1-x)^2+y^2)).
        if(rdx_bits(x)<small){
            pair_t d=dd_add(dd_real(1),dd_prod(y,y));
            a=cx_axis_ratio(x,d,0,y>(real)0.57735027f?-1:1);
        }else{
            pair_t dx=dd_sum(x,-1);
            pair_t d=dd_add(dd_mul(dx,dx),dd_prod(y,y));
            pair_t t=dd_div(dd_real(4*x),d);
            pair_t p=cx_log_increment(t);
            a=rdx_close(p,0,128)?cx_atanh_retry(x,y,0):(real)0.25f*dd_round(p);
        }
        // 2*im = atan2(2y,1-x^2-y^2).
        pair_t v=cx_circle_delta(x,y);
        if(rdx_bits(y)<axis){
            b=x>1?RDX_PI*(real)0.5f:cx_axis_ratio(y,dd_neg(v),0,-1);
        }else{
            int neg=v.x>0;
            pair_t p=dd_angle(dd_real(2*y),neg?v:dd_neg(v),neg,0);
            b=rdx_close(p,0,128)?cx_atanh_retry(x,y,1):(real)0.5f*dd_round(p);
        }
    }
    return pair_make(copysign(a,z.x),copysign(b,z.y));
}
FN pair_t cx_atan(pair_t z){
    pair_t a=cx_atanh(pair_make(z.y,z.x));
    return pair_make(a.y,a.x);
}

// Write asin(x+iy) = u+iv in the first quadrant. Then
// sinh(v)^2 - cos(u)^2 = x^2+y^2-1 and sinh(v)*cos(u) = y.
// Solve for the larger magnitude and divide to find the smaller one.
FN pair_t cx_asin_acos(pair_t z,int cosine){
    real x=fabs(z.x),y=fabs(z.y),u,v;
    int neg=(rdx_bits(z.x)&RDX_SIGN)!=0;
    int k=rdx_exponent(x>y?x:y);
    word_t small=(word_t)(RDX_BIAS-(RDX_F==23?55:160))<<RDX_F;
    if(!isfinite(x)||!isfinite(y)){
        u=x==0?(cosine?RDX_PI*(real)0.5f:0):cosine?rdx_atan2(y,z.x):rdx_atan2(x,y);
        v=isinf(x)||isinf(y)?rdx_value(RDX_INF):x+y;
    }else if(k>(RDX_F==23?26:160)){
        pair_t d=cx_scaled_norm(x,y,k);
        v=(real)0.5f*dd_round(dd_log_positive(d,2*k+2));
        pair_t t=cosine?pair_make(z.x,y):pair_make(y,x);
        u=rdx_atan2(t.y,t.x);
    }else if(x==1&&rdx_bits(y)<small){
        // The square-root singularity reaches down to the least
        // subnormal. Normalize y before taking the square root.
        int e=rdx_exponent(y)>>1;
        v=rdx_bits(y)?rdx_scale(dd_round(dd_root(dd_real(rdx_scale(y,-2*e)))),e):0;
        u=cosine?(neg?RDX_PI:v):RDX_PI*(real)0.5f;
    }else{
        pair_t one=dd_real(1),t=cx_circle_delta(x,y);
        int inside=t.x<0;
        pair_t d=dd_root(dd_add(dd_mul(t,t),dd_prod(2*y,2*y)));
        pair_t p=dd_root(cx_scale(dd_add(inside?dd_neg(t):t,d),(real)0.5f));
        int near_y=rdx_bits(y)<small;
        pair_t q=near_y?dd_real(0):dd_div(dd_real(y),p);
        pair_t h=inside?q:p,c=inside?p:q;
        pair_t square=dd_mul(h,h);
        pair_t a=dd_root(dd_add(one,square));
        pair_t b=dd_mul(a,c);
        if(near_y&&inside)
            v=cx_axis_ratio(y,p,0,-1);
        else{
            pair_t inc=dd_add(h,dd_div(square,dd_add(one,a)));
            pair_t l=cx_log_increment(inc);
            v=rdx_close(l,0,256)?cx_asin_retry(x,y,cosine,neg,1):dd_round(l);
        }
        if(near_y&&!inside)
            u=cosine?(neg?RDX_PI:cx_axis_ratio(y,p,0,-1)):RDX_PI*(real)0.5f;
        else if(rdx_bits(x)<small)
            u=cosine?RDX_PI*(real)0.5f:cx_axis_ratio(x,b,0,1);
        else{
            pair_t theta=cosine?dd_angle(b,dd_real(x),neg,0):dd_angle(dd_real(x),b,0,0);
            u=rdx_close(theta,0,256)?cx_asin_retry(x,y,cosine,neg,0):dd_round(theta);
        }
    }
    return pair_make(cosine?u:copysign(u,z.x),copysign(v,rdx_value(rdx_bits(z.y)^(cosine?RDX_SIGN:0))));
}
FN pair_t cx_asin(pair_t z){return cx_asin_acos(z,0);}
FN pair_t cx_acos(pair_t z){return cx_asin_acos(z,1);}
FN pair_t cx_asinh(pair_t z){
    pair_t a=cx_asin(pair_make(z.y,z.x));
    return pair_make(a.y,a.x);
}
FN pair_t cx_acosh(pair_t z){
    if(z.x==0&&isnan(z.y))return pair_make(cx_nan(),cx_nan());
    pair_t a=cx_acos(z);
    return pair_make(fabs(a.y),copysign(a.x,z.y));
}
)";

} // namespace radix::gpu::source
