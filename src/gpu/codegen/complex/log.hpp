#pragma once

namespace radix::gpu::source {

inline constexpr auto complex_logarithm = R"(
// Keep the norm increment separate near the unit circle. In log1p
// the small argument x is available even if 1+x rounded to one.
FN pair_t cx_norm_delta(real x,real y,real add,int plus){
    if(plus&&fabs(x)<(real)0.5f){
        pair_t t=dd_add(dd_prod(y,y),dd_real(2*x));
        return dd_add(t,dd_prod(x,x));
    }
    real a=plus?1+x:x;
    pair_t u=dd_prod(a,a),v=dd_prod(y,y);
    pair_t h=dd_sum(u.x,v.x);
    pair_t r=dd_add(dd_sum(h.x-1,h.y),dd_sum(u.y,v.y));
    if(add!=(real)0)r=dd_add(r,dd_prod(2*a,add));
    return r;
}
FN pair_t cx_radius(real x,real y,pair_t a,int k,int plus){
    pair_t u=dd_shift(a,-k);
    real b=rdx_scale(y,-k);
    pair_t t=dd_add(dd_mul(u,u),dd_prod(b,b));
    if(!k&&fabs(t.x-1)<(real)0.25f){
        pair_t d=cx_norm_delta(x,y,a.y,plus);
        return cx_scale(dd_log1p_small(d),(real)0.5f);
    }
    return cx_scale(dd_log_positive(t,2*k),(real)0.5f);
}

// Around the unit circle the squares are exact in two words, but
// their sum may lose the lowest term before subtracting one. Keep the
// small difference separate through the whole log1p recurrence.
RDX_SLOW real cx_radius_retry(real x,real y,pair_t a,int k,int plus,int base){
    td_t u=td_pair(dd_shift(a,-k));
    real b=rdx_scale(y,-k);
    td_t v=td_pair(dd_prod(b,b));
    td_t norm=td_add(td_multiply(u,u),v);
    td_t p;
    if(!k&&fabs(norm.h-1)<(real)0.25f){
        td_t d;
        if(plus&&fabs(x)<(real)0.5f){
            d=td_add(td_add(v,td_real(2*x)),td_pair(dd_prod(x,x)));
        }else{
            d=td_add(norm,td_real(-1));
        }
        p=td_log_reduced(d);
    }else{
        p=td_log_positive(norm,2*k);
    }
    if(base==2)p=td_quotient(p,td_ln2());
    if(base==10)p=td_quotient(p,td_log_positive(td_real(10),0));
    return td_round(td_times(p,(real)0.5f));
}

// In log1p(x+iy), x+y^2/2 can nearly vanish with both terms
// subnormal. Work in a common larger binade before adding x^2/2
// and the first log correction. At a remaining exact half step,
// the sign of x^2/2-(x+y^2/2)^2 determines the rounding direction.
FN real cx_log_tiny(real x,real y,int base){
    int k=RDX_F==23?80:576;
    real u=rdx_scale(x,k/2),v=rdx_scale(y,k/2);
    pair_t a=dd_add(dd_real(rdx_scale(x,k)),cx_scale(dd_prod(v,v),(real)0.5f));
    pair_t b=dd_add(a,cx_scale(dd_prod(u,u),(real)0.5f));
    pair_t d=dd_sub(b,dd_shift(dd_mul(b,b),-k));
    int side=fabs(rdx_scale(x,k))>fabs(a.x)*(real)1.41421356f?1:-1;
    pair_t p=dd_log_base(d,base);
    // For tiny x and y the first even correction can be below
    // the low word, yet determine the side of a normal midpoint.
    if(!base&&rdx_close(p,0,64)){
        td_t h=td_add(td_real(rdx_scale(x,k)),td_pair(cx_scale(dd_prod(v,v),(real)0.5f)));
        h=td_add(h,td_pair(cx_scale(dd_prod(u,u),(real)0.5f)));
        td_t q=td_shift(td_multiply(h,h),-k);
        td_t r=td_add(h,td_neg(q));
        if(!r.l&&r.m)r.l=(real)side;
        return dd_scale_odd(r.h,pair_make(r.m,r.l),-k,side);
    }
    return dd_scale_tail(p,-k,side);
}

FN pair_t cx_log_value(pair_t z,int plus,int base){
    pair_t a=plus&&isfinite(z.x)?dd_sum(1,z.x):dd_real(z.x);
    real x=fabs(a.x),y=fabs(z.y);
    word_t ax=rdx_bits(x),ay=rdx_bits(y);
    real phi=cx_argument(a,z.y,base);
    if(!(ax|ay))return pair_make(-rdx_value(RDX_INF),phi);
    if(!isfinite(x)||!isfinite(y))
        return pair_make(isinf(x)||isinf(y)?rdx_value(RDX_INF):x+y,phi);
    int ex=rdx_exponent(x),ey=rdx_exponent(y);
    int k=ax>ay?ex:ey;
    if(k>=-2&&k<=2)k=0;
    int limit=RDX_F==23?20:72;
    word_t small=(word_t)(RDX_BIAS-limit)<<RDX_F;
    real radius;
    if(plus&&ay<small&&rdx_bits(fabs(z.x))<((word_t)(RDX_BIAS-2*limit)<<RDX_F))
        radius=cx_log_tiny(z.x,y,0);
    else if(x==1&&ay<small&&a.y==0)
        radius=cx_log_tiny(0,y,base);
    else if(y==1&&ax<small)
        radius=cx_log_tiny(0,x,base);
    else{
        pair_t p=dd_log_base(cx_radius(z.x,y,a,k,plus),base);
        radius=rdx_close(p,0,256)?cx_radius_retry(z.x,y,a,k,plus,base):dd_round(p);
    }
    return pair_make(radius,phi);
}
FN pair_t cx_log(pair_t z){return cx_log_value(z,0,0);}
FN pair_t cx_log2(pair_t z){return cx_log_value(z,0,2);}
FN pair_t cx_log10(pair_t z){return cx_log_value(z,0,10);}
FN pair_t cx_log1p(pair_t z){return cx_log_value(z,1,0);}
)";

} // namespace radix::gpu::source
