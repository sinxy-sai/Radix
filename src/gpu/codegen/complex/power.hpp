#pragma once

namespace radix::gpu::source {

inline constexpr auto complex_power_helpers = R"(
FN int cx_sign(real x){return (rdx_bits(x)&RDX_SIGN)!=0;}
FN pair_t cx_quadrant(pair_t p,int q){
    if(q&1)p=cx_i(p);
    if(q&2)p=cx_neg(p);
    return p;
}
FN pair_t cx_axial_product(cx_exponential_t m,pair_t z,pair_t w,int q){
    real v=dd_scale(m.m,m.k);
    if(q&1)return pair_make(0,(q&2)?-v:v);
    int below=cx_sign(z.y)!=cx_sign(w.x);
    if(fabs(z.x)==fabs(z.y))below=(below!=(z.x<0))!=((q&3)==0);
    return pair_make((q&2)?-v:v,below?rdx_value(RDX_SIGN):0);
}

// At a real or imaginary axis the small component is an exact
// signed zero. Preserve the side of approach before applying powers.
FN pair_t cx_axis_power(pair_t z,pair_t w){
    real x=z.x,y=z.y,a=w.x;
    real t=fabs(x!=0?x:y);
    real v=rdx_positive_power(t,a);
    if(!y){
        int dir=cx_sign(a)!=cx_sign(y),ls=cx_sign(w.y)!=(t<1);
        int odd=fmod(fabs(a),(real)2)==1;
        int below=t==1?(x<0||dir):x<0?(ls!=odd):(dir&&ls);
        return pair_make(x<0&&odd?-v:v,below?rdx_value(RDX_SIGN):0);
    }
    int q=((int)fmod(y<0?-a:a,(real)4))&3;
    int previous=(q+(y<0?1:3))&3;
    int neg=(cx_sign(x)!=(a<0))!=(previous>=2);
    real zero=neg?rdx_value(RDX_SIGN):0;
    return (q&1)?pair_make(zero,q==1?v:-v):pair_make(q?-v:v,zero);
}

// A small integer power may land on a rounding boundary. Retain
// the exact low products before rounding individual components.
typedef struct {td_t x,y;} cx_integer_t;
FN cx_integer_t cx_integer_product(cx_integer_t a,cx_integer_t b){
    td_t r=td_add(td_multiply(a.x,b.x),td_times(td_multiply(a.y,b.y),-1));
    td_t i=td_add(td_multiply(a.x,b.y),td_multiply(a.y,b.x));
    cx_integer_t z={r,i};
    return z;
}
FN cx_integer_t cx_integer_power(pair_t z,int n,int k){
    cx_integer_t a={td_real(rdx_scale(z.x,-k)),td_real(rdx_scale(z.y,-k))};
    cx_integer_t r={td_real(1),td_real(0)};
    for(;;){
        if(n&1)r=cx_integer_product(r,a);
        if(!(n>>=1))break;
        a=cx_integer_product(a,a);
    }
    return r;
}
FN td_t cx_integer_adjust(td_t v,real b,real slope){
    td_t t=td_add(v,td_real(b*slope));
    if(!t.l&&t.m&&slope&&!(b*slope))t.l=(b<0)!=(slope<0)?-1:1;
    return t;
}
FN pair_t cx_integer_scale(cx_integer_t r,int e){
    return pair_make(dd_scale_odd(r.x.h,pair_make(r.x.m,r.x.l),e,0),
                     dd_scale_odd(r.y.h,pair_make(r.y.m,r.y.l),e,0));
}

// The integer multiple of pi/2 stays symbolic so a tiny remainder
// can still be magnified by a large exponential.
FN cx_circle_t cx_power_rotation(pair_t phase,int q,int extra){
    pair_t arg=dd_shift(phase,extra);
    real steps=round(arg.x*(real)2/RDX_PI);
    // Keep a large quotient in the floating format until after the
    // full rotation has been subtracted. Only two bits select the quadrant.
    int n=(int)(fabs(steps)<(real)0x1p30f?steps:fmod(steps,(real)4));
    pair_t r=dd_sub(arg,dd_times(dd_pi_2(),steps));
    cx_phase_t t={r,(n+q)&3};
    return cx_rotate(t,0);
}
FN pair_t cx_power_product(cx_exponential_t m,pair_t phase,int q,int extra){
    if(extra< -(RDX_F+10))
        return cx_quadrant(pair_make(dd_scale(m.m,m.k),dd_scaled_product(m.m,phase,m.k+extra)),q);
    return cx_exponential_product(m,cx_power_rotation(phase,q,extra));
}
)";

inline constexpr auto complex_power = R"(
typedef struct {pair_t p;int k;} cx_polar_t;
FN cx_polar_t cx_polar_times(pair_t p,real a,int shift){
    int e=rdx_exponent(p.x),f=rdx_exponent(a);
    cx_polar_t x={dd_times(dd_shift(p,-e),rdx_scale(a,-f)),e+f+shift};
    if(!x.p.x)x.k=-8192;
    return x;
}
// For z=1+iy with y near the subnormal grid, the imaginary
// component begins at a*y. A halfway product still needs the sign
// of b*(1-2a)*y^2/2 - (a-1)*(a*(a-2)-3b^2)*y^3/6.
FN pair_t cx_tiny_power(real y,real a,real b){
    if(!a)return pair_make(1,copysign((real)0,b));
    int e=rdx_exponent(y),k=RDX_BIAS/2;
    pair_t p=dd_prod(rdx_scale(y,-e),a);
    real t=(a-1)*(a*(a-2)-3*b*b);
    real rem=fma(3*(1-2*a),rdx_scale(b,k),-t*rdx_scale(y,k));
    int side=(rem>0)-(rem<0);
    return pair_make(1,dd_scale_odd(p.x,pair_make(p.y,p.y!=0?(real)side:(real)0),e,side));
}
FN pair_t cx_power_round(pair_t z,pair_t w,cx_exponential_t m,pair_t phase,int q,int extra,real size){
#if RDX_F == 23
    if(!extra&&m.k>=-148&&m.k<=150){
        cx_circle_t d=cx_power_rotation(phase,q,0);
        pair_t a=dd_mul(m.m,d.c),b=dd_mul(m.m,d.s);
        real bound=((real)0x1p-46f)*((real)1+size+fabs(phase.x))*m.m.x;
        if(a.x+(a.y+bound)!=a.x+(a.y-bound)||b.x+(b.y+bound)!=b.x+(b.y-bound))
            return cx_fixed_pow(z,w);
        return pair_make(dd_scale(a,m.k),dd_scale(b,m.k+d.shift));
    }
#endif
    return cx_power_product(m,phase,q,extra);
}
// Sign of the infinite terms of Re(w log z). A zero growth
// count here means that the limit is indeterminate.
FN pair_t cx_power_limit(pair_t z,pair_t w){
    real x=z.x,y=z.y,a=w.x,b=w.y,inf=rdx_value(RDX_INF);
    int unbounded=isinf(x)||isinf(y),unknown=isnan(x)||isnan(y);
    if(x==0&&y==0){
        if(isinf(b)&&!isinf(a))return pair_make(cx_nan(),cx_nan());
        if(a>0)return pair_make(0,0);
        return pair_make(a<0?inf:cx_nan(),cx_nan());
    }
    if((unknown&&!unbounded)||(unbounded&&(a==0||isnan(a))))return pair_make(cx_nan(),cx_nan());
    int growth=0;
    if(unbounded||isinf(a)){
        int side=1;
        if(!unbounded&&fabs(x)<=1&&fabs(y)<=1){
            if(fabs(x)==1||fabs(y)==1)side=x!=0&&y!=0;
            else side=cx_norm_delta(x,y,0,0).x>0?1:-1;
        }
        growth=a<0?-side:side;
    }
    if(isinf(b)&&!unknown&&(x<0||y!=0)&&!(x==inf&&isfinite(y)))
        growth+=cx_sign(y)==cx_sign(b)?-1:1;
    if(growth<0)return pair_make(0,0);
    return pair_make(growth>0?inf:cx_nan(),cx_nan());
}
FP_COLD pair_t cx_polar_power(pair_t z,pair_t w){
    real x=z.x,y=z.y,a=w.x,b=w.y;
    real ax=fabs(x),ay=fabs(y),hi=ax>ay?ax:ay,lo=ax>ay?ay:ax;
    if(!a&&!b)return pair_make(1,0);
    if(!hi||!isfinite(x)||!isfinite(y)||!isfinite(a)||!isfinite(b))
        return cx_power_limit(z,w);
    int k=rdx_exponent(hi);
    if(b==0){
        if((!ax&&a==trunc(a))||(!ay&&(x>0||a==trunc(a))))return cx_axis_power(z,w);
        if(a==1)return z;
        if(a==(real)0.5f)return cx_sqrt(z);
        if(a==2)return cx_mul(z,z);
        if(a==-1)return cx_div(pair_make(1,0),z);
    }
    if(a>0&&a<=32&&a==trunc(a)&&lo&&k-rdx_exponent(lo)<RDX_BIAS/2&&
       (!b||fabs(b)<=(RDX_F==23?(real)0x1p-48f:rdx_scale(1,-106)))){
        int n=(int)a;
        cx_integer_t r=cx_integer_power(z,n,k);
        if(!b){
            pair_t v=cx_integer_scale(r,n*k);
            if(ax==ay&&!(n&1)){
                int q=n/2*(x<0?3:1);
                if(q&1)v.x=0;
                else{
                    int below=(cx_sign(y)!=(x<0))!=((q&3)==0);
                    v.y=below?rdx_value(RDX_SIGN):0;
                }
            }
            return v;
        }
        // If z^n is an exact midpoint, even an infinitesimal change
        // in the exponent matters. Keep the linear term i*b*log(z)
        // while both components are well separated from zero.
        if(fabs(r.x.h)>fabs(r.y.h)*(real)0x1p-12f&&fabs(r.y.h)>fabs(r.x.h)*(real)0x1p-12f){
            pair_t l=cx_log(z);
            real dr=fma(-r.x.h,l.y,-r.y.h*l.x),di=fma(r.x.h,l.x,-r.y.h*l.y);
            r.x=cx_integer_adjust(r.x,b,dr);
            r.y=cx_integer_adjust(r.y,b,di);
            return cx_integer_scale(r,n*k);
        }
    }
    real bound=RDX_F==23?(real)0x1p10f:(real)0x1p35f;
    if(fabs(a)>bound||fabs(b)>bound)return cx_fixed_pow(z,w);
    if(x==1&&ay&&a&&rdx_exponent(ay)< -RDX_F+2){
        int eb=rdx_exponent(b),ea=rdx_exponent(a),ey=rdx_exponent(ay);
        if(ey+ea< -RDX_F+2&&(!b||ey+eb<ea-RDX_F-4))return cx_tiny_power(y,a,b);
    }
    if(k>=-2&&k<=2)k=0;
    pair_t radius=cx_radius(x,ay,dd_real(x),k,0);
    int limit=RDX_F==23?24:160;
    int en=rdx_exponent(lo),ed=rdx_exponent(hi);
    int shift=0,radial=0;
    pair_t delta=dd_real(0);
    real units=ax==ay?(real)0.5f:ax<ay?1:0;
    if(x<0)units=2-units;
    units=copysign(units,y);
    if(lo&&ax!=ay){
        if(en-ed< -limit){
            shift=en-ed;
            delta=dd_div(dd_real(rdx_scale(lo,-en)),dd_real(rdx_scale(hi,-ed)));
            if(hi==1){
                radius=dd_mul(delta,delta);
                radial=2*shift-1;
            }
        }else delta=dd_angle(dd_real(rdx_scale(lo,-ed)),dd_real(rdx_scale(hi,-ed)),0,0);
        if(((ay>ax)!=(x<0))!=cx_sign(y))delta=dd_neg(delta);
    }
    pair_t theta=dd_add(dd_times(dd_pi_2(),units),dd_shift(delta,shift));
    pair_t scale=dd_sub(dd_times(dd_shift(radius,radial),a),dd_times(theta,b));
    cx_exponential_t m=cx_exponential(scale,0);
    if(units!=0&&fabs(a)<(real)0.125f){
        delta=theta;
        shift=0;
        units=0;
    }
    pair_t turn=dd_prod(units,fmod(a,(real)8));
    int q=(int)round(turn.x);
    pair_t frac=dd_mul(dd_add(turn,dd_real(-(real)q)),dd_pi_2());
    cx_polar_t u=cx_polar_times(delta,a,shift),v=cx_polar_times(radius,b,radial);
    int e=u.k>v.k?u.k:v.k;
    if(frac.x&&rdx_exponent(frac.x)>e)e=rdx_exponent(frac.x);
    if(e==-8192)return cx_axial_product(m,z,w,q);
    if(e> -limit)e=0;
    pair_t phase=dd_add(dd_shift(frac,-e),dd_add(dd_shift(u.p,u.k-e),dd_shift(v.p,v.k-e)));
    if(!frac.x&&u.p.x&&v.p.x&&fabs(phase.x)<(RDX_F==23?(real)0x1p-12f:(real)0x1p-35f)*fabs(rdx_scale(u.p.x,u.k-e)))
        return cx_fixed_pow(z,w);
    return cx_power_round(z,w,m,phase,q,e,fabs(scale.x));
}
// In the ordinary range neither the norm nor the power can overflow
// before the final scaling. Skip the normalized-polar bookkeeping.
FN pair_t cx_pow(pair_t z,pair_t w){
    real x=z.x,y=z.y,a=w.x,b=w.y;
    real ax=fabs(x),ay=fabs(y);
    real low=RDX_F==23?(real)0x1p-14f:(real)0x1p-28f;
    real high=RDX_F==23?(real)0x1p10f:(real)0x1p28f;
    if(!(ax>low&&ay>low&&ax<high&&ay<high&&
         fabs(a)>low&&fabs(b)>low&&fabs(a)<high&&fabs(b)<high))
        return cx_polar_power(z,w);
    pair_t radius=cx_radius(x,ay,dd_real(x),0,0);
    pair_t t=dd_angle(dd_real(ay),dd_real(ax),x<0,0);
    if(y<0)t=dd_neg(t);
    pair_t scale=dd_sub(dd_times(radius,a),dd_times(t,b));
    pair_t first=dd_times(radius,b),second=dd_times(t,a);
    pair_t phase=dd_add(first,second);
    if(fabs(phase.x)<(RDX_F==23?(real)0x1p-14f:(real)0x1p-35f)*fabs(first.x))
        return cx_fixed_pow(z,w);
    return cx_power_round(z,w,cx_exponential(scale,0),phase,0,0,fabs(scale.x)+fabs(first.x));
}
)";

} // namespace radix::gpu::source
