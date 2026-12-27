#include "gpu/dialect.hpp"

namespace radix::gpu::source {
namespace {
// MSL does not expose all the libm entry points used by the other generators.
// Keep these local to elementwise and component kernels.
constexpr auto metal_math = R"(
FN float rdx_log1p(float x) {
    if(fabs(x)<0x1p-24f) return x;
    float s=1.0f+x;
    if(!(s>0.0f) || !isfinite(s)) return log(s);
    return log(s)+(x-(s-1.0f))/s;
}
FN float rdx_expm1(float x) {
    if(fabs(x)<0x1p-24f) return x;
    if(fabs(x)>0.5f) return exp(x)-1.0f;
    // Degree 10 at zero, avoiding cancellation near zero.
    float p=1.0f/3628800.0f;
    p=fma(x,p,1.0f/362880.0f);
    p=fma(x,p,1.0f/40320.0f);
    p=fma(x,p,1.0f/5040.0f);
    p=fma(x,p,1.0f/720.0f);
    p=fma(x,p,1.0f/120.0f);
    p=fma(x,p,1.0f/24.0f);
    p=fma(x,p,1.0f/6.0f);
    p=fma(x,p,0.5f);
    return fma(x*x,p,x);
}
FN float rdx_hypot(float a,float b) {
    float x=fabs(a),y=fabs(b);
    if(isinf(x) || isinf(y)) return as_type<float>(0x7f800000u);
    if(isnan(x) || isnan(y)) return x+y;
    float s=max(x,y);
    if(s==0.0f) return s;
    float r=min(x,y)/s;
    return s*sqrt(fma(r,r,1.0f));
}
#define log1p rdx_log1p
#define expm1 rdx_expm1
#define hypot rdx_hypot
)";

constexpr auto metal_arithmetic = R"(
// Use binary32 encodings throughout. In particular the GPU may flush
// both operands of a floating comparison to zero for subnormals.
FN float rdx_nextafter(float a, float b) {
    uint x=as_type<uint>(a), y=as_type<uint>(b);
    uint ax=x&0x7fffffffu, ay=y&0x7fffffffu;
    if(ax>0x7f800000u) return as_type<float>(x|0x00400000u);
    if(ay>0x7f800000u) return as_type<float>(y|0x00400000u);
    if(x==y || (ax==0 && ay==0)) return b;
    if(ax==0) return as_type<float>((y&0x80000000u)|1u);
    bool grow=((x^y)&0x80000000u)==0 && ax<ay;
    return as_type<float>(grow ? x+1u : x-1u);
}
// MSL lacks IEEE remainder. Divide the two significands exactly and
// retain the low quotient bit to break half-way ties toward an even integer.
// The exponent gap is at most 276, including subnormal inputs.
FN float rdx_ieee_remainder(float a, float b) {
    uint bits=as_type<uint>(a), sign=bits&0x80000000u;
    uint x=bits&0x7fffffffu, y=as_type<uint>(b)&0x7fffffffu;
    if(x>=0x7f800000u || y>0x7f800000u || y==0) return as_type<float>(0x7fc00000u);
    if(y==0x7f800000u || x==0) return a;

    int ex=int(x>>23), ey=int(y>>23);
    if(ex) x=(x&0x7fffffu)|0x800000u;
    else {int n=int(clz(x))-8; x<<=n; ex=1-n;}
    if(ey) y=(y&0x7fffffu)|0x800000u;
    else {int n=int(clz(y))-8; y<<=n; ey=1-n;}

    if(ex<ey) {
        if(ex+1<ey || x<=y) return a;
        x=2u*y-x;
        sign^=0x80000000u;
    } else {
        while(ex>ey) {
            if(x>=y) x-=y;
            x<<=1;
            --ex;
        }
        bool odd=x>=y;
        if(odd) x-=y;
        if(2u*x>y || (2u*x==y && odd)) {
            x=y-x;
            sign^=0x80000000u;
        }
    }
    if(!x) return as_type<float>(sign);
    int shift=int(clz(x))-8;
    x<<=shift;
    ex-=shift;
    uint magnitude=ex<=0 ? x>>(1-ex) : (uint(ex)<<23)|(x&0x7fffffu);
    return as_type<float>(sign|magnitude);
}
// Some Metal devices flush subnormals even with fast math disabled. For a
// tiny input or result, form the exact 48-bit product and round once to
// binary32, including the transition to the smallest normal.
FN float rdx_mul(float a,float b) {
    uint x=as_type<uint>(a), y=as_type<uint>(b), sign=(x^y)&0x80000000u;
    x&=0x7fffffffu; y&=0x7fffffffu;
    int ex=int(x>>23), ey=int(y>>23);
    if(ex && ey && ex+ey>=128) return a*b;
    if(ex==255 || ey==255) {
        if(!x || !y || x>0x7f800000u || y>0x7f800000u) return a*b;
        return as_type<float>(sign|0x7f800000u);
    }
    if(!x || !y) return as_type<float>(sign);
    uint mx=(x&0x7fffffu)|(ex ? 0x800000u : 0u);
    uint my=(y&0x7fffffu)|(ey ? 0x800000u : 0u);
    ulong m=ulong(mx)*ulong(my);
    int scale=max(ex,1)+max(ey,1)-300;
    uint hi=uint(m>>32);
    int top=hi ? 63-int(clz(hi)) : 31-int(clz(uint(m)));
    int power=max(top+scale,-126);
    int shift=power-23-scale;
    if(shift>48) return as_type<float>(sign);
    if(shift>0) {
        ulong bias=(ulong(1)<<(shift-1))-ulong(1)+((m>>shift)&ulong(1));
        m=(m+bias)>>shift;
    }
    return as_type<float>(sign|((uint(power+126)<<23)+uint(m)));
}
FN float rdx_add(float a,float b) {
    uint x=as_type<uint>(a)&0x7fffffffu, y=as_type<uint>(b)&0x7fffffffu;
    // Above 2^-100 even the smaller adjacent gap exceeds two subnormals.
    if(max(x,y)>=0x0d800000u) return a+b;
    return rdx_mul(rdx_mul(a,0x1p32f)+rdx_mul(b,0x1p32f),0x1p-32f);
}
)";

// Scaling by the largest component directly requires an inexact division
// even for small integer triples (5, 12, 13). Pick reciprocal powers of two
// that are both normal. The largest scaled component lies in [2^-23, 4).
// Inspect the bits before doing arithmetic on devices that flush subnormals.
constexpr auto metal_norm = R"(
    uint largest=0;
    bool has_nan=false;
    for(idx_t k=0;k<N;++k)for(unsigned c=0;c<C;++c){
        uint bits=as_type<uint>(x[base+offset(k)*C+c])&0x7fffffffu;
        if(bits==0x7f800000u){y[i]=as_type<float>(bits);return;}
        if(bits>0x7f800000u)has_nan=true;
        largest=max(largest,bits);
    }
    if(has_nan){y[i]=as_type<float>(0x7fc00000u);return;}
    if(!largest){y[i]=0.0f;return;}
    uint e=clamp(largest>>23,1u,253u);
    float factor=as_type<float>((254u-e)<<23);
    partial_t squares=zero_acc();
    for(idx_t k=0;k<N;++k)for(unsigned c=0;c<C;++c){
        float a=rdx_mul(x[base+offset(k)*C+c],factor);
        float p=a*a;
        squares=add_term(squares,p);
        squares=add_term(squares,fma(a,a,-p));
    }
    // Correct the root using both the square residual and the low sum.
    float r=sqrt(squares.hi);
    float residual=fma(-r,r,squares.hi)+squares.lo;
    r+=0.5f*residual/r;
    y[i]=rdx_mul(r,as_type<float>(e<<23));
)";

Dialect::Replacement replacement(tensor::Operation op) {
    using tensor::Operation;
    using Arg = std::string_view;
    switch (op) {
        case Operation::add: case Operation::subtract: case Operation::multiply:
            return [](std::ostream& out, Operation kind, Arg x, Arg y, Arg) {
                out << (kind == Operation::multiply ? "rdx_mul(" : "rdx_add(")
                    << x << (kind == Operation::subtract ? ",-" : ",") << y << ")";
            };
        case Operation::multiply_add:
            return [](std::ostream& out, Operation, Arg x, Arg y, Arg z) {
                out << "rdx_add(rdx_mul(" << x << "," << y << ")," << z << ")";
            };
        case Operation::cbrt:
            return [](std::ostream& out, Operation, Arg x, Arg, Arg) {
                out << "copysign(pow(fabs(" << x << "),1.0f/3.0f)," << x << ")";
            };
        case Operation::nextafter: case Operation::ieee_remainder:
            return [](std::ostream& out, Operation kind, Arg x, Arg y, Arg) {
                out << "rdx_" << tensor::info(kind).name << "(" << x << "," << y << ")";
            };
        default: return nullptr;
    }
}

void preamble(std::ostream& out, bool) {
    out << "#include <metal_stdlib>\nusing namespace metal;\n#define FN inline\n"
          << "#define SHARED threadgroup\n#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)\n"
          << "#define GROUP tg\n#define LANE lid\n"
          << "#define TICKET(p) atomic_fetch_add_explicit(p,1u,memory_order_relaxed)\n";
}
}  // namespace

const Dialect& metal() {
    static const Dialect value{preamble, "kernel ", "device ",
        {"as_type<uint>(x)", "as_type<float>(u)", "clz(u)"}, {},
        ",uint tid [[thread_position_in_grid]]){idx_t i=tid;\n",
        ",uint tg [[threadgroup_position_in_grid]],uint lid [[thread_index_in_threadgroup]]",
        "ulong", "atomic_uint", metal_math, metal_arithmetic, R"(
    uint ax=as_type<uint>(x)&0x7fffffffu, ay=as_type<uint>(y)&0x7fffffffu;
    if(ax && ay && (ax<0x800000u || ay<0x800000u || fabs(p)<0x1p-102f)) a.pad=1;
)", true, replacement, metal_norm};
    return value;
}
}  // namespace radix::gpu::source
