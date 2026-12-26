#include "driver.hpp"
#include "math_source.hpp"
#include <sstream>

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

// Kernels contain only library-defined operations and validated numeric
// extents. No device name, pointer or user source is interpolated.
std::string index(const Layout& layout, const char* variable) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    std::size_t divisor = 1;
    out << "0ULL";
    for (auto i = layout.shape.size(); i-- > 0;) {
        if (layout.shape[i] > 1 && layout.strides[i])
            out << "+((" << variable << "/" << divisor << "ULL)%" << layout.shape[i] << "ULL)*"
                << layout.strides[i] << "ULL";
        divisor *= layout.shape[i];
    }
    return out.str();
}

struct Kernel : std::ostringstream {
    ApiKind kind;
    unsigned params{};
    Kernel(ApiKind api, DType type, bool wide = false) : kind(api) {
        imbue(std::locale::classic());
        switch (kind) {
        case ApiKind::opencl:
            if (wide || wide_type(type)) *this << "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n";
            *this << R"(
#pragma OPENCL FP_CONTRACT OFF
#define FN static inline
#define SHARED __local
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define LANE get_local_id(0)
#define GROUP get_group_id(0)
#define TICKET(p) atomic_inc(p)
)";
            break;
        case ApiKind::cuda:
            *this << R"(
#define FN __device__ inline
#define SHARED __shared__
#define SYNC __syncthreads()
#define LANE threadIdx.x
#define GROUP blockIdx.x
#define TICKET(p) atomicAdd(p,1u)
)";
            break;
        case ApiKind::hip:
            *this << R"(
#define FN __attribute__((device)) inline
#define SHARED __attribute__((shared))
#define SYNC __builtin_amdgcn_s_barrier()
#define LANE __builtin_amdgcn_workitem_id_x()
#define GROUP __builtin_amdgcn_workgroup_id_x()
#define TICKET(p) __atomic_fetch_add(p,1u,__ATOMIC_RELAXED)
#define isfinite __builtin_isfinite
#define isnan __builtin_isnan
#define isinf __builtin_isinf
)";
            // Driver COMGR supplies OCML. No HIP SDK headers are needed.
            for (auto name : {"sqrt","sin","cos","exp","log","cosh","sinh","fabs","exp2","log2",
                              "expm1","log1p","log10","tan","asin","acos","atan","hypot","atan2",
                              "copysign","pow","fma","trunc","floor","ceil","round","fmod","cbrt",
                              "nextafter","remainder","tanh","asinh","acosh","atanh"}) {
                const auto op = std::string_view(name);
                const bool multi_arg = op=="hypot" || op=="atan2" || op=="pow" || op=="copysign" || op=="fma" ||
                                       op=="fmod" || op=="nextafter" || op=="remainder";
                for (bool fp64 : {false,true}) {
                    auto t = fp64 ? "double" : "float";
                    auto args = std::string(t)+" a";
                    if (multi_arg) args += std::string(",")+t+" b";
                    if (op=="fma") args += std::string(",")+t+" c";
                    auto symbol = "__ocml_"+std::string(name)+(fp64 ? "_f64" : "_f32");
                    *this << "extern \"C\" __attribute__((device)) " << t << ' ' << symbol << '(' << args << ");\n"
                          << "FN " << t << ' ' << name << '(' << args << "){return " << symbol
                          << "(a" << (multi_arg ? ",b" : "") << (op=="fma" ? ",c" : "") << ");}\n";
                }
            }
            break;
        case ApiKind::metal:
            *this << "#include <metal_stdlib>\nusing namespace metal;\n#define FN inline\n"
                  << "#define SHARED threadgroup\n#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)\n"
                  << "#define GROUP tg\n#define LANE lid\n"
                  << "#define TICKET(p) atomic_fetch_add_explicit(p,1u,memory_order_relaxed)\n";
            break;
        }
        *this << "typedef " << (wide_type(type) ? "double" : "float") << " real;\n"
              << "typedef " << (wide ? "double" : "float") << " acc_t;\n"
              << "typedef " << (kind == ApiKind::metal ? "ulong" : "unsigned long long") << " idx_t;\n";
    }

    std::string finish() const {
        auto src = str();
        // Metal uses unsigned long for its 64-bit index literals.
        if (kind == ApiKind::metal)
            for (auto i = src.find("ULL"); i != std::string::npos; i = src.find("ULL",i+2)) src.erase(i+2,1);
        return src;
    }

    void begin() {
        switch (kind) {
            case ApiKind::opencl: *this << "__kernel "; break;
            case ApiKind::cuda: *this << "extern \"C\" __global__ "; break;
            case ApiKind::hip: *this << "extern \"C\" __attribute__((global)) "; break;
            case ApiKind::metal: *this << "kernel "; break;
        }
        *this << "void run(";
    }

    void arg(const std::string& declaration) {
        if (params) *this << ',';
        if (kind == ApiKind::opencl) *this << "__global ";
        if (kind == ApiKind::metal) *this << "device ";
        *this << declaration;
        if (kind == ApiKind::metal) *this << " [[buffer(" << params << ")]]";
        ++params;
    }

    void group_body() {
        if (kind == ApiKind::metal)
            *this << ",uint tg [[threadgroup_position_in_grid]],uint lid [[thread_index_in_threadgroup]]";
        *this << "){\n";
    }

    void body(std::size_t count) {
        if (kind == ApiKind::metal) {
            if (params > 31 || count > 0xffffffffULL) throw ShapeError("Metal kernel limits exceeded");
            *this << ",uint tid [[thread_position_in_grid]]){idx_t i=tid;\n";
        } else if (kind == ApiKind::opencl) *this << "){idx_t i=get_global_id(0);\n";
        else *this << "){idx_t i=(idx_t)GROUP*128+LANE;\n";
        *this << "if(i>=" << count << "ULL) return;\n";
    }
};

constexpr auto pair_type = R"(
typedef struct { real x,y; } pair_t;
FN pair_t pair_make(real x,real y){pair_t z={x,y};return z;}
)";
constexpr auto complex_ops = R"(
FN pair_t cx_add(pair_t a,pair_t b){return pair_make(a.x+b.x,a.y+b.y);}
FN pair_t cx_sub(pair_t a,pair_t b){return pair_make(a.x-b.x,a.y-b.y);}
FN pair_t cx_mul(pair_t a,pair_t b){return pair_make(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
FN pair_t cx_div(pair_t a,pair_t b){
    real s=fabs(b.x)>fabs(b.y)?fabs(b.x):fabs(b.y);
    if((isinf(b.x)||isinf(b.y)) && isfinite(a.x) && isfinite(a.y)) {
        real u=copysign((real)isinf(b.x),b.x), v=copysign((real)isinf(b.y),b.y);
        return pair_make(copysign((real)0,a.x*u+a.y*v),copysign((real)0,a.y*u-a.x*v));
    }
    if(s==(real)0)return pair_make(a.x/b.x,a.y/b.x);
    real u=b.x/s,v=b.y/s,d=u*u+v*v;
    real x=a.x/s,y=a.y/s;
    real r=x*u+y*v,t=y*u-x*v;
    if(isfinite(r) && isfinite(t))return pair_make(r/d,t/d);
    if(!isfinite(a.x)||!isfinite(a.y)||!isfinite(s))return pair_make(r/d,t/d);
    if(b.y==(real)0)return pair_make(a.x/b.x,a.y/b.x);
    if(b.x==(real)0)return pair_make(a.y/b.y,-a.x/b.y);
    // Only the exceptional path scales before adding. The exponent
    // difference is applied after division, avoiding inf/inf and inf-inf.
    int ea=rdx_exponent(fabs(a.x)>fabs(a.y)?fabs(a.x):fabs(a.y)),eb=rdx_exponent(s);
    x=rdx_scale(a.x,-ea); y=rdx_scale(a.y,-ea);
    u=rdx_scale(b.x,-eb); v=rdx_scale(b.y,-eb); d=u*u+v*v;
    return pair_make(rdx_scale((x*u+y*v)/d,ea-eb),rdx_scale((y*u-x*v)/d,ea-eb));
}
FN pair_t cx_neg(pair_t a){return pair_make(-a.x,-a.y);}
FN pair_t cx_conj(pair_t a){return pair_make(a.x,-a.y);}
FN pair_t cx_exp(pair_t a){
    real e=exp(a.x);return pair_make(e*cos(a.y),a.y==(real)0?a.y:e*sin(a.y));
}
FN pair_t cx_log(pair_t a){
    real x=fabs(a.x),y=fabs(a.y),s=x>y?x:y;
    if(isinf(x)||isinf(y))return pair_make(isinf(x)?x:y,atan2(a.y,a.x));
    real r=(x>y?y:x)/s;
    return pair_make(s==(real)0?log(s):log(s)+(real)0.5f*log1p(r*r),atan2(a.y,a.x));
}
FN pair_t cx_sqrt(pair_t a){
    real x=fabs(a.x),y=fabs(a.y),s=x>y?x:y;
    if(isinf(a.y))return pair_make(y,a.y);
    if(isinf(a.x)) {
        if(a.x>0)return pair_make(x,isnan(a.y)?a.y:copysign((real)0,a.y));
        return pair_make(isnan(a.y)?y:(real)0,copysign(x,a.y));
    }
    if(isnan(x)||isnan(y))return pair_make(x+y,x+y);
    if(s==(real)0)return pair_make((real)0,a.y);
    real r=sqrt(s)*sqrt((hypot(x/s,y/s)+x/s)*(real)0.5f);
    return a.x>=(real)0?pair_make(r,(a.y/r)*(real)0.5f):
                          pair_make((y/r)*(real)0.5f,copysign(r,a.y));
}
FN pair_t cx_sin(pair_t a){return pair_make(sin(a.x)*cosh(a.y),cos(a.x)*sinh(a.y));}
FN pair_t cx_cos(pair_t a){return pair_make(cos(a.x)*cosh(a.y),-sin(a.x)*sinh(a.y));}
)";

// Each addition has two error-free transforms. Bound all discarded bits
// before deciding whether the host must replay a dot product.
constexpr auto accumulator = R"(
typedef struct { acc_t hi,lo,lost,pad; } partial_t;
FN partial_t zero_acc(){partial_t v={0,0,0,0};return v;}
FN partial_t add_term(partial_t a,acc_t b) {
#ifdef __METAL_VERSION__
    // Possible flush-to-zero in a sum or its residual. A non-finite bound
    // requests replay from the original input bits on the host.
    uint bits=as_type<uint>(b)&0x7fffffffu;
    if(bits && bits<0x0d800000u) a.lost=as_type<float>(0x7f800000u);
#endif
    acc_t s=a.hi+b,v=s-a.hi,t=(a.hi-(s-v))+(b-v);
    acc_t l=a.lo+t,u=l-a.lo;
    a.lost+=fabs((a.lo-(l-u))+(t-u));
    a.hi=s;a.lo=l;
    return a;
}
)";
}  // namespace

std::string program(ApiKind api, const tensor::Program& p, std::span<const Array> arrays, const Shape& shape) {
    using tensor::Operation;
    const auto type = arrays.front().dtype();
    const bool complex = complex_type(type);
    Kernel out(api, type);
    if (api == ApiKind::metal) {
        out << metal_math;
        if (!complex) out << metal_arithmetic;
    }
    if (wide_type(type))
        out << "#define RDX_PI 3.14159265358979323846\n#define RDX_LN2 0.6931471805599453\n#define RDX_LN10 2.302585092994046\n";
    else
        out << "#define RDX_PI 3.14159265358979323846f\n#define RDX_LN2 0.6931471805599453f\n#define RDX_LN10 2.302585092994046f\n";
    out << scale_ops;
    if (complex) out << pair_type << complex_ops << complex_extra;
    else out << real_ops;
    out << "typedef " << (complex ? "pair_t" : "real") << " value_t;\n";
    out.begin();
    for (std::size_t i = 0; i < arrays.size(); ++i) out.arg("const value_t *x"+std::to_string(i));
    out.arg("value_t *result");
    out.body(element_count(shape));
    for (std::size_t j = 0; j < arrays.size(); ++j) {
        const auto& input = arrays[j].shape();
        out << "value_t v" << j << "=x" << j << "[";
        if (input == shape) out << "i";
        else out << index({shape, broadcast_strides({input, contiguous_strides(input)}, shape)}, "i");
        out << "];\n";
    }
    auto next = arrays.size();
    for (auto ins : p.code()) {
        const auto op=ins.op;
        const auto& spec=tensor::info(op);
        const auto x="v"+std::to_string(ins.left), y="v"+std::to_string(ins.right);
        const auto z="v"+std::to_string(ins.third);
        out << "value_t v" << next++ << "=";
        if (spec.rule==tensor::ResultRule::predicate || spec.rule==tensor::ResultRule::logical) {
            if (complex) out << "pair_make(";
            out << "(real)(";
            switch (op) {
                case Operation::isfinite: case Operation::isinf: case Operation::isnan:
                    if (complex)
                        out << spec.name << "(" << x << ".x)" << (op==Operation::isfinite ? "&&" : "||")
                            << spec.name << "(" << x << ".y)";
                    else out << spec.name << "(" << x << ")";
                    break;
                case Operation::signbit: out << "copysign((real)1," << x << ")<0"; break;
                case Operation::equal: case Operation::not_equal:
                    if (op==Operation::not_equal) out << "!";
                    if (complex) out << "(" << x << ".x==" << y << ".x&&" << x << ".y==" << y << ".y)";
                    else out << "(" << x << "==" << y << ")";
                    break;
                case Operation::less: out << x << "<" << y; break;
                case Operation::less_equal: out << x << "<=" << y; break;
                case Operation::greater: out << x << ">" << y; break;
                case Operation::greater_equal: out << x << ">=" << y; break;
                case Operation::logical_and: out << x << "!=0&&" << y << "!=0"; break;
                case Operation::logical_or: out << x << "!=0||" << y << "!=0"; break;
                case Operation::logical_xor: out << "(" << x << "!=0)!=(" << y << "!=0)"; break;
                case Operation::logical_not: out << x << "==0"; break;
                default: throw std::invalid_argument("unknown predicate");
            }
            out << (complex ? "),0)" : ")");
        } else if (op==Operation::where) {
            out << x << (complex ? ".x" : "") << "!=0?" << y << ":" << z;
        } else if (complex) {
            switch (op) {
                case Operation::real: out << "pair_make(" << x << ".x,0)"; break;
                case Operation::imag: out << "pair_make(" << x << ".y,0)"; break;
                case Operation::angle: case Operation::magnitude:
                    out << "pair_make(" << (op==Operation::angle?"atan2":"hypot") << "(" << x
                        << ".y," << x << ".x),0)";
                    break;
                default: {
                    auto name=spec.name;
                    if (op==Operation::subtract) name="sub";
                    if (op==Operation::multiply) name="mul";
                    if (op==Operation::divide) name="div";
                    if (op==Operation::negate) name="neg";
                    out << "cx_" << name << "(" << x;
                    if (spec.arity==2) out << "," << y;
                    out << ")";
                }
            }
        } else if (api==ApiKind::metal && op<=Operation::multiply) {
            out << (op==Operation::multiply ? "rdx_mul(" : "rdx_add(")
                << x << (op==Operation::subtract ? ",-" : ",") << y << ")";
        } else if (op<=Operation::divide) out << x << "+-*/"[static_cast<unsigned>(op)] << y;
        else if (op==Operation::negate) out << "-" << x;
        else if (op==Operation::conj) out << x;
        else if (op==Operation::multiply_add) {
            if (api==ApiKind::metal) out << "rdx_add(rdx_mul(" << x << "," << y << ")," << z << ")";
            else out << "(" << x << "*" << y << ")+" << z;
        } else if (op==Operation::cbrt && api==ApiKind::metal) {
            out << "copysign(pow(fabs(" << x << "),1.0f/3.0f)," << x << ")";
        } else {
            if (op==Operation::log1p || op==Operation::expm1) out << x << "==(real)0?" << x << ":";
            switch (op) {
                case Operation::abs: out << "fabs"; break;
                case Operation::nextafter:
                    out << (api==ApiKind::metal ? "rdx_nextafter" : "nextafter");
                    break;
                case Operation::ieee_remainder:
                    out << (api==ApiKind::metal ? "rdx_ieee_remainder" : "remainder");
                    break;
                case Operation::rint: case Operation::floor_divide: case Operation::remainder:
                case Operation::minimum: case Operation::maximum: case Operation::fmin:
                case Operation::fmax: case Operation::clip: case Operation::sinpi: case Operation::cospi:
                case Operation::fractional: case Operation::integral: case Operation::mantissa:
                case Operation::exponent: case Operation::ldexp: out << "rdx_" << spec.name; break;
                default: out << spec.name;
            }
            out << "(" << x;
            if (spec.arity>=2) out << "," << y;
            if (spec.arity==3) out << "," << z;
            out << ")";
        }
        out << ";\n";
    }
    out << "result[i]=v" << next-1 << ";}";
    return out.finish();
}

std::string reduction(ApiKind api, const ReductionPlan& plan, DType type, unsigned block, std::size_t groups, bool fp64) {
    Kernel out(api,type,fp64);
    out << "#define LANES " << block << "\n#define GROUPS " << groups << "ULL\n#define N "
        << plan.length() << "ULL\n#define CHANNELS " << (complex_type(type) ? 2 : 1) << "\n";
    out << "FN idx_t base(idx_t r){return " << index(plan.outer(),"r") << ";}\n"
        << "FN idx_t offset(idx_t k){return " << index(plan.inner(),"k") << ";}\n" << accumulator;
    out.begin();
    out.arg("const real* x");
    out.arg("partial_t* result");
    out.group_body();
    out << R"(
    SHARED partial_t tile[LANES];
    idx_t g=GROUP,lane=LANE,row=g/GROUPS,start=base(row/CHANNELS)*CHANNELS+row%CHANNELS;
    partial_t a=zero_acc();
    for (idx_t k=(g%GROUPS)*LANES+lane;k<N;k+=LANES*GROUPS)
        a=add_term(a,(acc_t)x[start+offset(k)*CHANNELS]);
    tile[lane]=a;
    SYNC;
    for (unsigned d=LANES/2;d;d>>=1) {
        if (lane<d) {
            partial_t b=tile[lane+d];
            a=add_term(add_term(a,b.hi),b.lo);
            a.lost+=b.lost;
            tile[lane]=a;
        }
        SYNC;
    }
    if (!lane) result[g]=a;
}
)";
    return out.finish();
}

std::string component(ApiKind api, DType type, bool phase, std::size_t count) {
    Kernel out(api,type);
    if (api == ApiKind::metal && !phase) out << metal_math;
    out.begin();
    out.arg("const real* x");
    out.arg("real* y");
    out.body(count);
    out << "y[i]=" << (phase ? "atan2" : "hypot") << "(x[2*i+1],x[2*i]);}";
    return out.finish();
}

namespace {
const char* component_type(DType type) {
    if (type==DType::boolean) return "unsigned char";
    if (type==DType::int32) return "int";
    return wide_type(type) ? "double" : "float";
}
} // namespace

std::string cast(ApiKind api, DType from, DType to, std::size_t count) {
    Kernel out(api,to,wide_type(from));
    out.begin();
    out.arg(std::string("const ")+component_type(from)+"* x");
    out.arg(std::string(component_type(to))+"* y");
    out.body(count);
    const auto x=complex_type(from) ? "x[2*i]" : "x[i]";
    if (to==DType::boolean) {
        out << "y[i]=(" << x << "!=0" << (complex_type(from) ? " || x[2*i+1]!=0" : "") << ");";
    } else if (complex_type(to)) {
        out << "y[2*i]=" << x << ";y[2*i+1]=" << (complex_type(from) ? "x[2*i+1]" : "0") << ";";
    } else if (to==DType::int32) {
        // Exponent outputs are always in range. Make accidental invalid
        // conversions deterministic as well.
        out << "y[i]=(" << x << ">=-2147483648.0f && " << x << "<2147483648.0f)?(int)"
            << x << ":(-2147483647-1);";
    } else out << "y[i]=" << x << ";";
    out << "}";
    return out.finish();
}

std::string copy(ApiKind api, DType type, const Layout& from, std::size_t start,
                 const Layout& to, std::size_t origin) {
    Kernel out(api,type);
    out.begin();
    // Copy storage bits, including signed zeros, subnormals and NaN payloads.
    const unsigned words=complex_type(type) ? 2 : 1;
    const auto word=type==DType::boolean ? "unsigned char" : wide_type(type) ? "idx_t" : "unsigned";
    out.arg(std::string("const ")+word+"* x");
    out.arg(std::string(word)+"* y");
    out.body(element_count(from.shape));
    out << "idx_t src=(" << start << "ULL+" << index(from,"i") << ")*" << words
        << ",dst=(" << origin << "ULL+" << index(to,"i") << ")*" << words << ";\n"
        << "y[dst]=x[src];";
    if (words==2) out << "y[dst+1]=x[src+1];";
    out << "}";
    return out.finish();
}

std::string reduce(ApiKind api, DType type, const ReductionPlan& plan, Reduction op, bool wide) {
    Kernel out(api,type,wide);
    const unsigned channels=complex_type(type) ? 2 : 1;
    out << "#define N " << plan.length() << "ULL\n#define C " << channels << "\n"
        << "FN idx_t offset(idx_t k){return " << (plan.length()?index(plan.inner(),"k"):"0") << ";}\n";
    if (op==Reduction::mean) out << accumulator;
    out.begin();
    out.arg("const real* x");
    out.arg("real* y");
    out.body(plan.rows());
    if (!plan.length()) {
        if (op==Reduction::norm) {out << "y[i]=0;}";return out.finish();}
        out << "for(unsigned c=0;c<C;++c)y[i*C+c]=";
        if (op==Reduction::mean) out << "(real)0/(real)0";
        else if (op==Reduction::product) out << "(real)(c==0)";
        else out << "(real)0";
        out << ";}";
        return out.finish();
    }
    out << "idx_t base=(" << index(plan.outer(),"i") << ")*C;\n";
    if (op==Reduction::product) {
        if (channels==1) out << "real v=1;for(idx_t k=0;k<N;++k)v*=x[base+offset(k)];y[i]=v;";
        else out << R"(
        real r=1,s=0;
        for(idx_t k=0;k<N;++k){
            idx_t j=base+2*offset(k);
            real a=x[j],b=x[j+1],p=r*a-s*b;
            s=r*b+s*a;r=p;
        }
        y[2*i]=r;y[2*i+1]=s;
)";
    } else if (op==Reduction::minimum || op==Reduction::maximum) {
        out << "real v=x[base];for(idx_t k=1;k<N;++k){real a=x[base+offset(k)];"
            << "if(isnan(a)||a" << (op==Reduction::minimum?"<=":">=") << "v)v=a;}y[i]=v;";
    } else if (op==Reduction::norm) {
        out << R"(
        acc_t scale=0,squares=0;
        int has_nan=0;
        for(idx_t k=0;k<N;++k)for(unsigned c=0;c<C;++c){
            acc_t a=fabs((acc_t)x[base+offset(k)*C+c]);
            if(!isfinite(a)){
                if(a>0){y[i]=(real)a;return;}
                has_nan=1;continue;
            }
            if(a==0)continue;
            if(a>scale){acc_t r=scale/a;squares=1+squares*r*r;scale=a;}
            else {acc_t r=a/scale;squares+=r*r;}
        }
        y[i]=has_nan?(real)0/(real)0:(real)(scale*sqrt(squares));
)";
    } else {
        out << R"(
        for(unsigned c=0;c<C;++c) {
            partial_t a=zero_acc();
            for(idx_t k=0;k<N;++k)a=add_term(a,(acc_t)x[base+offset(k)*C+c]);
            acc_t divisor=(acc_t)N;
            if(!isfinite(a.hi)||!isfinite(a.lo)){
                // Scale only on overflow. Preserve the sign of infinities and
                // distinguish a mixed infinity group from finite overflow.
                int pos=0,neg=0,invalid=0;
                acc_t factor=1;
                while(factor<divisor)factor*=2;
                a=zero_acc();
                for(idx_t k=0;k<N;++k){
                    acc_t v=x[base+offset(k)*C+c];
                    if(!isfinite(v)){pos|=v>0;neg|=v<0;invalid|=v!=v;}
                    else a=add_term(a,v/factor);
                }
                divisor/=factor;
                if(pos||neg||invalid){
                    y[i*C+c]=invalid||(pos&&neg)?(real)0/(real)0:(pos?(real)1:(real)-1)/(real)0;
                    continue;
                }
            }
            y[i*C+c]=(real)((a.hi+a.lo)/divisor);
        }
)";
    }
    out << "}";
    return out.finish();
}

namespace {

void values(Kernel& out, DType type) {
    if (complex_type(type)) out << pair_type;
    out << "typedef " << (complex_type(type) ? "pair_t" : "real") << " value_t;\n";
}

void rounding(Kernel& out, DType type) {
    // Use the actual smaller adjacent gap, including at binade boundaries.
    // Device-specific bit casts avoid depending on nextafter in OCML.
    const bool wide = wide_type(type);
    out << "FN real previous(real x){return ";
    switch (out.kind) {
    case ApiKind::cuda:
        out << (wide ? "__longlong_as_double(__double_as_longlong(x)-1)" : "__uint_as_float(__float_as_uint(x)-1u)");
        break;
    case ApiKind::hip:
        out << "__builtin_bit_cast(real,__builtin_bit_cast(" << (wide ? "idx_t" : "unsigned") << ",x)-1u)";
        break;
    case ApiKind::metal:
        out << "as_type<float>(as_type<uint>(x)-1u)";
        break;
    case ApiKind::opencl:
        out << (wide ? "as_double(as_ulong(x)-1UL)" : "as_float(as_uint(x)-1u)");
        break;
    }
    out << R"(;}
FN int retry(partial_t a,real rounded) {
    acc_t s=a.hi+a.lo,v=s-a.hi,t=(a.hi-(s-v))+(a.lo-v);
    if(a.pad!=0 || !isfinite(rounded) || !isfinite(a.lost))return 1;
    if(a.lost==0 && t==0)return 0;
    if(rounded==0)return 1;
    real mag=fabs(rounded);
    acc_t radius=((acc_t)mag-(acc_t)previous(mag))*(acc_t)0.5f;
    acc_t distance=fabs(s-(acc_t)rounded)+fabs(t)+(acc_t)4*a.lost;
    return !(distance<radius);
}
)";
}

void product_ops(Kernel& out, const Product& p, bool screen) {
    out << accumulator << R"(
FN partial_t product(partial_t a, acc_t x, acc_t y) {
)";
    if (screen && p.type == DType::float32) {
        // A binary32 product fits exactly in binary64, even for subnormals.
        // For k <= 2^40, gamma_k/(1-gamma_k) < 4*k*2^-53. The factor four
        // is applied once by retry. The bound also covers the absolute sum.
        out << R"(
    a.hi=fma(x,y,a.hi);
    a.lost=fma(fabs(x),fabs(y),a.lost);
)";
    } else if (screen) {
        // TwoSum and the explicit FMA give the exact residuals t and r.
        // Only the sum of these corrections is approximate. Bound it using
        // their absolute sum and the k+1 roundings on the longest path.
        out << R"(
    acc_t p=x*y,r=fma(x,y,-p);
    acc_t s=a.hi+p,v=s-a.hi,t=(a.hi-(s-v))+(p-v);
    if(x!=0 && y!=0 && fabs(p)<0x1p-969)a.pad=1;
    a.hi=s;
    a.lo+=t+r;
    a.lost+=fabs(t)+fabs(r);
)";
    } else {
        out << "    acc_t p=x*y;\n    a=add_term(a,p);\n";
        if (wide_type(p.type) || !p.fp64) {
            if (out.kind == ApiKind::metal) {
                out << R"(
    uint ax=as_type<uint>(x)&0x7fffffffu, ay=as_type<uint>(y)&0x7fffffffu;
    if(ax && ay && (ax<0x800000u || ay<0x800000u || fabs(p)<0x1p-102f)) a.pad=1;
)";
            } else {
                out << "    if(x!=0 && y!=0 && fabs(p)<" << (p.fp64 ? "0x1p-969" : "0x1p-102f") << ")a.pad=1;\n";
            }
            out << R"(
    acc_t t=fma(x,y,-p),l=a.lo+t,u=l-a.lo;
    a.lost+=fabs((a.lo-(l-u))+(t-u));
    a.lo=l;
)";
        }
    }
    out << "    return a;\n}\n";
    if (complex_type(p.type)) {
        out << R"(
typedef struct { partial_t x,y; } total_t;
FN total_t init_total(){total_t a={zero_acc(),zero_acc()};return a;}
FN total_t step_product(total_t a,pair_t u,pair_t v) {
    a.x=product(product(a.x,u.x,v.x),-u.y,v.y);
    a.y=product(product(a.y,u.x,v.y),u.y,v.x);
    return a;
}
)";
    } else {
        out << "#define total_t partial_t\n#define init_total zero_acc\n#define step_product product\n";
    }
}

void store_result(Kernel& out, const Product& p, bool screen) {
    const auto space = out.kind == ApiKind::metal ? "device " : out.kind == ApiKind::opencl ? "__global " : "";
    const auto counter = out.kind == ApiKind::metal ? "atomic_uint" : "unsigned";
    out << "FN void save(total_t a,idx_t i," << space << "value_t* c," << space << "unsigned* ids,"
        << space << counter << "* pending){\n";
    if (screen) out << R"(
    if(a.lost!=0) {
        a.lost*=((acc_t)(K+1)*0x1p-53);
        if(a.lost<0x1p-1022)a.lost=0x1p-1022;
    }
)";
    if (complex_type(p.type)) out << R"(
    pair_t z=pair_make((real)(a.x.hi+a.x.lo),(real)(a.y.hi+a.y.lo));
    c[i]=z;
    int bad=retry(a.x,z.x)||retry(a.y,z.y);
)";
    else out << R"(
    real z=(real)(a.hi+a.lo);
    c[i]=z;
    int bad=retry(a,z);
)";
    out << "    if(bad)ids[TICKET(pending)]=(unsigned)i;\n}\n";
}

void tiled(Kernel& out, const Product& p) {
    // Cooperatively load both operands. All threads participate in both
    // barriers, even on edge tiles. Real kernels reuse each load in a 2x2
    // register tile, complex kernels devote the registers to two channels.
    out << "#define TM " << p.rows() << "\n#define TN " << p.cols() << "\n";
    out << R"(
    SHARED value_t left[TM][16], right[16][TN];
    idx_t tiles=(N+TN-1)/TN;
    idx_t r=(GROUP/tiles)*TM, c=(GROUP%tiles)*TN;
    unsigned lane=LANE, y=lane/16, x=lane%16;
    total_t s00=init_total();
)";
    const bool multi = !complex_type(p.type);
    if (multi) out << "    total_t s01=init_total(),s10=init_total(),s11=init_total();\n";
    out << "    value_t zero=" << (multi ? "(real)0" : "pair_make(0,0)") << ";\n";
    out << R"(
    for(idx_t base=0;base<K;base+=16){
        for(unsigned t=lane;t<TM*16;t+=128){
            idx_t row=r+t/16, k=base+t%16;
            left[t/16][t%16]=(row<M && k<K)?a[row*K+k]:zero;
        }
        for(unsigned t=lane;t<16*TN;t+=128){
            idx_t k=base+t/TN, col=c+t%TN;
            right[t/TN][t%TN]=(col<N && k<K)?b[k*N+col]:zero;
        }
        SYNC;
        for(unsigned j=0;j<16;j++){
            value_t u=left[y][j],v=right[j][x];
            s00=step_product(s00,u,v);
)";
    if (multi) out << R"(
            value_t w=left[y+8][j],z=right[j][x+16];
            s01=step_product(s01,u,z);
            s10=step_product(s10,w,v);
            s11=step_product(s11,w,z);
)";
    out << R"(
        }
        SYNC;
    }
    r+=y;c+=x;
    if(r<M && c<N)save(s00,r*N+c,dst,ids,pending);
)";
    if (multi) out << R"(
    if(r<M && c+16<N)save(s01,r*N+c+16,dst,ids,pending);
    if(r+8<M && c<N)save(s10,(r+8)*N+c,dst,ids,pending);
    if(r+8<M && c+16<N)save(s11,(r+8)*N+c+16,dst,ids,pending);
)";
}

void parallel_inner(Kernel& out, const Product& p, Pass pass, std::size_t groups) {
    const bool complex = complex_type(p.type);
    out << "    idx_t lane=LANE, g=GROUP;\n";
    if (pass == Pass::dot) out << "    idx_t i=0;\n";
    else if (pass == Pass::refine) out << "    idx_t i=retry_ids[g];\n";
    else out << "    idx_t i=g;\n";
    out << "    idx_t row=i/N,col=i%N;\n    SHARED total_t tile[128];\n    total_t s=init_total();\n"
        << "    for(idx_t j=" << (pass==Pass::dot ? "g*128+" : "") << "lane;j<K;j+=" << groups*128 << "ULL)\n"
        << "        s=step_product(s,a[row*K+j],b[j*N+col]);\n";
    out << R"(
    tile[lane]=s;
    SYNC;
    for(unsigned jump=64;jump;jump>>=1){
        if(lane<jump){
            total_t other=tile[lane+jump];
)";
    if (complex) out << "            s.x=merge_acc(s.x,other.x);s.y=merge_acc(s.y,other.y);\n";
    else out << "            s=merge_acc(s,other);\n";
    out << R"(
            tile[lane]=s;
        }
        SYNC;
    }
    if(!lane) )";
    out << (pass == Pass::dot ? "parts[g]=s;\n" : "save(s,i,dst,ids,pending);\n");
}

}  // namespace

std::string product(ApiKind api, const Product& p, Pass pass, std::size_t groups) {
    Kernel out(api,p.type,p.fp64);
    values(out,p.type);
    out << "#define M " << p.m << "ULL\n#define K " << p.k << "ULL\n#define N " << p.n << "ULL\n";
    const bool screen = pass == Pass::tiled && p.screen();
    product_ops(out,p,screen);
    if (pass != Pass::dot) {
        rounding(out,p.type);
        store_result(out,p,screen);
    }
    if (pass != Pass::tiled) out << R"(
FN partial_t merge_acc(partial_t a,partial_t b) {
    a=add_term(add_term(a,b.hi),b.lo);
    a.lost+=b.lost;
    a.pad+=b.pad;
    return a;
}
)";
    out.begin();
    out.arg("const value_t* a");
    out.arg("const value_t* b");
    if (pass == Pass::dot) out.arg("total_t* parts");
    else {
        out.arg("value_t* dst");
        out.arg("unsigned* ids");
        out.arg(api==ApiKind::metal ? "atomic_uint* pending" : "unsigned* pending");
        if (pass == Pass::refine) out.arg("const unsigned* retry_ids");
    }
    out.group_body();
    if (pass == Pass::tiled) tiled(out,p);
    else parallel_inner(out,p,pass,groups);
    out << "}\n";
    return out.finish();
}

std::string gather(ApiKind api, const Product& p, std::size_t count) {
    Kernel out(api,p.type);
    values(out,p.type);
    out.begin();
    out.arg("const value_t* a");
    out.arg("const value_t* b");
    out.arg("const unsigned* ids");
    out.arg("value_t* pairs");
    out.body(count*p.k);
    out << "idx_t cell=ids[i/" << p.k << "ULL], j=i%" << p.k << "ULL;\n"
        << "pairs[2*i]=a[(cell/" << p.n << "ULL)*" << p.k << "ULL+j];\n"
        << "pairs[2*i+1]=b[j*" << p.n << "ULL+cell%" << p.n << "ULL];}";
    return out.finish();
}

std::string scatter(ApiKind api, DType type, std::size_t count) {
    Kernel out(api,type);
    values(out,type);
    out.begin();
    out.arg("const unsigned* ids");
    out.arg("const value_t* corrected");
    out.arg("value_t* result");
    out.body(count);
    out << "result[ids[i]]=corrected[i];}";
    return out.finish();
}

}  // namespace radix::gpu::source
