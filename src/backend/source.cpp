#include "driver.hpp"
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

// Some Metal devices flush subnormals even with fast math disabled. For a
// tiny input or result, form the exact 48-bit product and round once to
// binary32, including the transition to the smallest normal.
constexpr auto metal_arithmetic = R"(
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
)";
            // Driver COMGR supplies OCML. No HIP SDK headers are needed.
            for (auto name : {"sqrt","sin","cos","exp","log","cosh","sinh","fabs","exp2","log2",
                              "expm1","log1p","log10","tan","asin","acos","atan","hypot","atan2",
                              "copysign","pow","fma"}) {
                const auto op = std::string_view(name);
                const bool multi_arg = op=="hypot" || op=="atan2" || op=="pow" || op=="copysign" || op=="fma";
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
    if(s==(real)0)return pair_make(a.x/b.x,a.y/b.x);
    real u=b.x/s,v=b.y/s,d=u*u+v*v;
    return pair_make(((a.x/s)*u+(a.y/s)*v)/d,((a.y/s)*u-(a.x/s)*v)/d);
}
FN pair_t cx_neg(pair_t a){return pair_make(-a.x,-a.y);}
FN pair_t cx_conj(pair_t a){return pair_make(a.x,-a.y);}
FN pair_t cx_exp(pair_t a){
    real e=exp(a.x);return pair_make(e*cos(a.y),a.y==(real)0?a.y:e*sin(a.y));
}
FN pair_t cx_log(pair_t a){
    real x=fabs(a.x),y=fabs(a.y),s=x>y?x:y;
    real r=(x>y?y:x)/s;
    return pair_make(s==(real)0?log(s):log(s)+(real)0.5f*log1p(r*r),atan2(a.y,a.x));
}
FN pair_t cx_sqrt(pair_t a){
    real x=fabs(a.x),y=fabs(a.y),s=x>y?x:y;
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
    if (complex) out << pair_type << complex_ops;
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
    constexpr const char* cx_names[]{"add","sub","mul","div","neg","sqrt","exp","log","sin","cos","conj"};
    for (auto ins : p.code()) {
        if (complex && ins.op > Operation::conj) throw std::invalid_argument("unsupported complex operation");
        out << "value_t v" << next++ << "=";
        const auto op = static_cast<unsigned>(ins.op);
        if (!complex && api == ApiKind::metal && ins.op <= Operation::multiply) {
            out << (ins.op == Operation::multiply ? "rdx_mul(" : "rdx_add(")
                << "v" << ins.left << (ins.op == Operation::subtract ? ",-v" : ",v") << ins.right << ")";
        }
        else if (!complex && ins.op <= Operation::divide) out << "v" << ins.left << "+-*/"[op] << "v" << ins.right;
        else if (!complex && ins.op == Operation::negate) out << "-v" << ins.left;
        else if (!complex && ins.op == Operation::conj) out << "v" << ins.left;
        else {
            // Some device libraries return +0 for a negative zero argument.
            if (!complex && (ins.op == Operation::log1p || ins.op == Operation::expm1))
                out << "v" << ins.left << "==(real)0?v" << ins.left << ":";
            if (complex) out << "cx_" << cx_names[op];
            else out << tensor::operation_names[op];
            out << "(v" << ins.left;
            if (tensor::binary(ins.op)) out << ",v" << ins.right;
            out << ')';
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

std::string cast(ApiKind api, DType from, DType to, std::size_t count) {
    Kernel out(api,to);
    out.begin();
    out.arg(wide_type(from) ? "const double* x" : "const float* x");
    out.arg("real* y");
    out.body(count);
    if (complex_type(from)) out << "y[2*i]=x[2*i]; y[2*i+1]=x[2*i+1];";
    else if (complex_type(to)) out << "y[2*i]=x[i]; y[2*i+1]=(real)0;";
    else out << "y[i]=x[i];";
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
