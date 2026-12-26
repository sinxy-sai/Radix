#include "driver.hpp"
#include <sstream>

namespace radix::gpu::source {
namespace {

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
#define SET_FLAG(p) atomic_or(p,1u)
)";
            break;
        case ApiKind::cuda:
            *this << R"(
#define FN __device__ inline
#define SHARED __shared__
#define SYNC __syncthreads()
#define LANE threadIdx.x
#define GROUP blockIdx.x
#define SET_FLAG(p) atomicOr(p,1u)
)";
            break;
        case ApiKind::hip:
            *this << R"(
#define FN __attribute__((device)) inline
#define SHARED __attribute__((shared))
#define SYNC __builtin_amdgcn_s_barrier()
#define LANE __builtin_amdgcn_workitem_id_x()
#define GROUP __builtin_amdgcn_workgroup_id_x()
#define SET_FLAG(p) __atomic_fetch_or(p,1u,__ATOMIC_RELAXED)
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
                  << "#define SET_FLAG(p) atomic_store_explicit(p,1u,memory_order_relaxed)\n";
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
        if (!complex && ins.op <= Operation::divide) out << "v" << ins.left << "+-*/"[op] << "v" << ins.right;
        else if (!complex && ins.op == Operation::negate) out << "-v" << ins.left;
        else if (!complex && ins.op == Operation::conj) out << "v" << ins.left;
        else {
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
    if (api == ApiKind::metal)
        out << ",uint tg [[threadgroup_position_in_grid]],uint lid [[thread_index_in_threadgroup]]";
    out << R"(){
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

std::string matmul(ApiKind api, DType type, std::size_t m, std::size_t k, std::size_t n, bool fp64) {
    Kernel out(api,type,fp64);
    const bool complex = complex_type(type);
    if (complex) out << pair_type;
    out << "typedef " << (complex ? "pair_t" : "real") << " value_t;\n";
    out << accumulator << R"(
FN partial_t product(partial_t a, acc_t x, acc_t y) {
    acc_t p=x*y;
    a=add_term(a,p);
)";
    if (wide_type(type) || !fp64) {
        out << "if(x!=0 && y!=0 && fabs(p)<" << (fp64 ? "0x1p-969" : "0x1p-102f") << ")a.pad=1;\n"
            << "a=add_term(a,fma(x,y,-p));\n";
    }
    out << R"(
    return a;
}
FN int retry(partial_t a,real rounded) {
    acc_t s=a.hi+a.lo,v=s-a.hi,t=(a.hi-(s-v))+(a.lo-v);
    if(a.pad!=0 || !isfinite(rounded) || !isfinite(a.lost))return 1;
    if(a.lost==0 && t==0 && s==(acc_t)rounded)return 0;
    acc_t distance=fabs(s-(acc_t)rounded)+fabs(t)+(acc_t)4*a.lost;
)";
    // |x| * epsilon / 4 is no larger than half the narrower neighboring gap.
    out << "return !(distance<fabs((acc_t)rounded)*" << (wide_type(type) ? "0x1p-54" : "0x1p-25f")
        << ");}\n#define K " << k << "ULL\n#define N " << n << "ULL\n";
    out.begin();
    out.arg("const value_t* a");
    out.arg("const value_t* b");
    out.arg("value_t* c");
    out.arg("unsigned* flags");
    out.arg(api==ApiKind::metal ? "atomic_uint* pending" : "unsigned* pending");
    out.body(m*n);
    out << "idx_t row=i/N,col=i%N;partial_t x=zero_acc();\n";
    if (complex) out << R"(
    partial_t y=zero_acc();
    for(idx_t j=0;j<K;j++){
        pair_t u=a[row*K+j],v=b[j*N+col];
        x=product(product(x,u.x,v.x),-u.y,v.y);
        y=product(product(y,u.x,v.y),u.y,v.x);
    }
    pair_t z=pair_make((real)(x.hi+x.lo),(real)(y.hi+y.lo));
    c[i]=z;
    unsigned bad=retry(x,z.x)||retry(y,z.y);
)";
    else out << R"(
    for(idx_t j=0;j<K;j++)x=product(x,a[row*K+j],b[j*N+col]);
    real z=(real)(x.hi+x.lo);
    c[i]=z;
    unsigned bad=retry(x,z);
)";
    out << "flags[i]=bad;if(bad){SET_FLAG(pending);}}";
    return out.finish();
}

}  // namespace radix::gpu::source
