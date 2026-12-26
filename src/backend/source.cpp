#include "dialect.hpp"
#include "math_source.hpp"
#include <sstream>

namespace radix::gpu::source {
namespace {

struct Kernel : std::ostringstream {
    const Dialect& lang;
    unsigned params{};
    std::vector<std::uint32_t> words;

    // Use two explicitly sized words on all backends. Negative strides
    // wrap in unsigned index arithmetic after view bounds are checked.
    std::string param(std::uint64_t value) {
        const auto at = words.size();
        words.push_back(static_cast<std::uint32_t>(value));
        words.push_back(static_cast<std::uint32_t>(value>>32));
        return "RDX_PARAM("+std::to_string(at)+")";
    }

    std::string index(const Layout& layout, std::string variable) {
        std::string expr = "((idx_t)0";
        std::size_t divisor = 1;
        for (auto i=layout.shape.size(); i--;) {
            const auto div = param(divisor);
            const auto dim = param(layout.shape[i]);
            const auto step = param(layout.strides[i]);
            expr += "+((("+variable+")/"+div+")%"+dim+")*"+step;
            divisor *= layout.shape[i];
        }
        return expr+")";
    }
    Kernel(ApiKind api, DType type, bool wide = false) : lang(dialect(api)) {
        imbue(std::locale::classic());
        lang.preamble(*this, wide || wide_type(type));
        *this << "typedef " << (wide_type(type) ? "double" : "float") << " real;\n"
              << "typedef " << (wide ? "double" : "float") << " acc_t;\n"
              << "typedef " << lang.index_type << " idx_t;\n"
              << "#define RDX_PARAM(j) (((idx_t)rdx_meta[(j)+1]<<32)|(idx_t)rdx_meta[j])\n";
    }

    KernelCode finish() {
        auto src = str();
        // Match the literal width to idx_t. Both OpenCL C and Metal use
        // ulong for 64-bit indices, including wrapped negative strides.
        if (std::string_view(lang.index_type) == "ulong")
            for (auto i = src.find("ULL"); i != std::string::npos; i = src.find("ULL",i+2)) src.erase(i+2,1);
        return {std::move(src),std::move(words)};
    }

    void begin() {
        *this << lang.entry << "void run(";
        arg("const unsigned* rdx_meta");
    }

    void arg(const std::string& declaration) {
        if (params) *this << ',';
        *this << lang.space << declaration;
        if (lang.buffer_attributes) {
            if (params >= 31) throw ShapeError("Metal buffer limit exceeded");
            *this << " [[buffer(" << params << ")]]";
        }
        ++params;
    }

    void group_body() { *this << lang.group << "){\n"; }

    void body(std::size_t count) {
        if (lang.buffer_attributes && count > 0xffffffffULL) throw ShapeError("Metal grid limit exceeded");
        *this << lang.index;
        *this << "if(i>=" << param(count) << ") return;\n";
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

namespace {
const char* reg_type(DType t) {
    if (t==DType::boolean) return "unsigned char";
    if (t==DType::int32) return "int";
    return complex_type(t) ? "pair_t" : "real";
}

void convert_register(Kernel& out, const std::string& value, DType from, DType to) {
    auto x = value + (complex_type(from) ? ".x" : "");
    if (from==DType::boolean) x="("+value+"!=0)";
    if (from==to) out << value;
    else if (to==DType::boolean)
        out << "(" << x << "!=0" << (complex_type(from) ? "||"+value+".y!=0" : "") << ")";
    else if (complex_type(to)) out << "pair_make((real)" << x << ",(real)0)";
    else if (to==DType::int32 && from!=DType::boolean)
        out << "(" << x << ">=-2147483648.0f && " << x << "<2147483648.0f)?(int)" << x << ":(-2147483647-1)";
    else out << "(" << reg_type(to) << ")" << x;
}

std::string address(Kernel& out, const View& view) {
    auto start=out.param(view.origin());
    return start+"+"+out.index(view.layout(),"i");
}
}  // namespace

KernelCode program(ApiKind api, const tensor::TypedProgram& p,
                    std::span<const View> arrays, std::span<const View> outputs) {
    using tensor::Operation;
    const auto& shape = outputs.front().shape();
    bool wide=false, single=false, pairs=false, reals=false;
    for (auto type : p.types()) {
        wide |= wide_type(type);
        single |= type==DType::float32 || type==DType::complex64;
        pairs |= complex_type(type);
        reals |= type==DType::float32 || type==DType::float64;
    }
    if (wide && single) throw ShapeError("split the kernel at a component precision change");
    Kernel out(api, wide ? DType::float64 : DType::float32);
    out << out.lang.math;
    if (reals) out << out.lang.arithmetic;
    if (wide)
        out << "#define RDX_PI 3.14159265358979323846\n#define RDX_LN2 0.6931471805599453\n#define RDX_LN10 2.302585092994046\n";
    else
        out << "#define RDX_PI 3.14159265358979323846f\n#define RDX_LN2 0.6931471805599453f\n#define RDX_LN10 2.302585092994046f\n";
    out << scale_ops;
    if (pairs) out << pair_type << complex_ops << complex_extra;
    if (reals) out << real_ops;
    out.begin();
    for (std::size_t i=0; i<arrays.size(); ++i)
        out.arg(std::string("const ")+reg_type(arrays[i].dtype())+" *x"+std::to_string(i));
    for (std::size_t i=0; i<outputs.size(); ++i)
        out.arg(std::string(reg_type(outputs[i].dtype()))+" *dst"+std::to_string(i));
    out.body(element_count(shape));
    for (std::size_t j=0; j<arrays.size(); ++j)
        out << reg_type(arrays[j].dtype()) << " v" << j << "=x" << j << "[" << address(out,arrays[j]) << "];\n";
    auto next = arrays.size();
    for (const auto& step : p.code()) {
        const auto& ins=step.instruction;
        const auto compute=step.compute;
        const auto op=ins.op;
        const bool complex=complex_type(compute);
        const auto x="v"+std::to_string(ins.left), y="v"+std::to_string(ins.right);
        const auto z="v"+std::to_string(ins.third);
        out << reg_type(p.types()[next]) << " v" << next << "=";
        ++next;
        if (tensor::conversion(op)) {
            if (op==Operation::scale_exponent) out << "rdx_scale_exponent(" << x << ")";
            else convert_register(out,x,p.types()[ins.left],compute);
            out << ";\n";
            continue;
        }
        const auto& spec=tensor::info(op);
        if (spec.rule==tensor::ResultRule::predicate || spec.rule==tensor::ResultRule::logical) {
            out << "(";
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
            out << ")";
        } else if (op==Operation::where) {
            out << x << "!=0?" << y << ":" << z;
        } else if (complex) {
            switch (op) {
                case Operation::real: out << x << ".x"; break;
                case Operation::imag: out << x << ".y"; break;
                case Operation::angle: case Operation::magnitude:
                    out << (op==Operation::angle?"atan2":"hypot") << "(" << x << ".y," << x << ".x)";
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
        } else if (out.lang.special && out.lang.special(out,op,x,y,z)) {
            // The dialect emitted a replacement for the entire expression.
        } else if (op<=Operation::divide) out << x << "+-*/"[static_cast<unsigned>(op)] << y;
        else if (op==Operation::negate) out << "-" << x;
        else if (op==Operation::conj) out << x;
        else if (op==Operation::multiply_add) out << "(" << x << "*" << y << ")+" << z;
        else {
            if (op==Operation::log1p || op==Operation::expm1) out << x << "==(real)0?" << x << ":";
            if (spec.real_symbol.empty()) throw std::invalid_argument("missing real lowering");
            out << spec.real_symbol << "(" << x;
            if (spec.arity>=2) out << "," << y;
            if (spec.arity==3) out << "," << z;
            out << ")";
        }
        out << ";\n";
    }
    for (std::size_t i=0; i<outputs.size(); ++i)
        out << "dst" << i << "[" << address(out,outputs[i]) << "]=v" << p.outputs()[i] << ";\n";
    out << "}";
    return out.finish();
}

KernelCode mask(ApiKind api, const ReductionPlan& plan, std::size_t origin, bool every) {
    Kernel out(api,DType::boolean);
    out.begin();
    out.arg("const unsigned char* x");
    out.arg("unsigned char* dst");
    out.body(plan.rows());
    out << "unsigned char v=" << (every ? 1 : 0) << ";\n";
    if (plan.length())
        out << "idx_t base=" << out.param(origin) << "+" << out.index(plan.outer(),"i") << ";\n"
            << "for(idx_t k=0;k<" << out.param(plan.length()) << ";++k)v" << (every ? "&=" : "|=")
            << "(x[base+" << out.index(plan.inner(),"k") << "]!=0);\n";
    out << "dst[i]=v;}";
    return out.finish();
}

// Read only one bounded logical page. Use integer words to preserve
// subnormals, signed zeros and all NaN bits across a host review.
KernelCode window(ApiKind api, DType type, const Layout& layout, std::size_t origin,
                  std::size_t start, std::size_t count, unsigned component, unsigned channels) {
    Kernel out(api,type);
    out.begin();
    out.arg("const unsigned* x");
    out.arg("unsigned* dst");
    out.body(count);
    const unsigned words=wide_type(type) ? 2u : 1u;
    out << "idx_t j=i+" << out.param(start) << ",pos=((" << out.param(origin) << "+"
        << out.index(layout,"j") << ")*" << (complex_type(type)?2:1) << "+" << out.param(component)
        << ")*" << words << ",base=i*" << channels*words << ";\n";
    for (unsigned w=0; w<channels*words; ++w)
        out << "dst[base+" << w << "]=x[pos+" << w << "];";
    out << "}";
    return out.finish();
}

// The list of uncertain components is data, not part of the program text.
// Decode explicit low/high words to avoid backend-dependent index storage.
KernelCode gather_terms(ApiKind api, const ReductionPlan& plan, const View& src, std::size_t count) {
    Kernel out(api,src.dtype());
    out << "#define N " << out.param(plan.length()) << "\n#define C " << (complex_type(src.dtype()) ? 2 : 1) << "\n";
    out.begin();
    out.arg("const real* x");
    out.arg("const unsigned* ids");
    out.arg("real* terms");
    out.body(count);
    out << "idx_t j=i/N,k=i%N,r=((idx_t)ids[2*j+1]<<32)|ids[2*j];\n"
        << "idx_t row=r/C, pos=" << out.param(src.origin()) << "+" << out.index(plan.outer(),"row")
        << "+" << out.index(plan.inner(),"k") << ";\n"
        << "terms[i]=x[pos*C+r%C];}";
    return out.finish();
}

KernelCode reduction(ApiKind api, const ReductionPlan& plan, DType type, unsigned block, std::size_t groups, bool fp64, std::size_t origin, std::size_t first) {
    Kernel out(api,type,fp64);
    out << "#define FIRST_COMPONENT " << out.param(first) << "\n";
    out << "#define LANES " << block << "\n#define GROUPS " << out.param(groups) << "\n#define N "
        << out.param(plan.length()) << "\n#define CHANNELS " << (complex_type(type) ? 2 : 1) << "\n";
    out << "#define base(r) (" << out.param(origin) << "+" << out.index(plan.outer(),"r") << ")\n"
        << "#define offset(k) (" << out.index(plan.inner(),"k") << ")\n" << accumulator;
    out.begin();
    out.arg("const real* x");
    out.arg("partial_t* result");
    out.group_body();
    out << R"(
    SHARED partial_t tile[LANES];
    idx_t g=GROUP,lane=LANE,row=FIRST_COMPONENT+g/GROUPS,start=base(row/CHANNELS)*CHANNELS+row%CHANNELS;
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

namespace {
const char* component_type(DType type) {
    if (type==DType::boolean) return "unsigned char";
    if (type==DType::int32) return "int";
    return wide_type(type) ? "double" : "float";
}
} // namespace

KernelCode cast(ApiKind api, const View& src, DType to) {
    const auto from=src.dtype();
    Kernel out(api,to,wide_type(from));
    out.begin();
    out.arg(std::string("const ")+component_type(from)+"* x");
    out.arg(std::string(component_type(to))+"* y");
    out.body(element_count(src.shape()));
    out << "idx_t j=" << address(out,src) << ";";
    const auto x=complex_type(from) ? "x[2*j]" : "x[j]";
    if (to==DType::boolean) {
        out << "y[i]=(" << x << "!=0" << (complex_type(from) ? " || x[2*j+1]!=0" : "") << ");";
    } else if (complex_type(to)) {
        out << "y[2*i]=" << x << ";y[2*i+1]=" << (complex_type(from) ? "x[2*j+1]" : "0") << ";";
    } else if (to==DType::int32) {
        // Exponent outputs are always in range. Make accidental invalid
        // conversions deterministic as well.
        out << "y[i]=(" << x << ">=-2147483648.0f && " << x << "<2147483648.0f)?(int)"
            << x << ":(-2147483647-1);";
    } else out << "y[i]=" << x << ";";
    out << "}";
    return out.finish();
}

KernelCode copy(ApiKind api, DType type, const Layout& from, std::size_t start,
                 const Layout& to, std::size_t origin) {
    Kernel out(api,type);
    out.begin();
    // Copy storage bits, including signed zeros, subnormals and NaN payloads.
    // Address arithmetic and the physical word size are independent. In
    // particular OpenCL does not promise that long long is a 64-bit word.
    const unsigned words=type==DType::boolean ? 1u : static_cast<unsigned>(width(type)/4);
    const auto word=type==DType::boolean ? "unsigned char" : "unsigned";
    out.arg(std::string("const ")+word+"* x");
    out.arg(std::string(word)+"* y");
    out.body(element_count(from.shape));
    out << "idx_t src=(" << out.param(start) << "+" << out.index(from,"i") << ")*" << words
        << ",dst=(" << out.param(origin) << "+" << out.index(to,"i") << ")*" << words << ";\n"
        << "y[dst]=x[src];";
    for (unsigned j=1; j<words; ++j) out << "y[dst+" << j << "]=x[src+" << j << "];";
    out << "}";
    return out.finish();
}

KernelCode reduce(ApiKind api, DType type, const ReductionPlan& plan, Reduction op, bool wide, std::size_t origin) {
    Kernel out(api,type,wide);
    const unsigned channels=complex_type(type) ? 2 : 1;
    out << "#define N " << out.param(plan.length()) << "\n#define C " << channels << "\n"
        << "#define offset(k) (" << (plan.length()?out.index(plan.inner(),"k"):"0") << ")\n";
    if (op==Reduction::mean) out << accumulator;
    if (op==Reduction::norm && out.lang.norm_body && plan.length())
        out << out.lang.arithmetic << accumulator;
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
    out << "idx_t base=(" << out.param(origin) << "+" << out.index(plan.outer(),"i") << ")*C;\n";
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
    } else if (op==Reduction::norm && out.lang.norm_body) {
        out << out.lang.norm_body;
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
    out << (wide ? out.lang.previous64 : out.lang.previous32);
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

// Map flat logical indices in all passes, including exception repair.
// Parenthesize the macro argument before decomposing a composite index.
void mappings(Kernel& out, const Product& p) {
    auto emit = [&](const char* name, const Operand& v) {
        out << "#define " << name << "(j) (" << out.param(v.origin) << "+"
            << out.index(v.layout,"(j)") << ")\n";
    };
    emit("RDX_A",p.left);
    emit("RDX_B",p.right);
    emit("RDX_C",p.output);
    if (p.conjugate && complex_type(p.type))
        out << "FN value_t rdx_left(value_t u){return pair_make(u.x,-u.y);}\n";
    else out << "#define rdx_left(u) (u)\n";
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
            if (out.lang.product_guard) out << out.lang.product_guard;
            else {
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
    const auto space = out.lang.space;
    const auto counter = out.lang.counter;
    out << "FN void save(" << space << "const unsigned* rdx_meta,total_t a,idx_t i," << space << "value_t* c," << space << "unsigned* ids,"
        << space << counter << "* pending){\n";
    if (screen) out << R"(
    if(a.lost!=0) {
        a.lost*=((acc_t)(K+1)*0x1p-53);
        if(a.lost<0x1p-1022)a.lost=0x1p-1022;
    }
)";
    if (complex_type(p.type)) out << R"(
    pair_t z=pair_make((real)(a.x.hi+a.x.lo),(real)(a.y.hi+a.y.lo));
    c[RDX_C(i)]=z;
    int bad=retry(a.x,z.x)||retry(a.y,z.y);
)";
    else out << R"(
    real z=(real)(a.hi+a.lo);
    c[RDX_C(i)]=z;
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
            left[t/16][t%16]=(row<M && k<K)?a[RDX_A(row*K+k)]:zero;
        }
        for(unsigned t=lane;t<16*TN;t+=128){
            idx_t k=base+t/TN, col=c+t%TN;
            right[t/TN][t%TN]=(col<N && k<K)?b[RDX_B(k*N+col)]:zero;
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
    if(r<M && c<N)save(rdx_meta,s00,r*N+c,dst,ids,pending);
)";
    if (multi) out << R"(
    if(r<M && c+16<N)save(rdx_meta,s01,r*N+c+16,dst,ids,pending);
    if(r+8<M && c<N)save(rdx_meta,s10,(r+8)*N+c,dst,ids,pending);
    if(r+8<M && c+16<N)save(rdx_meta,s11,(r+8)*N+c+16,dst,ids,pending);
)";
}

void parallel_inner(Kernel& out, const Product& p, Pass pass, std::size_t groups) {
    const bool complex = complex_type(p.type);
    out << "    idx_t lane=LANE, g=GROUP;\n";
    if (pass == Pass::dot) out << "    idx_t i=0;\n";
    else if (pass == Pass::refine) out << "    idx_t i=retry_ids[g];\n";
    else out << "    idx_t i=g;\n";
    out << "    idx_t row=i/N,col=i%N;\n    SHARED total_t tile[128];\n    total_t s=init_total();\n"
        << "    for(idx_t j=" << (pass==Pass::dot ? "g*128+" : "") << "lane;j<K;j+=" << out.param(groups*128) << ")\n"
        << "        s=step_product(s,rdx_left(a[RDX_A(row*K+j)]),b[RDX_B(j*N+col)]);\n";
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
    out << (pass == Pass::dot ? "parts[g]=s;\n" : "save(rdx_meta,s,i,dst,ids,pending);\n");
}

}  // namespace

KernelCode product(ApiKind api, const Product& p, Pass pass, std::size_t groups) {
    Kernel out(api,p.type,p.fp64);
    values(out,p.type);
    mappings(out,p);
    out << "#define M " << out.param(p.m) << "\n#define K " << out.param(p.k) << "\n#define N " << out.param(p.n) << "\n";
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
        out.arg(std::string(out.lang.counter)+"* pending");
        if (pass == Pass::refine) out.arg("const unsigned* retry_ids");
    }
    out.group_body();
    if (pass == Pass::tiled) tiled(out,p);
    else parallel_inner(out,p,pass,groups);
    out << "}\n";
    return out.finish();
}

KernelCode gather(ApiKind api, const Product& p, std::size_t count) {
    Kernel out(api,p.type);
    values(out,p.type);
    mappings(out,p);
    out.begin();
    out.arg("const value_t* a");
    out.arg("const value_t* b");
    out.arg("const unsigned* ids");
    out.arg("value_t* pairs");
    out.body(count*p.k);
    out << "idx_t cell=ids[i/" << out.param(p.k) << "], j=i%" << out.param(p.k) << ";\n"
        << "pairs[2*i]=a[RDX_A((cell/" << out.param(p.n) << ")*" << out.param(p.k) << "+j)];\n"
        << "pairs[2*i+1]=b[RDX_B(j*" << out.param(p.n) << "+cell%" << out.param(p.n) << ")];}";
    return out.finish();
}

KernelCode scatter(ApiKind api, const Product& p, std::size_t count) {
    Kernel out(api,p.type);
    values(out,p.type);
    mappings(out,p);
    out.begin();
    out.arg("const unsigned* ids");
    out.arg("const value_t* corrected");
    out.arg("value_t* result");
    out.body(count);
    out << "result[RDX_C(ids[i])]=corrected[i];}";
    return out.finish();
}

}  // namespace radix::gpu::source
