#include "kernel.hpp"
#include "accumulator.hpp"

namespace radix::gpu::source {

KernelCode mask(ApiKind api, const ReductionPlan& plan, std::size_t origin, bool every) {
    Kernel out(api, DType::boolean);
    out.begin();
    out.arg("const unsigned char* x");
    out.arg("unsigned char* dst");
    out.body(plan.rows());
    out << "unsigned char v=" << (every ? 1 : 0) << ";\n";
    if (plan.length())
        out << "idx_t base=" << out.param(origin) << "+" << out.index(plan.outer(), "i") << ";\n"
            << "for(idx_t k=0;k<" << out.param(plan.length()) << ";++k)v" << (every ? "&=" : "|=")
            << "(x[base+" << out.index(plan.inner(), "k") << "]!=0);\n";
    out << "dst[i]=v;}";
    return out.finish();
}

KernelCode reduction(ApiKind api, const ReductionPlan& plan, DType type, unsigned block, std::size_t groups,
                     bool fp64, std::size_t origin, std::size_t first) {
    Kernel out(api, type, fp64);
    out << "#define FIRST_COMPONENT " << out.param(first) << "\n";
    out << "#define LANES " << block << "\n#define GROUPS " << out.param(groups) << "\n#define N "
        << out.param(plan.length()) << "\n#define CHANNELS " << (complex_type(type) ? 2 : 1) << "\n";
    out << "#define base(r) (" << out.param(origin) << "+" << out.index(plan.outer(), "r") << ")\n"
        << "#define offset(k) (" << out.index(plan.inner(), "k") << ")\n"
        << accumulator;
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

KernelCode reduce(ApiKind api, DType type, const ReductionPlan& plan, Reduction op, bool wide,
                  std::size_t origin) {
    Kernel out(api, type, wide);
    const unsigned channels = complex_type(type) ? 2 : 1;
    out << "#define N " << out.param(plan.length()) << "\n#define C " << channels << "\n"
        << "#define offset(k) (" << (plan.length() ? out.index(plan.inner(), "k") : "0") << ")\n";
    if (op == Reduction::sum || op == Reduction::mean)
        throw std::logic_error("sum and mean require the partial reduction kernel");
    if (op == Reduction::norm && plan.length()) {
        out << out.lang.arithmetic << accumulator;
        if (!out.lang.norm_body) out.representation(wide_type(type));
    }
    out.begin();
    out.arg("const real* x");
    out.arg("real* y");
    out.body(plan.rows());
    if (!plan.length()) {
        if (op == Reduction::norm) {
            out << "y[i]=0;}";
            return out.finish();
        }
        out << "for(unsigned c=0;c<C;++c)y[i*C+c]=";
        if (op == Reduction::product)
            out << "(real)(c==0)";
        else
            out << "(real)0";
        out << ";}";
        return out.finish();
    }
    out << "idx_t base=(" << out.param(origin) << "+" << out.index(plan.outer(), "i") << ")*C;\n";
    if (op == Reduction::product) {
        if (channels == 1)
            out << "real v=1;for(idx_t k=0;k<N;++k)v*=x[base+offset(k)];y[i]=v;";
        else
            out << R"(
        real r=1,s=0;
        for(idx_t k=0;k<N;++k){
            idx_t j=base+2*offset(k);
            real a=x[j],b=x[j+1],p=r*a-s*b;
            s=r*b+s*a;r=p;
        }
        y[2*i]=r;y[2*i+1]=s;
)";
    } else if (op == Reduction::minimum || op == Reduction::maximum) {
        out << "real v=x[base];for(idx_t k=1;k<N;++k){real a=x[base+offset(k)];"
            << "if(isnan(a)||a" << (op == Reduction::minimum ? "<=" : ">=") << "v)v=a;}y[i]=v;";
    } else if (op == Reduction::norm && out.lang.norm_body) {
        out << out.lang.norm_body;
    } else if (op == Reduction::norm) {
        out << R"(
        real largest=0;
        int has_nan=0;
        for(idx_t k=0;k<N;++k)for(unsigned c=0;c<C;++c){
            real a=fabs(x[base+offset(k)*C+c]);
            if(isinf(a)){y[i]=a;return;}
            if(isnan(a))has_nan=1;
            if(a>largest)largest=a;
        }
        if(has_nan){y[i]=(real)0/(real)0;return;}
        if(!largest){y[i]=0;return;}
        // Use reciprocal powers of two, both normal even at the ends
        // of the exponent range. All scaled squares are bounded by 16.
        word_t e=rdx_bits(largest)>>RDX_F;
        if(!e)e=1;
        if(e>=2*RDX_BIAS)e=2*RDX_BIAS-1;
        acc_t factor=rdx_value((2*RDX_BIAS-e)<<RDX_F);
        partial_t squares=zero_acc();
        for(idx_t k=0;k<N;++k)for(unsigned c=0;c<C;++c){
            acc_t a=(acc_t)x[base+offset(k)*C+c]*factor;
            acc_t p=a*a;
            squares=add_term(squares,p);
            if(sizeof(acc_t)==sizeof(real))squares=add_term(squares,fma(a,a,-p));
        }
        acc_t r=sqrt(squares.hi);
        acc_t residual=fma(-r,r,squares.hi)+squares.lo;
        r+=(acc_t)0.5f*residual/r;
        y[i]=(real)(r*(acc_t)rdx_value(e<<RDX_F));
)";
    }
    out << "}";
    return out.finish();
}

} // namespace radix::gpu::source
