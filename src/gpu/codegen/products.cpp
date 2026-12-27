#include "kernel.hpp"
#include "accumulator.hpp"

namespace radix::gpu::source {

namespace {

void values(Kernel& out, DType type) {
    if (complex_type(type)) out << pair_type;
    out << "typedef " << (complex_type(type) ? "pair_t" : "real") << " value_t;\n";
}

void rounding(Kernel& out, DType type) {
    // Use the actual smaller adjacent gap, including at binade boundaries.
    // Device-specific bit casts avoid depending on nextafter in OCML.
    out.representation(wide_type(type));
    out << R"(
FN real previous(real x){return rdx_value(rdx_bits(x)-1);}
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

// Matrix kernels already know both coordinates of each load. Keep
// the two strides in runtime metadata instead of flattening and then
// recovering them with two dynamic 64-bit divisions per inner step.
// A flattened vdot may have unrelated ranks and uses general indexing.
void mappings(Kernel& out, const Product& p, bool dot = false) {
    auto input = [&](const char* name, const Operand& v, const char* axis) {
        out << "#define " << name << "(r,c) (" << out.param(v.origin) << "+";
        if (dot || v.layout.strides.size() != 2)
            out << out.index(v.layout, axis);
        else
            out << "(r)*" << out.param(v.layout.strides[0]) << "+(c)*" << out.param(v.layout.strides[1]);
        out << ")\n";
    };
    input("RDX_A", p.left, "c");
    input("RDX_B", p.right, "r");
    out << "#define RDX_C(j) (" << out.param(p.output.origin) << "+" << out.index(p.output.layout, "j")
        << ")\n";
    if (p.conjugate && complex_type(p.type))
        out << "FN value_t rdx_left(value_t u){return pair_make(u.x,-u.y);}\n";
    else
        out << "#define rdx_left(u) (u)\n";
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
            if (out.lang.product_guard)
                out << out.lang.product_guard;
            else {
                out << "    if(x!=0 && y!=0 && fabs(p)<" << (p.fp64 ? "0x1p-969" : "0x1p-102f")
                    << ")a.pad=1;\n";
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
    out << "FN void save(" << space << "const unsigned* rdx_meta,total_t a,idx_t i," << space << "value_t* c,"
        << space << "unsigned* ids," << space << counter << "* pending){\n";
    if (screen)
        out << R"(
    if(a.lost!=0) {
        a.lost*=((acc_t)(K+1)*0x1p-53);
        if(a.lost<0x1p-1022)a.lost=0x1p-1022;
    }
)";
    if (complex_type(p.type))
        out << R"(
    pair_t z=pair_make((real)(a.x.hi+a.x.lo),(real)(a.y.hi+a.y.lo));
    c[RDX_C(i)]=z;
    int bad=retry(a.x,z.x)||retry(a.y,z.y);
)";
    else
        out << R"(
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
            left[t/16][t%16]=(row<M && k<K)?a[RDX_A(row,k)]:zero;
        }
        for(unsigned t=lane;t<16*TN;t+=128){
            idx_t k=base+t/TN, col=c+t%TN;
            right[t/TN][t%TN]=(col<N && k<K)?b[RDX_B(k,col)]:zero;
        }
        SYNC;
        for(unsigned j=0;j<16;j++){
            value_t u=left[y][j],v=right[j][x];
            s00=step_product(s00,u,v);
)";
    if (multi)
        out << R"(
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
    if (multi)
        out << R"(
    if(r<M && c+16<N)save(rdx_meta,s01,r*N+c+16,dst,ids,pending);
    if(r+8<M && c<N)save(rdx_meta,s10,(r+8)*N+c,dst,ids,pending);
    if(r+8<M && c+16<N)save(rdx_meta,s11,(r+8)*N+c+16,dst,ids,pending);
)";
}

void parallel_inner(Kernel& out, const Product& p, Pass pass, std::size_t groups) {
    const bool complex = complex_type(p.type);
    out << "    idx_t lane=LANE, g=GROUP;\n";
    if (pass == Pass::dot)
        out << "    idx_t i=0;\n";
    else if (pass == Pass::refine)
        out << "    idx_t i=retry_ids[g];\n";
    else
        out << "    idx_t i=g;\n";
    out << "    idx_t row=i/N,col=i%N;\n    SHARED total_t tile[128];\n    total_t s=init_total();\n"
        << "    for(idx_t j=" << (pass == Pass::dot ? "g*128+" : "")
        << "lane;j<K;j+=" << out.param(groups * 128) << ")\n"
        << "        s=step_product(s,rdx_left(a[RDX_A(row,j)]),b[RDX_B(j,col)]);\n";
    out << R"(
    tile[lane]=s;
    SYNC;
    for(unsigned jump=64;jump;jump>>=1){
        if(lane<jump){
            total_t other=tile[lane+jump];
)";
    if (complex)
        out << "            s.x=merge_acc(s.x,other.x);s.y=merge_acc(s.y,other.y);\n";
    else
        out << "            s=merge_acc(s,other);\n";
    out << R"(
            tile[lane]=s;
        }
        SYNC;
    }
    if(!lane) )";
    out << (pass == Pass::dot ? "parts[g]=s;\n" : "save(rdx_meta,s,i,dst,ids,pending);\n");
}

} // namespace

KernelCode product(ApiKind api, const Product& p, Pass pass, std::size_t groups) {
    Kernel out(api, p.type, p.fp64);
    values(out, p.type);
    mappings(out, p, pass == Pass::dot);
    out << "#define M " << out.param(p.m) << "\n#define K " << out.param(p.k) << "\n#define N "
        << out.param(p.n) << "\n";
    const bool screen = pass == Pass::tiled && p.screen();
    product_ops(out, p, screen);
    if (pass != Pass::dot) {
        rounding(out, p.type);
        store_result(out, p, screen);
    }
    if (pass != Pass::tiled)
        out << R"(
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
    if (pass == Pass::dot)
        out.arg("total_t* parts");
    else {
        out.arg("value_t* dst");
        out.arg("unsigned* ids");
        out.arg(std::string(out.lang.counter) + "* pending");
        if (pass == Pass::refine) out.arg("const unsigned* retry_ids");
    }
    out.group_body();
    if (pass == Pass::tiled)
        tiled(out, p);
    else
        parallel_inner(out, p, pass, groups);
    out << "}\n";
    return out.finish();
}

KernelCode gather(ApiKind api, const Product& p, std::size_t count) {
    Kernel out(api, p.type);
    values(out, p.type);
    mappings(out, p);
    out.begin();
    out.arg("const value_t* a");
    out.arg("const value_t* b");
    out.arg("const unsigned* ids");
    out.arg("value_t* pairs");
    out.body(count * p.k);
    out << "idx_t cell=ids[i/" << out.param(p.k) << "], j=i%" << out.param(p.k) << ";\n"
        << "pairs[2*i]=a[RDX_A(cell/" << out.param(p.n) << ",j)];\n"
        << "pairs[2*i+1]=b[RDX_B(j,cell%" << out.param(p.n) << ")];}";
    return out.finish();
}

KernelCode scatter(ApiKind api, const Product& p, std::size_t count) {
    Kernel out(api, p.type);
    values(out, p.type);
    mappings(out, p);
    out.begin();
    out.arg("const unsigned* ids");
    out.arg("const value_t* corrected");
    out.arg("value_t* result");
    out.body(count);
    out << "result[RDX_C(ids[i])]=corrected[i];}";
    return out.finish();
}

} // namespace radix::gpu::source
