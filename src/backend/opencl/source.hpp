#pragma once
#include <radix/gpu.hpp>
#include <sstream>

namespace radix::gpu::source {

// Source is made exclusively from validated enum instructions and numeric
// extents/strides. No user text or address is inserted into the kernel.
inline std::string index(const Layout& layout, const char* variable) {
    std::ostringstream out;
    std::size_t divisor = 1;
    out << "0UL";
    for (auto i = layout.shape.size(); i-- > 0;) {
        if (layout.shape[i] > 1 && layout.strides[i])
            out << "+((" << variable << "/" << divisor << "UL)%" << layout.shape[i] << "UL)*"
                << layout.strides[i] << "UL";
        divisor *= layout.shape[i];
    }
    return out.str();
}

inline std::string program(const tensor::Program& p, std::span<const Array> arrays, const Shape& shape) {
    using tensor::Operation;
    std::ostringstream out;
    out << "#pragma OPENCL FP_CONTRACT OFF\n";
    if (arrays[0].dtype() == DType::float64)
        out << "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\ntypedef double real;\n";
    else out << "typedef float real;\n";
    out << "__kernel void run(";
    for (std::size_t i = 0; i < arrays.size(); ++i) out << "__global const real *x" << i << ",";
    out << "__global real *result){ulong i=get_global_id(0);\n";
    for (std::size_t j = 0; j < arrays.size(); ++j) {
        const auto& input = arrays[j].shape();
        out << "real v" << j << "=x" << j << "[";
        if (input == shape) out << "i";
        else out << index({shape, broadcast_strides({input, contiguous_strides(input)}, shape)}, "i");
        out << "];\n";
    }
    auto next = arrays.size();
    for (auto ins : p.code()) {
        out << "real v" << next++ << "=";
        if (ins.op == Operation::negate) out << "-v" << ins.left;
        else if (ins.op <= Operation::divide)
            out << "v" << ins.left << "+-*/"[static_cast<unsigned>(ins.op)] << "v" << ins.right;
        else throw std::invalid_argument("GPU fusion supports +, -, *, / and negation");
        out << ";\n";
    }
    out << "result[i]=v" << next-1 << ";}";
    return out.str();
}

inline std::string reduction(const ReductionPlan& plan, DType type, std::size_t local, std::size_t groups) {
    std::ostringstream out;
    out << "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#pragma OPENCL FP_CONTRACT OFF\n"
        << "#define LANES " << local << "\n#define GROUPS " << groups << "UL\n#define N " << plan.length()
        << "UL\ntypedef " << (type == DType::float64 ? "double" : "float") << " real;\n";
    out << "inline ulong base(ulong r){return " << index(plan.outer(),"r") << ";}\n"
        << "inline ulong offset(ulong k){return " << index(plan.inner(),"k") << ";}\n";
    out << R"CLC(
// Keep both rounding residuals. z accumulates an absolute error bound.
inline double2 two_sum(double a,double b) {
    double s=a+b, v=s-a;
    return (double2)(s,(a-(s-v))+(b-v));
}
inline double4 accumulate(double4 a, double b) {
    double2 s=two_sum(a.x,b), t=two_sum(a.y,s.y);
    return (double4)(s.x,t.x,a.z+fabs(t.y),0.0);
}
__kernel void run(__global const real* x, __global double4* result) {
    __local double4 tile[LANES];
    ulong g=get_group_id(0), lane=get_local_id(0), start=base(g/GROUPS);
    double4 a=(double4)(0.0);
    for (ulong k=(g%GROUPS)*LANES+lane;k<N;k+=LANES*GROUPS)
        a=accumulate(a,(double)x[start+offset(k)]);
    tile[lane]=a;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint d=LANES/2;d;d>>=1) {
        if (lane<d) {
            double4 b=tile[lane+d];
            a=accumulate(accumulate(a,b.x),b.y);
            a.z+=b.z;
            tile[lane]=a;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!lane) result[g]=a;
}
)CLC";
    return out.str();
}

}  // namespace radix::gpu::source
