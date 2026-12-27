#include "arm.hpp"
#include <arm_sve.h>

namespace radix::backend::arm {

// SVE vector length belongs to the calling thread. Never cache it in the registry.
template<Real T>
std::size_t sve(Op op, VectorView<T> a, VectorView<T> b, VectorView<T> c, std::span<T> dst) noexcept {
    const auto lanes = sizeof(T) == 4 ? svcntw() : svcntd();
    for (std::size_t i = 0; i < dst.size(); i += lanes) {
        const auto mask = sizeof(T) == 4 ? svwhilelt_b32(i,dst.size()) : svwhilelt_b64(i,dst.size());
        auto load = [i](svbool_t pg, VectorView<T> x) {
            if (x.size() != 1) return svld1(pg, x.data()+i);
            if constexpr (sizeof(T) == 4) return svdup_n_f32(x[0]);
            else return svdup_n_f64(x[0]);
        };
        auto x = load(mask, a);
        const auto y = b.empty() ? x : load(mask, b);
        switch (op) {
            case Op::abs: x = svabs_x(mask,x); break;
            case Op::ceil: x = svrintp_x(mask,x); break;
            case Op::floor: x = svrintm_x(mask,x); break;
            case Op::trunc: x = svrintz_x(mask,x); break;
            case Op::round: x = svrinta_x(mask,x); break;
            case Op::sqrt: x = svsqrt_x(mask,x); break;
            case Op::add: x = svadd_x(mask,x,y); break;
            case Op::subtract: x = svsub_x(mask,x,y); break;
            case Op::multiply: x = svmul_x(mask,x,y); break;
            case Op::divide: x = svdiv_x(mask,x,y); break;
            case Op::multiply_add: x = svadd_x(mask,svmul_x(mask,x,y),load(mask,c)); break;
            default: return i;
        }
        svst1(mask,dst.data()+i,x);
    }
    return dst.size();
}

template std::size_t sve(Op, VectorView<float>, VectorView<float>, VectorView<float>, std::span<float>) noexcept;
template std::size_t sve(Op, VectorView<double>, VectorView<double>, VectorView<double>, std::span<double>) noexcept;

}  // namespace radix::backend::arm
