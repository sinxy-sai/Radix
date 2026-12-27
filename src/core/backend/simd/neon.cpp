#include "arm.hpp"
#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif

namespace radix::backend::arm {

template<Real T>
std::size_t neon(Op op, VectorView<T> a, VectorView<T> b, VectorView<T> c, std::span<T> dst) noexcept {
    constexpr auto lanes = 16 / sizeof(T);
    std::size_t i = 0;
    for (; i + lanes <= dst.size(); i += lanes) {
        auto load = [i](VectorView<T> x) {
            if constexpr (sizeof(T) == 4) return x.size() == 1 ? vdupq_n_f32(x[0]) : vld1q_f32(x.data()+i);
            else return x.size() == 1 ? vdupq_n_f64(x[0]) : vld1q_f64(x.data()+i);
        };
        auto x = load(a);
        const auto y = b.empty() ? x : load(b);
        if constexpr (sizeof(T) == 4) {
            switch (op) {
                case Op::abs: x = vabsq_f32(x); break;
                case Op::ceil: x = vrndpq_f32(x); break;
                case Op::floor: x = vrndmq_f32(x); break;
                case Op::trunc: x = vrndq_f32(x); break;
                case Op::round: x = vrndaq_f32(x); break;
                case Op::sqrt: x = vsqrtq_f32(x); break;
                case Op::add: x = vaddq_f32(x,y); break;
                case Op::subtract: x = vsubq_f32(x,y); break;
                case Op::multiply: x = vmulq_f32(x,y); break;
                case Op::divide: x = vdivq_f32(x,y); break;
                case Op::multiply_add: x = vaddq_f32(vmulq_f32(x,y),load(c)); break;
                default: return i;
            }
            vst1q_f32(dst.data()+i, x);
        } else {
            switch (op) {
                case Op::abs: x = vabsq_f64(x); break;
                case Op::ceil: x = vrndpq_f64(x); break;
                case Op::floor: x = vrndmq_f64(x); break;
                case Op::trunc: x = vrndq_f64(x); break;
                case Op::round: x = vrndaq_f64(x); break;
                case Op::sqrt: x = vsqrtq_f64(x); break;
                case Op::add: x = vaddq_f64(x,y); break;
                case Op::subtract: x = vsubq_f64(x,y); break;
                case Op::multiply: x = vmulq_f64(x,y); break;
                case Op::divide: x = vdivq_f64(x,y); break;
                case Op::multiply_add: x = vaddq_f64(vmulq_f64(x,y),load(c)); break;
                default: return i;
            }
            vst1q_f64(dst.data()+i, x);
        }
    }
    return i;
}

template std::size_t neon(Op, VectorView<float>, VectorView<float>, VectorView<float>, std::span<float>) noexcept;
template std::size_t neon(Op, VectorView<double>, VectorView<double>, VectorView<double>, std::span<double>) noexcept;

}  // namespace radix::backend::arm
