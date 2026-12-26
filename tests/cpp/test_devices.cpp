#include "check.hpp"
#include "linalg/kernels/plan.hpp"
#include <radix/tensor.hpp>
#include <iostream>
#include <numeric>

int main() {
    using namespace radix;
    namespace gemm = linalg::detail::simd;
    constexpr auto slab = gemm::packing_plan(1024,4096,gemm::max_packed_depth);
    static_assert(slab.rows && slab.cols && slab.stride*slab.rows + slab.cols*gemm::max_packed_depth
                  <= gemm::packing_capacity);
    static_assert(gemm::tile_plan<double>(1024,1024,512,false,true,3).participants == 3);

    auto devices = gpu::devices();
    expect_error<std::invalid_argument>([&] {
        gpu::Array invalid(static_cast<int>(devices.size()),DType::float32,{});
    }, "unavailable device");
    Array<float> a({2,3}), b({3});
    std::iota(a.span().begin(),a.span().end(),1.f);
    std::iota(b.span().begin(),b.span().end(),2.f);
    auto expr = a.view().slice(1,2,3,-1)*b + 1.f;
    auto expected = tensor::execute(expr);
    for (std::size_t i=0; i<devices.size(); ++i) {
        std::cout << devices[i].backend << " " << devices[i].name << std::endl;
        auto result = tensor::execute(expr,{.device=static_cast<int>(i)});
        check(std::equal(result.span().begin(),result.span().end(),expected.data()),"C++ GPU expression");
        if (!devices[i].fp64) expect_error<std::invalid_argument>([&] {
            gpu::Array invalid(static_cast<int>(i),DType::float64,{1});
        }, "no silent narrowing");
    }
}
