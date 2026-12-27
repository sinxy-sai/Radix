#include <radix/core/execution.hpp>
#include "check.hpp"
#include "gpu/dialect.hpp"
#include <radix/core/backend.hpp>
#include <radix/tensor.hpp>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <sstream>

namespace {
void validate_capabilities(int index) {
    using namespace radix;
    using tensor::Operation;
    const auto check_one = [&](Operation op, std::string_view name, DType type) {
        const auto code = gpu::capability(index, op, type);
        const auto text = gpu::capability(index, name, type);
        check(code.supported == gpu::supports(index, op, type), "support and capability disagree");
        check(code.supported == text.supported && code.reason == text.reason &&
              code.implementation == text.implementation && code.result == text.result &&
              code.review == text.review, "name and enum capability disagree");
        check(code.supported == code.reason.empty(), "missing rejection reason");
    };
    const auto before = gpu::statistics(index);
    for (const auto type : {DType::boolean, DType::int32, DType::float32, DType::float64,
                            DType::complex64, DType::complex128}) {
        for (auto name : tensor::operation_names) check_one(tensor::canonical_operation(name, type), name, type);
        for (auto name : tensor::collective_names) check_one(tensor::collective_op(name), name, type);
        check_one(Operation::ldexp, "scalbn", type);
        check_one(Operation::none, "unknown", type);
    }
    check(!gpu::capability(index, "asarray", DType::integer).supported, "reject unsupported device dtype");
    const auto after = gpu::statistics(index);
    check(before.launches == after.launches && before.compilations == after.compilations,
          "capability queries do not submit work");
}
} // namespace

int main() {
    using namespace radix;
    using tensor::Operation;
    for (std::size_t i=0; i<tensor::operations.size(); ++i) {
        const auto op = static_cast<Operation>(i);
        check(backend::operation(tensor::info(op).name)==op,"unique operation registry");
    }
    tensor::TypedProgram program({DType::float32});
    const auto valid = program.append({Operation::isfinite,0,0},DType::float32);
    const auto exponent = program.append({Operation::exponent,0,0},DType::float32);
    check(program.types()[valid]==DType::boolean && program.types()[exponent]==DType::int32,
          "typed results");
    expect_error<ShapeError>([&]{ program.append({Operation::where,0,0,0},DType::float32); },
                             "where requires a boolean register");
    expect_error<ShapeError>([&]{ program.append({Operation::ldexp,0,valid},DType::float32); },
                             "scale rejects boolean exponent");
    expect_error<ShapeError>([&]{ program.append({Operation::cast,99,0},DType::complex64); },
                             "cast rejects forward reference");
    expect_error<ShapeError>([&]{ program.append({Operation::scale_exponent,valid,0},DType::int32); },
                             "scale conversion requires a real register");
    expect_error<ShapeError>([&]{ program.output(7); },"invalid result");
    program.output(valid);
    program.output(exponent);
    for (auto api : {gpu::ApiKind::opencl,gpu::ApiKind::cuda,gpu::ApiKind::hip,gpu::ApiKind::metal}) {
        const bool wide = api!=gpu::ApiKind::metal;
        const auto& lang = gpu::source::dialect(api);
        check(!lang.replacement(Operation::sqrt), "generic square root");
        const auto emit = lang.replacement(Operation::multiply_add);
        check(bool(emit) == !wide, "Metal replacement lookup");
        if (emit) {
            std::ostringstream generated;
            emit(generated, Operation::multiply_add, "a", "b", "c");
            check(generated.str() == "rdx_add(rdx_mul(a,b),c)", "Metal two-round multiply_add");
        }
        const auto text=gpu::source::product(api,{DType::float32,7,31,11,wide},gpu::source::Pass::tiled);
        auto shifted=gpu::source::Product{DType::float32,7,31,11,wide};
        shifted.left.layout={{7,31},{31,1}};
        const auto flat=gpu::source::product(api,shifted,gpu::source::Pass::tiled);
        shifted.left.origin=1ULL<<35;
        shifted.left.layout.strides={-41,1};
        const auto reversed=gpu::source::product(api,shifted,gpu::source::Pass::tiled);
        check(flat.text==reversed.text && flat.words!=reversed.words,"view-independent product kernel");
        check(text.text.find(gpu::source::dialect(api).entry)!=std::string::npos,"backend entry point");
        if (!wide) check(text.text.find("ULL")==std::string::npos && text.text.find("double")==std::string::npos,
                         "Metal must not emit 64-bit float or CUDA literals");
        if (api==gpu::ApiKind::opencl || api==gpu::ApiKind::metal) {
            const ReductionPlan broadcast({{2097153},{0}},std::nullopt,false);
            const auto sum = gpu::source::reduction(api,broadcast,DType::float32,128,257,wide,0);
            const auto page=gpu::source::reduction(api,broadcast,DType::float32,128,257,wide,3,17);
            check(sum.text==page.text && sum.words!=page.words,"offsets and page index are runtime data");
            check(sum.text.find("typedef ulong idx_t;")!=std::string::npos &&
                  sum.text.find("2097153")==std::string::npos && sum.text.find("ULL")==std::string::npos,
                  "large broadcast reduction requires 64-bit indices and runtime extents");
        }
    }

    // Exercise the Metal binding budget on hosts without a Metal driver.
    tensor::TypedProgram many(std::vector<DType>(65,DType::float32));
    for (std::size_t j=0; j<many.inputs(); ++j)
        many.output(many.append({Operation::negate,j,0},DType::float32));
    const auto blocks = tensor::plan(many,{30,256});
    check(blocks.blocks.size()==5 && !blocks.peak_intermediates,"split independent outputs");
    for (const auto& block : blocks.blocks)
        check(block.inputs.size()+block.outputs.size()+1<=31,"per-kernel argument limit");
    tensor::TypedProgram chain({DType::float32});
    auto reg = chain.append({Operation::negate,0,0},DType::float32);
    chain.append({Operation::cast,0,0},DType::float64); // unreachable
    for (unsigned j=0; j<20; ++j) reg = chain.append({Operation::add,reg,reg},DType::float32);
    chain.output(reg);
    const auto chunks = tensor::plan(chain,{4,3});
    check(!chunks.needed[2] && chunks.peak_intermediates==2,"dead nodes and last use");
    expect_error<ShapeError>([&]{ (void)tensor::plan(chain,{3,2}); },"invalid plan limits");

    auto devices = gpu::devices();
    expect_error<std::invalid_argument>([&] {
        gpu::Array invalid(static_cast<int>(devices.size()),DType::float32,{});
    }, "unavailable device");
    Array<float> a({2,3}), b({3});
    std::iota(a.span().begin(),a.span().end(),1.f);
    std::iota(b.span().begin(),b.span().end(),2.f);
    auto expr = a.view().slice(1,2,3,-1)*b + 1.f;
    auto expected = tensor::execute(expr);
    Array<float> base({4});
    Array<std::int64_t> scale({4});
    const std::array<std::int64_t,4> large{1LL<<40,-(1LL<<40),0x7fffffffLL,3};
    std::copy(large.begin(),large.end(),scale.data());
    std::fill_n(base.data(),4,1.f);
    base.data()[1] = -1.f;
    for (int device=-1; device<static_cast<int>(devices.size()); ++device) {
        const auto scaled = tensor::apply<Operation::ldexp>(execution::Context{.device=device},
                                                           base.view(),scale.view());
        const auto* r = scaled.data();
        check(std::isinf(r[0]) && r[0]>0 && r[1]==0 && std::signbit(r[1]) &&
              std::isinf(r[2]) && r[2]>0 && r[3]==8,"ldexp saturates before narrowing");
    }
    const std::array host_inputs{tensor::HostView(base.view())};
    const auto host = tensor::execute(program,host_inputs);
    check(std::get<Array<Mask>>(host[0]).data()[0]==Mask::yes &&
          std::get<Array<std::int32_t>>(host[1]).data()[1]==1,"typed host outputs");
    for (std::size_t i=0; i<devices.size(); ++i) {
        std::cout << devices[i].backend << " " << devices[i].name << std::endl;
        const int index = static_cast<int>(i);
        validate_capabilities(index);
        gpu::Array x(index,DType::float32,{3});
        const std::array<float,3> data{1.f,2.f,4.f};
        x.upload(std::as_bytes(std::span{data}));
        expect_error<ShapeError>([&]{ gpu::View v(x,{{3},{-1}},1,false); },"negative offset");
        expect_error<ShapeError>([&]{ gpu::View v(x,{{3},{0}},0,true); },"zero-stride writer");
        const gpu::View reverse(x,{{3},{-1}},2,false);
        {
            tensor::TypedProgram g({DType::float32});
            auto s=g.append({Operation::sum,0,0},DType::float32);
            g.output(s);
            g.output(g.append({Operation::add,s,s},DType::float32));
            auto exe=std::make_shared<tensor::Executable>(gpu::compile(index,g,{{3}}));
            gpu::BoundPlan p(exe,{reverse},{std::nullopt,std::nullopt},{},{true,false});
            const auto& info=p.description();
            check(info.writeback_bytes==4 && info.download_bytes==0 && info.peak_intermediates==1,
                  "only the device consumer needs a temporary");
            float host{}, twice{};
            std::array<std::span<std::byte>,2> sinks{std::as_writable_bytes(std::span{&host,1}),{}};
            const auto out=p.run_mixed({&reverse,1},sinks);
            check(!out[0] && out[1] && host==7.f,"direct host finalization");
            out[1]->storage().download(std::as_writable_bytes(std::span{&twice,1}));
            check(twice==14.f,"sum stays available for the next device block");
            expect_error<ShapeError>([&]{ (void)p.run({&reverse,1}); },"missing host destination");
        }
        {
            // Host destinations must be disjoint, even for repeated roots.
            // Check every span before the first reduction can overwrite data.
            tensor::TypedProgram g({DType::float32});
            const auto total = g.append({Operation::sum, 0, 0}, DType::float32);
            g.output(total);
            g.output(total);
            g.output(g.append({Operation::mean, 0, 0}, DType::float32));
            auto exe = std::make_shared<tensor::Executable>(gpu::compile(index, g, {{3}}));
            gpu::BoundPlan p(exe, {reverse}, {std::nullopt, std::nullopt, std::nullopt},
                             {}, {true, true, true});
            std::array<float, 3> values{-1.f, -2.f, -3.f};
            auto bytes = std::as_writable_bytes(std::span{values});
            std::array<std::span<std::byte>, 3> out{bytes.first(4), bytes.subspan(4, 4), bytes.subspan(7, 4)};
            const auto before = gpu::statistics(index).launches;
            expect_error<ShapeError>([&]{ (void)p.run_mixed({&reverse, 1}, out); }, "overlapping host results");
            check(values == std::array{-1.f, -2.f, -3.f} && gpu::statistics(index).launches == before,
                  "reject host overlap before execution");
            out.back() = bytes.last(4);
            const auto roots = p.run_mixed({&reverse, 1}, out);
            check(!roots[0] && !roots[1] && !roots[2] && values == std::array{7.f, 7.f, 7.f / 3.f},
                  "repeated direct host results");
            const gpu::View empty(gpu::Array(index, DType::float32, {0}));
            const gpu::View other(gpu::Array(index, DType::boolean, {0}));
            check(!empty.identical(other) && !empty.overlaps(other), "empty view dtype matters");
        }
        const gpu::View mask(gpu::Array(index,DType::boolean,{3}));
        const gpu::View powers(gpu::Array(index,DType::int32,{3}));
        const std::array targets{mask,powers};
        gpu::evaluate_into(program,{&reverse,1},targets);
        std::array<int,3> exponents{};
        powers.storage().download(std::as_writable_bytes(std::span{exponents}));
        check(exponents==std::array{3,2,1},"typed reverse result");
        const gpu::View strided(gpu::Array(index,DType::int32,{7}),{{3},{-2}},5,true);
        auto executable=std::make_shared<tensor::Executable>(gpu::compile(index,program,{{3}}));
        gpu::BoundPlan bound(executable,{reverse},{std::nullopt,strided});
        const auto first=bound.run({&reverse,1});
        const auto second=bound.run();
        gpu::BoundPlan fresh(executable, {std::nullopt}, {std::nullopt, std::nullopt});
        expect_error<ShapeError>([&]{ (void)fresh.run(); }, "missing uploaded input");
        const gpu::View forward(x);
        expect_error<ShapeError>([&]{ (void)bound.run({&forward, 1}); }, "changed resident view");
        check(first[1].identical(strided) && second[1].identical(strided) &&
              !first[0].overlaps(second[0]),"bound outputs preserve strides and fresh storage");
        gpu::copy_into(second[1],powers);
        powers.storage().download(std::as_writable_bytes(std::span{exponents}));
        check(exponents==std::array{3,2,1},"rebinding writes to logical destination");
        const gpu::View ro(powers.storage(),{{3},{1}},0,false);
        expect_error<ShapeError>([&]{ gpu::copy_into(powers,ro); },"read-only destination");
        auto result = tensor::execute(expr,{.device=static_cast<int>(i)});
        check(std::equal(result.span().begin(),result.span().end(),expected.data()),"C++ GPU expression");
        if (!devices[i].fp64) expect_error<std::invalid_argument>([&] {
            gpu::Array invalid(static_cast<int>(i),DType::float64,{1});
        }, "no silent narrowing");
    }
}
