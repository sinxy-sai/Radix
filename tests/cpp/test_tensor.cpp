#include "check.hpp"
#include <radix/radix.hpp>
#include <future>
#include <numeric>

using namespace radix;

static_assert(std::same_as<promote_t<int, float>, double>);
static_assert(std::same_as<promote_t<float, Complex<float>>, Complex<float>>);
static_assert(std::same_as<promote_t<Complex<float>, double>, Complex<double>>);

int main() {
    check(can_cast(DType::uint16, DType::float32) && !can_cast(DType::int64, DType::float64),
          "exact representability");
    Array<int> a({2, 1});
    Array<float> b({3});
    std::iota(a.span().begin(), a.span().end(), 2);
    std::iota(b.span().begin(), b.span().end(), 4.f);
    auto expr = 1. + a * b.view().slice(0, 2, 3, -1);
    b.span()[0] = 7;
    auto planned = tensor::execute(expr);
    check(planned.view().at({0,0}) == 13 && planned.view().at({1,2}) == 22, "shared expression program");
    Array<float> narrow({1});
    narrow.data()[0] = 16777216.f;
    auto mixed = tensor::execute((narrow+1.f)-16777216.);
    check(mixed.data()[0] == 0., "round before widening a subtree");
    Array<double> dst({2, 6});
    expr.eval_into(dst.view().slice(1, 0, 3, 2));
    check(dst.view().at({0, 0}) == 13 && dst.view().at({1, 4}) == 22, "borrowed expression");
    Array<double> result = (expr - 1) / 2;
    check(result.view().at({1, 0}) == 9, "nested scalar expression");
    expect_error<ShapeError>([&] {
        (result + 1.).eval_into(result.view().slice(1, 2, 3, -1));
    }, "unsafe alias");
    Array<double> m({2, 3, 4});
    std::iota(m.span().begin(), m.span().end(), 1.);
    const auto reversed = m.view().slice(2, 3, 4, -1);
    auto sums = reduce(reversed, Reduction::sum, Axes{0,-1}, true);
    check(sums.shape() == Shape{1,3,1} && sums.span()[0] == 68 && sums.span()[2] == 132, "axis order");
    Array<double> sumsq({2, 3});
    fold_into(sumsq.view(), reversed, Axes{-1}, false, 0., [](double s, double x) { return s + x*x; });
    check(sumsq.span()[0] == 30 && sumsq.span()[1] == 174, "custom fold");
    expect_error<ShapeError>([&] { (void)reduce(reversed, Reduction::sum, Axes{1,-2}); }, "duplicate");
    Array<double> z({8, 3});
    for (std::size_t i = 0; i < 8; ++i) {
        z.view().at({i,0}) = 1.e100;
        z.view().at({i,1}) = 1.;
        z.view().at({i,2}) = -1.e100;
    }
    execution::ScopedContext scope({4,1});
    auto rows = reduce(z.view(), Reduction::sum, Axes{1});
    auto whole = reduce(z.view(), Reduction::sum);
    check(rows.span()[5] == 1, "cancellation");
    check(whole.span()[0] == 8, "global sum");
    using tensor::Operation;
    {
        Array<double> values({2,3});
        std::iota(values.span().begin(),values.span().end(),1.);
        const auto x=values.view().slice(1,2,3,-1);
        const auto y=values.view().slice(0,0,1).broadcast_to({2,3});
        check(linalg::dot<double>(x,y)==38., "logical dot on reversed and repeated rows");
        auto column=y.slice(0,0,1).reshape({3});
        check(linalg::matvec<double>(x,column).data()[0]==10., "signed matrix view");
        auto gram=linalg::matmul<double>(x,x.transpose());
        check(gram.data()[0]==14. && gram.data()[1]==32., "native transpose product");
    }
    {
        tensor::TypedProgram g({DType::float32,DType::float64});
        for (auto op:{Operation::add,Operation::multiply}) {
            g.output(g.append({op,0,0},DType::float32));
            g.output(g.append({op,1,1},DType::float64));
        }
        const tensor::Executable exe(g,{{8},{8}},{});
        check(exe.schedule().order==std::vector<std::size_t>{0,2,1,3} &&
              exe.schedule().blocks.size()==2,"stable ready groups");
        check(exe.program().outputs()==g.outputs(),"register identity is independent of schedule");
        tensor::TypedProgram widen({DType::float32,DType::float64});
        auto promoted=widen.append({Operation::cast,0,0},DType::float64);
        widen.output(widen.append({Operation::add,promoted,1},DType::float64));
        const tensor::Executable plan(widen,{{8,4},{4}},{});
        const std::array layouts{Layout{{8,4},{0,-1}},Layout{{4},{1}}};
        auto storage=tensor::bind_storage(plan.schedule(),layouts);
        check(storage.storage[promoted]==Shape{1,4} && storage.layouts[promoted].strides==Strides{0,1},
              "logical broadcast survives physical conversion");
    }
    {
        tensor::TypedProgram graph({DType::float32});
        const auto twice=graph.append({Operation::add,0,0},DType::float32);
        const auto square=graph.append({Operation::matmul,twice,twice},DType::float32);
        const auto sums=graph.append({Operation::sum,square,0},DType::float32,Axes{-1});
        graph.output(sums);
        graph.output(graph.append({Operation::dot,sums,sums},DType::float32));
        graph.output(graph.append({Operation::add,sums,square},DType::float32));
        const tensor::Executable exe(graph,{{2,2}},{.split_precision=false});
        const auto& schedule=exe.schedule();
        check(schedule.shapes[sums]==Shape{2} && schedule.shapes[graph.outputs()[1]].empty(),
              "individual logical shapes");
        check(schedule.mappings.back()[0]==Strides{0,1} && schedule.blocks[1].inputs.size()==1,
              "shared operands and explicit broadcast");
        Array<float> matrix({2,2});
        std::iota(matrix.span().begin(),matrix.span().end(),1.f);
        const std::array src{tensor::HostView(matrix.view())};
        auto values=tensor::execute(exe,src);
        check(std::get<Array<float>>(values[0]).data()[0]==68.f &&
              std::get<Array<float>>(values[1]).data()[0]==68.f*68+148.f*148,
              "matrix, reduction and dot in one program");
        const std::array reversed{tensor::HostView(matrix.view().slice(0,1,2,-1))};
        auto shared = std::make_shared<tensor::Executable>(exe);
        const tensor::HostPlan bound(shared, reversed);
        expect_error<ShapeError>([&] { bound.run_into(matrix.span()); }, "multiple results need run");
        values = bound.run();
        check(std::get<Array<float>>(values[0]).data()[0]==132.f,"signed rebind");
        matrix.data()[3] = 8.f;
        const auto changed = bound.run();
        const auto reference = tensor::execute(exe, reversed);
        for (std::size_t i = 0; i < changed.size(); ++i) {
            const auto& expected = std::get<Array<float>>(reference[i]);
            const auto& actual = std::get<Array<float>>(changed[i]);
            check(actual.shape() == expected.shape() &&
                  std::ranges::equal(actual.span(), expected.span()), "repeated multi-block run");
        }
        expect_error<ShapeError>([&]{ (void)tensor::Executable(graph,{{2,1}},{}); },
                                 "invalid product rejected before execution");
    }
    {
        // A partial overlap crossing several parallel tiles must be staged,
        // while an exact overlap can be processed directly in place.
        constexpr std::size_t n = 12291;
        Array<double> values({n + 2048}), other({n});
        std::iota(values.span().begin(), values.span().end(), 1.);
        tensor::TypedProgram p({DType::float64});
        p.output(p.append({Operation::add, 0, 0}, DType::float64));
        auto exe = std::make_shared<tensor::Executable>(p, std::vector<Shape>{{n}}, tensor::Limits{});
        const std::array inputs{tensor::HostView(values.view().slice(0, 0, n))};
        const tensor::HostPlan plan(exe, inputs);
        expect_error<ShapeError>([&] { plan.run_into(values.span()); }, "wrong output length");
        Array<float> wrong({n});
        expect_error<ShapeError>([&] { plan.run_into(wrong.span()); }, "wrong output dtype");
        plan.run_into(other.span(), {3, 1});
        plan.run_into(values.span().first(n), {3, 1});
        check(std::ranges::equal(other.span(), values.span().first(n)), "in-place plan");
        plan.run_into(values.span().subspan(2048), {3, 1});
        for (std::size_t j = 0; j < n; ++j)
            check(values.span()[2048 + j] == 4. * (j + 1), "cross-tile alias");
    }
    {
        // Combining a multiply and an add must not hide an overlap between
        // the original inputs and a caller-supplied output several tiles away.
        constexpr std::size_t n = 8195;
        tensor::TypedProgram p({DType::float64, DType::float64});
        auto a = p.append({Operation::subtract, 0, 1}, DType::float64);
        auto b = p.append({Operation::add, 0, 1}, DType::float64);
        auto product = p.append({Operation::multiply, a, b}, DType::float64);
        p.output(p.append({Operation::add, product, 1}, DType::float64));
        auto exe = std::make_shared<tensor::Executable>(p, std::vector<Shape>{{n}, {n}}, tensor::Limits{});
        Array<double> base({n + 2049}), y({n});
        std::iota(y.span().begin(), y.span().end(), 0.);
        for (const int offset : {0, 1, 2048, -2049}) {
            std::iota(base.span().begin(), base.span().end(), 1.);
            const auto src = static_cast<std::size_t>(std::max(-offset, 0));
            const auto dst = static_cast<std::size_t>(std::max(offset, 0));
            const std::array inputs{tensor::HostView(base.view().slice(0, src, n)), tensor::HostView(y.view())};
            const tensor::HostPlan bound(exe, inputs);
            const auto out = base.span().subspan(dst, n);
            bound.run_into(out, {3, 1});
            for (std::size_t i = 0; i < n; ++i) {
                const auto x = static_cast<double>(src + i + 1);
                const auto v = static_cast<double>(i);
                check(out[i] == (x - v) * (x + v) + v, "staged compound result");
            }
        }
    }
    {
        // Both entry points share the register layout, including a chain
        // of reused slots. Each worker must bind its own scratch and output.
        constexpr std::size_t n = 10243;
        Array<double> x({n}), y({n});
        std::iota(x.span().begin(), x.span().end(), 1.);
        std::iota(y.span().begin(), y.span().end(), -4.);
        tensor::TypedProgram p({DType::float64, DType::float64});
        auto id = p.append({Operation::subtract, 0, 1}, DType::float64);
        for (unsigned i = 0; i < 7; ++i) {
            id = p.append({Operation::add, id, id}, DType::float64);
            id = p.append({Operation::subtract, id, 1}, DType::float64);
        }
        p.output(id);
        auto exe = std::make_shared<tensor::Executable>(p, std::vector<Shape>{{n}, {n}}, tensor::Limits{});
        const std::array inputs{tensor::HostView(x.view()), tensor::HostView(y.view())};
        const tensor::HostPlan plan(exe, inputs);
        const auto verify = [plan](bool into) {
            Array<double> dst({n});
            for (int pass = 0; pass < 6; ++pass) {
                if (into)
                    plan.run_into(dst.span(), {3, 1});
                else {
                    auto results = plan.run({2, 1});
                    dst = std::move(std::get<Array<double>>(results.front()));
                }
                for (std::size_t i = 0; i < n; ++i)
                    if (dst.data()[i] != 640. - 127. * (static_cast<double>(i) - 4.)) return false;
            }
            return true;
        };
        auto concurrent = std::async(std::launch::async, verify, true);
        const bool own = verify(false);
        check(concurrent.get() && own, "concurrent host scratch reuse");
    }
    {
        // Unused input, reversed instruction arguments, and duplicate reads.
        // The single-block path cannot assume that external slots are ordered.
        tensor::TypedProgram g({DType::float32, DType::float32, DType::float32});
        const auto sum = g.append({Operation::add, 2, 0}, DType::float32);
        const auto same = g.append({Operation::multiply, sum, sum}, DType::float32);
        const auto diff = g.append({Operation::subtract, 2, 0}, DType::float32);
        g.output(g.append({Operation::add, same, diff}, DType::float32));
        constexpr std::size_t count = 4103;
        Array<float> dense({count}), stride({count});
        std::iota(dense.span().begin(), dense.span().end(), 0.f);
        std::iota(stride.span().begin(), stride.span().end(), 1.f);
        const tensor::Executable exe(g, {{count}, {count}, {count}}, {});
        std::array src{tensor::HostView(dense.view()), tensor::HostView(dense.view()),
                       tensor::HostView(stride.view().slice(0, count - 1, count, -1))};
        const auto result = tensor::execute(exe, src);
        const auto& values = std::get<Array<float>>(result.front());
        for (std::size_t i = 0; i < count; ++i)
            check(values.data()[i] == float(count)*float(count) + (float(count)-2.f*float(i)),
                  "borrowed and gathered registers");
        auto shared = std::make_shared<tensor::Executable>(exe);
        const tensor::HostPlan bound(shared, src);
        src[2].layout.strides.clear();
        const auto second = bound.run({3, 1});
        check(std::ranges::equal(std::get<Array<float>>(second[0]).span(), values.span()),
              "bound plan owns a copy of signed input layouts");
        Array<float> dst({count});
        bound.run_into(dst.span(), {3, 1});
        check(std::ranges::equal(dst.span(), values.span()), "scatter a staged result");
        expect_error<ShapeError>([&] { (void)tensor::HostPlan(shared,src); }, "invalid host binding");
        expect_error<ShapeError>([&] { (void)tensor::HostPlan(nullptr,src); }, "missing program");
        expect_error<ShapeError>([&] { (void)tensor::execute(exe, src); }, "reject missing strides");
    }
    check(arithmetic::multiply_add(1.0f+0x1p-23f,1.0f-0x1p-23f,-1.)==-0x1p-46, "scalar promotion");
    const double limit = std::numeric_limits<double>::max();
    Array<Complex<double>> numerator({1}), denominator({1});
    numerator.data()[0] = {limit, limit};
    denominator.data()[0] = {1, 1};
    check((numerator / denominator).eval().data()[0] == Complex<double>{limit,0}, "scaled inline division");
    check(tensor::execute(numerator / denominator).data()[0] == Complex<double>{limit,0}, "scaled graph division");
    check(arithmetic::rint(2.5) == 2. && arithmetic::round(2.5) == 3., "rounding modes");
    check(elementary::sinpi(1.) == 0 && elementary::cospi(0.5)==0, "exact half turns");
    check(arithmetic::divmod(-7.,3.) == std::pair{-3.,2.}, "floor division");
    tensor::Program select(3, {{Operation::isfinite,0,0}, {Operation::where,3,1,2}});
    double mask[]{0.,limit,std::numeric_limits<double>::infinity()}, yes[]{1.}, no[]{-1.};
    const ArrayView<const double> sources[]{{mask,{3}}, {yes,{1}}, {no,{1}}};
    auto flags=tensor::apply<Operation::isfinite>(sources[0]);
    static_assert(std::same_as<decltype(flags), Array<Mask>>);
    auto typed=tensor::apply<Operation::where>(flags.view(),sources[1],sources[2]);
    check(typed.data()[2]==-1., "typed conditional broadcast");
    auto exponents=tensor::apply<Operation::exponent>(narrow.view());
    auto fractions=tensor::apply<Operation::mantissa>(narrow.view());
    auto restored=tensor::apply<Operation::ldexp>(fractions.view(),exponents.view());
    static_assert(std::same_as<decltype(restored), Array<float>>);
    check(restored.data()[0]==narrow.data()[0], "integer exponent output");
    auto chosen=tensor::execute<double>(select,sources);
    check(chosen.data()[0]==1 && chosen.data()[2]==-1, "three-input selection");
    expect_error<ShapeError>([] {
        tensor::Program bad(2, {{Operation::where,0,1,2}});
    }, "invalid third register");
    const Complex<double> c[]{{1,2},{3,4}};
    check(linalg::vdot<Complex<double>>(c,c) == Complex<double>{30,0}, "conjugated dot");
    const auto s = execution::current_context().schedule(65536, 3, 16);
    check(s.workers >= 1 && s.workers <= 3 && s.grain == 1 && s.tile >= 16, "hardware limits");
    expect_error<std::invalid_argument>([] {
        tensor::Program bad(1, {{tensor::Operation::multiply, 0, 1}});
    }, "invalid register");
}
