#include "steps.hpp"
#include <cstring>
#include <optional>

namespace radix::tensor {
namespace {
HostArray allocate(DType type, const Shape& shape) {
    switch (type) {
        case DType::boolean: return Array<Mask>(shape);
        case DType::int32: return Array<std::int32_t>(shape);
        case DType::float32: return Array<float>(shape);
        case DType::float64: return Array<double>(shape);
        case DType::complex64: return Array<Complex<float>>(shape);
        case DType::complex128: return Array<Complex<double>>(shape);
        default: throw ShapeError("unsupported register type");
    }
}

template<class T, class U>
T convert_value(U value) {
    if constexpr (std::same_as<T,U>) return value;
    else if constexpr (std::same_as<T,Mask>) return value!=U{} ? Mask::yes : Mask::no;
    else if constexpr (std::same_as<U,Mask>) return T(value!=Mask::no);
    else if constexpr (std::same_as<T,std::int32_t>) {
        auto x = std::real(value);
        return x>=-2147483648. && x<2147483648. ? static_cast<T>(x) : std::numeric_limits<T>::min();
    } else if constexpr (Real<T>) return static_cast<T>(std::real(value));
    else if constexpr (std::is_arithmetic_v<U>) return T(static_cast<typename T::value_type>(value));
    else return static_cast<T>(value);
}

template<class T>
void load(Array<T>& dst, const HostView& src, std::ptrdiff_t start, std::ptrdiff_t step, std::size_t n) {
    const auto* data = src.data + start*std::ptrdiff_t(sizeof(T));
    if (step==1) std::memcpy(dst.data(),data,n*sizeof(T));
    else for (std::size_t i=0; i<n; ++i)
        std::memcpy(dst.data()+i,data+std::ptrdiff_t(i)*step*std::ptrdiff_t(sizeof(T)),sizeof(T));
    if constexpr (std::same_as<T,Mask>)
        for (auto& v : dst.span().first(n)) v = v==Mask::no ? Mask::no : Mask::yes;
}

using Registers = std::vector<std::optional<HostArray>>;

template<Storage T>
VectorView<T> read(const Registers& regs, std::size_t reg, std::size_t n) {
    return std::get<Array<T>>(*regs[reg]).span().first(n);
}

template<Storage T>
void run(const Instruction& ins, const Registers& regs, std::span<T> dst) {
    const auto n = dst.size();
    const auto op = ins.op;
    if (conversion(op)) {
        std::visit([&](const auto& src) {
            for (std::size_t i=0; i<n; ++i) {
                auto v = src.data()[i];
                if constexpr (Real<decltype(v)> && std::same_as<T,std::int32_t>) {
                    if (op==Operation::scale_exponent) {
                        if (std::isnan(v)) throw std::invalid_argument("invalid exponent");
                        v = std::clamp(v,decltype(v)(-4096),decltype(v)(4096));
                    }
                }
                dst[i] = convert_value<T>(v);
            }
        },*regs[ins.left]);
        return;
    }
    if (op==Operation::where) {
        auto mask = read<Mask>(regs,ins.left,n);
        auto yes = read<T>(regs,ins.right,n), no = read<T>(regs,ins.third,n);
        for (std::size_t i=0; i<n; ++i) dst[i] = mask[i]==Mask::yes ? yes[i] : no[i];
        return;
    }
    if constexpr (std::same_as<T,Mask>) {
        if (info(op).rule==ResultRule::logical) {
            auto a = read<Mask>(regs,ins.left,n);
            auto b = arity(op)==1 ? a : read<Mask>(regs,ins.right,n);
            for (std::size_t i=0; i<n; ++i) {
                const bool x = a[i]==Mask::yes, y = b[i]==Mask::yes;
                const bool v = op==Operation::logical_and ? x && y : op==Operation::logical_or ? x || y :
                               op==Operation::logical_xor ? x!=y : !x;
                dst[i] = v ? Mask::yes : Mask::no;
            }
            return;
        }
    }
    if constexpr (Real<T>) {
        if (op==Operation::ldexp) {
            auto x = read<T>(regs,ins.left,n);
            auto exp = read<std::int32_t>(regs,ins.right,n);
            for (std::size_t i=0; i<n; ++i)
                dst[i] = std::ldexp(x[i],std::clamp<int>(exp[i],-4096,4096));
            return;
        }
    }
    // The vector kernels are implementation details of a single instruction.
    // Different result types never change the storage of adjacent registers.
    std::visit([&](const auto& src) {
        using U = std::remove_cvref_t<decltype(*src.data())>;
        if constexpr (Scalar<U>) {
            const auto a = src.span().first(n);
            const auto b = arity(op)>1 ? read<U>(regs,ins.right,n) : a;
            const auto c = arity(op)>2 ? read<U>(regs,ins.third,n) : a;
            if constexpr (std::same_as<T,U>) step(op,a,b,dst,c);
            else {
                std::pmr::vector<U> tmp(n,&memory::resource());
                step(op,a,b,std::span<U>(tmp),c);
                for (std::size_t i=0; i<n; ++i) dst[i] = convert_value<T>(tmp[i]);
            }
        } else throw ShapeError("invalid arithmetic register");
    },*regs[ins.left]);
}

std::vector<HostArray> on_device(const TypedProgram& p, std::span<const HostView> inputs,
                                 const Shape& shape, int device) {
    std::vector<gpu::View> src, dst;
    for (const auto& input : inputs) {
        gpu::Array a(device,input.type,input.layout.shape);
        if (is_contiguous(input.layout.shape,input.layout.strides)) a.upload({input.data,a.bytes()});
        else {
            auto packed = allocate(input.type,input.layout.shape);
            const Layout* layout = &input.layout;
            std::visit([&](auto& x) {
                IterationPlan it({&layout,1},x.view().layout());
                for (std::size_t row=0; row<it.blocks(); ++row) {
                    const auto offset = it.offset(0,row);
                    for (std::size_t j=0; j<it.width(); ++j)
                        std::memcpy(x.data()+it.offset(1,row)+j,
                                    input.data+(offset+std::ptrdiff_t(j)*it.step(0))*std::ptrdiff_t(sizeof(*x.data())),
                                    sizeof(*x.data()));
                }
                a.upload(std::as_bytes(x.span()));
            },packed);
        }
        src.emplace_back(std::move(a));
    }
    std::vector<HostArray> results;
    for (auto reg : p.outputs()) {
        dst.emplace_back(gpu::Array(device,p.types()[reg],shape));
        results.push_back(allocate(p.types()[reg],shape));
    }
    gpu::evaluate_into(p,src,dst);
    for (std::size_t i=0; i<results.size(); ++i)
        std::visit([&](auto& a) { dst[i].storage().download(std::as_writable_bytes(a.span())); },results[i]);
    return results;
}
}  // namespace

std::vector<HostArray> execute(const TypedProgram& p, std::span<const HostView> inputs, execution::Context ctx) {
    if (inputs.size()!=p.inputs() || p.outputs().empty()) throw ShapeError("invalid program bindings");
    Shape shape;
    std::vector<const Layout*> layouts;
    for (const auto& v : inputs) {
        if (v.type!=p.types()[layouts.size()]) throw ShapeError("input dtype mismatch");
        shape = broadcast_shape(shape,v.layout.shape);
        layouts.push_back(&v.layout);
    }
    if (ctx.device>=0) return on_device(p,inputs,shape,ctx.device);
    const auto schedule = plan(p,{.split_precision=false});
    const IterationPlan it(layouts,{shape,contiguous_strides(shape)});
    std::vector<HostArray> results;
    for (auto id : p.outputs()) results.push_back(allocate(p.types()[id],shape));
    if (!it.blocks()) return results;
    const auto tile = std::min<std::size_t>(it.width(),2048);
    const auto chunks = 1+(it.width()-1)/tile;
    const auto tasks = it.blocks()*chunks;
    const auto workers = ctx.participants(element_count(shape),tasks);
    execution::parallel_for(workers,workers,[&](std::size_t worker) {
        execution::ScopedContext scope(ctx);
        Registers regs(p.types().size());
        std::array<std::vector<HostArray>,6> free;
        auto pool = [&](std::size_t id) -> auto& {
            const auto t = p.types()[id];
            return free[t==DType::boolean ? 0 : t==DType::int32 ? 1 :
                        2+static_cast<int>(t)-static_cast<int>(DType::float32)];
        };
        auto acquire = [&](std::size_t id) -> HostArray& {
            auto& stack = pool(id);
            if (stack.empty()) regs[id].emplace(allocate(p.types()[id],{tile}));
            else {
                regs[id].emplace(std::move(stack.back()));
                stack.pop_back();
            }
            return *regs[id];
        };
        auto release = [&](std::size_t id) {
            if (!regs[id]) return;
            pool(id).push_back(std::move(*regs[id]));
            regs[id].reset();
        };
        for (auto task=worker; task<tasks; task+=workers) {
            const auto row = task/chunks, start = (task%chunks)*tile;
            const auto n = std::min(tile,it.width()-start);
            auto bind = [&](std::size_t i) {
                if (i>=inputs.size() || regs[i]) return;
                std::visit([&](auto& a) {
                    load(a,inputs[i],it.offset(i,row)+std::ptrdiff_t(start)*it.step(i),it.step(i),n);
                },acquire(i));
            };
            for (const auto& block : schedule.blocks) for (auto i=block.begin; i<block.end; ++i) {
                const auto id = inputs.size()+i;
                if (!schedule.needed[id]) continue;
                const auto& ins = p.code()[i].instruction;
                const std::array args{ins.left,ins.right,ins.third};
                for (unsigned j=0; j<arity(ins.op); ++j) bind(args[j]);
                std::visit([&](auto& a) { run(ins,regs,a.span().first(n)); },acquire(id));
                for (unsigned j=0; j<arity(ins.op); ++j)
                    if (schedule.last_use[args[j]]==i) release(args[j]);
            }
            for (std::size_t i=0; i<results.size(); ++i) {
                bind(p.outputs()[i]);
                std::visit([&](auto& a) {
                    using T = std::remove_cvref_t<decltype(*a.data())>;
                    auto v = read<T>(regs,p.outputs()[i],n);
                    std::copy_n(v.data(),n,a.data()+it.offset(inputs.size(),row)+start);
                },results[i]);
            }
            for (auto id : p.outputs()) release(id);
        }
    });
    return results;
}

}  // namespace radix::tensor
