#include <radix/tensor.hpp>
#include <radix/linalg.hpp>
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

HostArray packed(const HostView& v);

std::vector<HostArray> on_device(const Executable& exe, std::span<const HostView> inputs) {
    const auto device=exe.device();
    const auto& p=exe.program();
    std::vector<gpu::View> src;
    std::vector<std::optional<gpu::View>> bindings;
    for (auto input : inputs) {
        const auto shape=compact_shape(input.layout);
        gpu::Array a(device,input.type,shape);
        auto logical=stored_as(input.layout.shape,shape);
        input.layout.shape=shape;
        if (is_contiguous(shape,input.layout.strides)) a.upload({input.data,a.bytes()});
        else {
            auto data=packed(input);
            std::visit([&](auto& x){ a.upload(std::as_bytes(x.span())); },data);
        }
        src.emplace_back(std::move(a),std::move(logical),0,false);
        bindings.emplace_back(src.back());
    }
    const auto n=p.outputs().size();
    gpu::BoundPlan plan(std::make_shared<Executable>(exe),std::move(bindings),
                        std::vector<std::optional<gpu::View>>(n),{},std::vector<bool>(n,true));
    std::vector<HostArray> results;
    results.reserve(n);
    std::vector<std::span<std::byte>> buffers;
    for (auto reg : p.outputs()) {
        results.push_back(allocate(p.types()[reg],exe.schedule().shapes[reg]));
        std::visit([&](auto& a){ buffers.push_back(std::as_writable_bytes(a.span())); },results.back());
    }
    auto dst=plan.run_mixed(src,buffers);
    for (std::size_t i=0; i<n; ++i) if (dst[i]) dst[i]->storage().download(buffers[i]);
    return results;
}

std::vector<HostArray> execute_tile(const Block& block, std::span<const HostView> inputs,
                                    execution::Context ctx, const Shape& shape) {
    const auto& p=*block.kernel;
    std::vector<Strides> mapped;
    for (std::size_t i=0; i<inputs.size(); ++i)
        mapped.push_back(block.map_input(i,inputs[i].layout.strides));
    const IterationPlan it(shape,std::move(mapped));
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
            for (std::size_t i=0; i<p.code().size(); ++i) {
                const auto id = inputs.size()+i;
                const auto& ins = p.code()[i].instruction;
                const std::array args{ins.left,ins.right,ins.third};
                for (unsigned j=0; j<arity(ins.op); ++j) bind(args[j]);
                std::visit([&](auto& a) { run(ins,regs,a.span().first(n)); },acquire(id));
                for (unsigned j=0; j<arity(ins.op); ++j)
                    if (block.last_use[args[j]]==i) release(args[j]);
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

// A HostView points at logical element zero, which can be the last element
// of the backing allocation. Preserve its signed strides for reductions.
template<Scalar T>
ArrayView<const T> view_of(const HostView& v) {
    const auto& [shape,strides]=v.layout;
    const auto [lo,hi]=offset_range(shape,strides);
    const auto* ptr=reinterpret_cast<const T*>(v.data);
    return {{lo ? ptr+lo : ptr,static_cast<std::size_t>(hi-lo+1)},shape,strides,static_cast<std::size_t>(-lo)};
}

HostArray packed(const HostView& v) {
    auto result=allocate(v.type,v.layout.shape);
    const Layout* layout=&v.layout;
    std::visit([&](auto& a) {
        using T=std::remove_cvref_t<decltype(*a.data())>;
        IterationPlan it({&layout,1},a.view().layout());
        for (std::size_t row=0; row<it.blocks(); ++row) {
            for (std::size_t j=0; j<it.width(); ++j) {
                const auto offset=it.offset(0,row)+std::ptrdiff_t(j)*it.step(0);
                auto& value=a.data()[it.offset(1,row)+j];
                std::memcpy(&value,v.data+offset*std::ptrdiff_t(sizeof(T)),sizeof(T));
                if constexpr (std::same_as<T,Mask>) value=value==Mask::no ? Mask::no : Mask::yes;
            }
        }
    },result);
    return result;
}

template<Scalar T>
HostArray collect(const TypedInstruction& step, const HostView& x, const HostView& y, const Shape& shape) {
    const auto op=step.instruction.op;
    if (op<=Operation::norm) {
        const auto reduction=static_cast<Reduction>(int(op)-int(Operation::sum));
        if constexpr (!Real<T>) {
            if (op==Operation::norm) {
                // Flatten the two components into the same scaled norm.
                using R=typename T::value_type;
                auto dims=x.layout.shape;
                auto axes=step.axes;
                if (axes) {
                    for (auto& i:*axes) if (i<0) i+=std::ptrdiff_t(dims.size());
                    axes->push_back(std::ptrdiff_t(dims.size()));
                }
                dims.push_back(2);
                auto steps=x.layout.strides;
                for (auto& stride:steps) stride=stride_product(stride,2);
                steps.push_back(1);
                const auto [lo,hi]=offset_range(dims,steps);
                const auto* base=reinterpret_cast<const R*>(x.data);
                ArrayView<const R> parts({lo ? base+lo : base,static_cast<std::size_t>(hi-lo+1)},
                                         dims,steps,static_cast<std::size_t>(-lo));
                ReductionPlan plan(parts.layout(),axes,step.keepdims);
                Array<R> result(shape);
                reduce_into<R>(ArrayView<R>(result.span(),plan.shape()),parts,reduction,plan);
                return result;
            }
        }
        return radix::reduce(view_of<T>(x),reduction,step.axes,step.keepdims);
    }
    auto a=view_of<T>(x), b=view_of<T>(y);
    if constexpr (Real<T>) {
        if (op==Operation::matvec) return linalg::matvec<T>(a,b);
        if (op==Operation::matmul) return linalg::matmul<T>(a,b);
        Array<T> result(shape);
        result.data()[0]=linalg::dot<T>(a,b);
        return result;
    } else {
        Array<T> result(shape);
        using R=typename T::value_type;
        if (op==Operation::matmul) tensor::matmul<R>(a,b,result.view());
        else result.data()[0]=tensor::dot<R>(a,b,op==Operation::vdot);
        return result;
    }
}

HostArray host_collective(const TypedInstruction& step, const HostView& x, const HostView& y, const Shape& shape) {
    if (step.compute==DType::boolean) {
        const bool every=step.instruction.op==Operation::all;
        const ReductionPlan plan(x.layout,step.axes,step.keepdims);
        Array<Mask> result(shape);
        plan.visit(1,[&](std::size_t row) {
            bool value=every;
            for (std::size_t i=0; i<plan.length() && value==every; ++i)
                value=x.data[plan.base(row)+plan.offset(i)]!=std::byte{};
            result.data()[row]=value ? Mask::yes : Mask::no;
        });
        return result;
    }
    switch (step.compute) {
        case DType::float32: return collect<float>(step,x,y,shape);
        case DType::float64: return collect<double>(step,x,y,shape);
        case DType::complex64: return collect<Complex<float>>(step,x,y,shape);
        case DType::complex128: return collect<Complex<double>>(step,x,y,shape);
        default: throw ShapeError("invalid collective type");
    }
}
}  // namespace

std::vector<HostArray> execute(const Executable& exe, std::span<const HostView> inputs, execution::Context ctx) {
    const auto& p=exe.program();
    const auto& s=exe.schedule();
    if (inputs.size()!=p.inputs()) throw ShapeError("incorrect input count");
    for (std::size_t i=0; i<inputs.size(); ++i) {
        if (inputs[i].type!=p.types()[i] || inputs[i].layout.shape!=s.shapes[i])
            throw ShapeError("host binding does not match plan");
    }
    if (exe.device()>=0) return on_device(exe,inputs);
    ctx.device=-1;
    execution::ScopedContext scope(ctx);
    std::vector<Layout> layouts;
    for (const auto& input:inputs) layouts.push_back(input.layout);
    const auto storage=bind_storage(s,layouts);
    Registers owned(p.types().size());
    auto get = [&](std::size_t id) {
        if (id<inputs.size()) return inputs[id];
        auto view=std::visit([](auto& a){ return HostView(a.view()); },*owned[id]);
        view.layout=storage.layouts[id];
        return view;
    };
    for (const auto& b:s.blocks) {
        const auto& shape=storage.storage[b.outputs.front()];
        if (collective(b.kind)) {
            const auto& step=p.code()[s.order[b.begin]];
            const auto& ins=step.instruction;
            owned[b.outputs.front()]=host_collective(step,get(ins.left),get(arity(ins.op)==2 ? ins.right : ins.left),shape);
        } else {
            std::vector<HostView> src;
            for (auto id:b.inputs) src.push_back(get(id));
            auto outputs=execute_tile(b,src,ctx,shape);
            for (std::size_t i=0; i<b.outputs.size(); ++i) owned[b.outputs[i]]=std::move(outputs[i]);
        }
        for (auto i:b.inputs) if (s.last_use[i]<b.end) owned[i].reset();
    }
    std::vector<HostArray> results;
    std::vector<std::size_t> refs(p.types().size());
    for (auto id:p.outputs()) ++refs[id];
    for (auto id:p.outputs()) {
        if (id<inputs.size()) results.push_back(packed(inputs[id]));
        else if (--refs[id]) results.push_back(*owned[id]);
        else results.push_back(std::move(*owned[id]));
    }
    return results;
}

std::vector<HostArray> execute(const TypedProgram& p, std::span<const HostView> inputs, execution::Context ctx) {
    std::vector<Shape> shapes;
    for (const auto& v:inputs) shapes.push_back(v.layout.shape);
    auto exe=ctx.device>=0 ? gpu::compile(ctx.device,p,std::move(shapes)) :
                            Executable(p,std::move(shapes),{.split_precision=false});
    return execute(exe,inputs,ctx);
}

}  // namespace radix::tensor
