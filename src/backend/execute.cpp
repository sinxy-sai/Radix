#include <radix/core/memory.hpp>
#include "dialect.hpp"
#include <algorithm>
#include <numeric>
#include <sstream>

namespace radix::gpu {

Statistics statistics(int device) {
    auto& d = driver(device);
    std::lock_guard lock(d.mutex);
    return d.stats;
}

Capability capability(int device, tensor::Operation op, DType type) {
    using tensor::Operation;
    using tensor::ResultRule;
    const auto& d = driver(device);
    if (op < Operation::add || op >= Operation::count) return {false,"unknown operation",{}};
    const auto& spec = tensor::info(op);
    if (wide_type(type) && !d.desc.fp64) return {false,"FP64 unavailable",{}};
    if (op == Operation::divide && type == DType::float32 && !d.desc.accurate_divide)
        return {false,"correctly rounded FP32 division unavailable",{}};
    if (type == DType::boolean && spec.rule == ResultRule::predicate) type = DType::float32;
    if (spec.rule==ResultRule::logical && type!=DType::boolean)
        return {false,"boolean mask required",{}};
    if (spec.domain == tensor::Domain::real && complex_type(type)) return {false,"real inputs required",{}};
    if (spec.domain == tensor::Domain::complex && !complex_type(type)) return {false,"complex inputs required",{}};
    if (type > DType::complex128 || (type < DType::float32 &&
        !(type == DType::boolean && (spec.rule == ResultRule::logical || spec.rule == ResultRule::select))))
        return {false,"specify floating computation dtype after promotion",{}};
    const auto& lang = source::dialect(d.api_kind);
    std::ostringstream probe;
    const bool custom = complex_type(type) || spec.real_symbol.starts_with("rdx_") ||
        (lang.special && lang.special(probe,op,"x","y","z"));
    return {true,{},custom ? "library" : spec.real_symbol.empty() ? "operator" : "builtin"};
}

Capability capability(int device, std::string_view name, DType type) {
    const auto op=tensor::canonical_operation(name,type);
    if (op!=tensor::Operation::none) return capability(device,op,type);
    const auto& d=driver(device).desc;
    if (wide_type(type) && !d.fp64) return {false,"FP64 unavailable",{}};
    const bool floating=type>=DType::float32 && type<=DType::complex128;
    if (!floating && type!=DType::boolean && type!=DType::int32)
        return {false,"unsupported device storage",{}};
    if (name=="asarray" || name=="empty" || name=="copy" || name=="zeros" || name=="ones" || name=="full")
        return {true,{},"storage"};
    if (name=="all" || name=="any")
        return type==DType::boolean ? Capability{true,{},"reduction","host"} :
                                     Capability{false,"boolean mask required",{}};
    const bool dot=name=="dot" || name=="vdot";
    const bool matrix=name=="matmul" || name=="matvec";
    const bool ordered=name=="min" || name=="max";
    if (!ordered && !dot && !matrix && name!="sum" && name!="mean" && name!="prod" && name!="norm")
        return {false,"unknown operation",{}};
    if (!floating) return {false,"floating computation required",{}};
    if (complex_type(type) && (ordered || name=="matvec")) return {false,"real inputs required",{}};
    if (matrix) return {true,{},"product","device","conditional"};
    if (dot) return {true,{},"product","host","finalize"};
    return {true,{},"reduction","host",name=="sum" ? "finalize" : "none"};
}

namespace {
bool fixed_op(tensor::Operation op) {
    using tensor::Operation;
    return op<=Operation::divide || op==Operation::multiply_add || op==Operation::fma;
}
}

std::string_view route(int device, std::string_view name, DType type, bool flat) {
    const auto& d = driver(device);
    if (d.api_kind==ApiKind::cuda) {
        const bool real = type==DType::float32 || type==DType::float64;
        const auto op = tensor::canonical_operation(name,type);
        if (flat && real && (fixed_op(op) || name=="dot" || name=="vdot") &&
            statistics(device).cuda_static) return "cuda_static";
        return "nvrtc";
    }
    return d.desc.backend;
}

bool supports(int device, tensor::Operation op, DType type) {
    return capability(device,op,type).supported;
}

View::View(Array storage)
    : View(storage, {storage.shape(),contiguous_strides(storage.shape())}, 0, true) {}

View::View(Array storage, Layout layout, std::size_t origin, bool writable)
    : storage_(std::move(storage)), layout_(std::move(layout)), origin_(origin), writable_(writable) {
    const auto [lo,hi] = offset_range(shape(),layout_.strides);
    const auto n = element_count(storage_.shape());
    if (origin > n || (hi >= 0 && (static_cast<std::size_t>(-lo) > origin ||
                                    static_cast<std::size_t>(hi) >= n-origin)))
        throw ShapeError("device view exceeds storage");
    if (writable && !non_overlapping(shape(),layout_.strides)) throw ShapeError("overlapping device output");
}

bool View::identical(const View& b) const {
    return Access::get(storage_) == Access::get(b.storage_) && origin_ == b.origin_ &&
           shape() == b.shape() && layout_.strides == b.layout_.strides;
}

bool View::overlaps(const View& b) const {
    if (Access::get(storage_) != Access::get(b.storage_) || !element_count(shape()) || !element_count(b.shape()))
        return false;
    const auto [lo,hi] = offset_range(shape(),layout_.strides);
    const auto [other_lo,other_hi] = offset_range(b.shape(),b.layout_.strides);
    if (origin_ + hi < b.origin_ + other_lo || b.origin_ + other_hi < origin_ + lo) return false;
    // A common stride divisor separates interleaved columns even when the
    // bounding intervals overlap. Retain the conservative answer otherwise.
    std::size_t divisor = 0;
    for (const auto* view : {this,&b}) {
        for (std::size_t i=0; i<view->shape().size(); ++i) if (view->shape()[i]>1) {
            const auto stride = view->layout().strides[i];
            const auto magnitude = stride<0 ? std::size_t(0)-std::size_t(stride) : std::size_t(stride);
            divisor = std::gcd(divisor,magnitude);
        }
    }
    return !divisor || origin_%divisor==b.origin_%divisor;
}

void copy_into(const View& src, const View& dst) {
    if (!dst.writable() || src.device()!=dst.device() || src.dtype()!=dst.dtype() || src.shape()!=dst.shape())
        throw ShapeError("copy requires matching views and a writable destination");
    const auto n = element_count(src.shape());
    if (!n || src.identical(dst)) return;
    if (src.overlaps(dst)) {
        View tmp(Array(src.device(),src.dtype(),src.shape()));
        copy_into(src,tmp);
        copy_into(tmp,dst);
        return;
    }
    auto& d = driver(src.device());
    void* args[]{Access::get(src.storage()),Access::get(dst.storage())};
    const auto code = source::copy(d.api_kind,src.dtype(),src.layout(),src.origin(),dst.layout(),dst.origin());
    submit(d,code,args,n);
    std::lock_guard lock(d.mutex);
    ++d.stats.copies;
}

void copy_into(const Array& src, const Layout& from, std::size_t start,
               Array& dst, const Layout& to, std::size_t origin) {
    copy_into(View(src,from,start,false),View(dst,to,origin,true));
}

namespace {
// Static CUDA kernels take flat, unbroadcast real operands in argument order.
// Aliases are safe because every lane reads its inputs before writing.
bool try_fixed(Driver& d, const tensor::TypedProgram& p, const View& dst,
               std::span<void* const> args, std::size_t count) {
    const auto ins=p.code().front().instruction;
    const auto name = std::string(tensor::info(ins.op).name)+(wide_type(dst.dtype()) ? "_f64" : "_f32");
    std::lock_guard lock(d.mutex);
    void* ordered[]{args[ins.left],args[ins.right],args.back(),args.back()};
    const auto arity = tensor::info(ins.op).arity;
    if (arity==3) ordered[2]=args[ins.third];
    return d.fixed(name,std::span{ordered}.first(arity+1),count,count);
}
using tensor::Operation;
using Slot = std::optional<View>;

void check_support(int device, const tensor::TypedProgram& p, const tensor::ExecutionPlan& schedule) {
    const auto& d = driver(device);
    for (std::size_t i=0; i<p.types().size(); ++i) {
        if (!schedule.needed[i]) continue;
        if (wide_type(p.types()[i]) && !d.desc.fp64) throw std::invalid_argument("FP64 unavailable");
        if (i<p.inputs()) continue;
        const auto& step = p.code()[i-p.inputs()];
        const auto op = step.instruction.op;
        if (tensor::conversion(op)) continue;
        auto c = tensor::collective(op) ? capability(device,tensor::collective_name(op),step.compute)
                                        : capability(device,op,step.compute);
        if (!c.supported) throw std::invalid_argument(std::string(c.reason));
    }
}

View column(const View& a) {
    return View(a.storage(),{{a.shape()[0],1},{a.layout().strides[0],0}},a.origin(),a.writable());
}

void run_mask(const ReductionPlan& plan, const View& src, bool every, const View& dst) {
    if (!plan.rows()) return;
    auto& d=driver(src.device());
    void* args[]{Access::get(plan.length() ? src.storage() : dst.storage()),Access::get(dst.storage())};
    submit(d,source::mask(d.api_kind,plan,src.origin(),every),args,plan.rows());
}

void run_collective(const BoundBlock& block, const tensor::TypedInstruction& step,
                    const std::vector<Slot>& values, const View& dst) {
    const auto& work=block.work;
    const auto& ins=step.instruction;
    const auto& a=*values[ins.left];
    if (ins.op<=Operation::norm) {
        const auto reduction=static_cast<Reduction>(int(ins.op)-int(Operation::sum));
        run_reduction(work,*block.reduction,a,reduction,dst);
    } else if (ins.op<=Operation::any) {
        if (work.staged) {
            const View tmp(Array(a.device(),DType::boolean,dst.shape()));
            run_mask(*block.reduction,a,ins.op==Operation::all,tmp);
            copy_into(tmp,dst);
        } else run_mask(*block.reduction,a,ins.op==Operation::all,dst);
    } else if (ins.op<=Operation::vdot) {
        std::array<std::byte,16> scalar;
        auto bytes=std::span{scalar}.first(width(a.dtype()));
        run_dot(work,a,*values[ins.right],bytes,ins.op==Operation::vdot);
        if (dst.storage().bytes()==bytes.size()) {
            auto storage=dst.storage();
            storage.upload(bytes);
        } else {
            Array temp(a.device(),a.dtype(),{});
            temp.upload(bytes);
            copy_into(View(temp),dst);
        }
    } else if (ins.op==Operation::matvec)
        run_matrix(work,a,column(*values[ins.right]),column(dst));
    else run_matrix(work,a,*values[ins.right],dst);
}

std::size_t add_bytes(std::size_t a, std::size_t b) {
    if (a>std::numeric_limits<std::size_t>::max()-b) throw ShapeError("workspace size overflow");
    return a+b;
}
}  // namespace

tensor::Limits limits(int device) {
    return {.buffers=driver(device).api_kind==ApiKind::metal ? 31u : 64u};
}

tensor::ExecutionPlan execution_plan(int device, const tensor::TypedProgram& p) {
    auto budget = limits(device);
    --budget.buffers;
    auto schedule = tensor::plan(p,budget);
    check_support(device,p,schedule);
    return schedule;
}

tensor::Executable compile(int device, const tensor::TypedProgram& p, std::vector<Shape> shapes) {
    auto budget = limits(device);
    --budget.buffers; // One runtime metadata buffer per dynamic kernel.
    tensor::Executable exe(p,std::move(shapes),budget,device);
    check_support(device,p,exe.schedule());
    return exe;
}

Binding bind(const tensor::Executable& exe, std::span<const Slot> inputs, std::span<const Slot> outputs) {
    const auto device=exe.device();
    const auto& p=exe.program();
    const auto& s=exe.schedule();
    if (device<0 || inputs.size()!=p.inputs() || outputs.size()!=p.outputs().size())
        throw ShapeError("invalid GPU plan bindings");
    std::vector<const View*> physical(p.types().size());
    auto validate = [&](std::size_t id, const View& v) {
        if (v.device()!=device || v.dtype()!=p.types()[id] || v.shape()!=s.shapes[id])
            throw ShapeError("GPU binding does not match plan");
    };
    auto bytes = [&](std::size_t id) {
        return memory::checked_product(element_count(s.shapes[id]),width(p.types()[id]));
    };
    for (std::size_t i=0; i<inputs.size(); ++i) if (inputs[i]) {
        validate(i,*inputs[i]);
        physical[i]=&*inputs[i];
    }
    Binding result;
    result.final.resize(p.types().size(),outputs.size());
    std::size_t live=0;
    const bool stage_alias=s.blocks.size()!=1 || tensor::collective(s.blocks.front().kind) ||
        std::any_of(p.outputs().begin(),p.outputs().end(),[&](auto reg) { return reg<p.inputs(); });
    for (std::size_t i=0; i<outputs.size(); ++i) {
        const auto id=p.outputs()[i];
        result.final[id]=i;
        if (id>=p.inputs()) physical[id]=nullptr; // last destination owns this register
        if (!outputs[i]) continue;
        const auto& v=*outputs[i];
        validate(id,v);
        if (!v.writable()) throw ShapeError("read-only GPU destination");
        for (const auto& other:outputs.first(i))
            if (other && v.overlaps(*other)) throw ShapeError("overlapping GPU outputs");
        if (std::any_of(inputs.begin(),inputs.end(),[&](const Slot& src) {
            return src && v.overlaps(*src) && (stage_alias || !v.identical(*src));
        })) {
            result.staged.push_back(i);
            live=add_bytes(live,bytes(id));
        } else if (id>=p.inputs()) physical[id]=&v;
    }
    result.temporary_bytes=live;
    auto flat = [&](std::size_t id) {
        const auto* v=physical[id];
        return !v || (!v->origin() && is_contiguous(v->shape(),v->layout().strides));
    };
    auto layout = [&](std::size_t reg) {
        if (physical[reg]) return physical[reg]->layout();
        return Layout{s.shapes[reg],contiguous_strides(s.shapes[reg])};
    };
    for (const auto& b:s.blocks) {
        const auto id=b.outputs.front();
        const auto& shape=s.shapes[id];
        const auto& step=p.code()[b.begin];
        const auto& ins=step.instruction;
        const auto& a=s.shapes[ins.left];
        const auto t=step.compute;
        const bool full=flat(id) && (!physical[id] || physical[id]->storage().bytes()==bytes(id));
        auto& bound=result.blocks.emplace_back();
        auto& work=bound.work;
        work.shape=shape;
        if (tensor::collective(b.kind) && b.kind<Operation::dot)
            bound.reduction.emplace(layout(ins.left),step.axes,step.keepdims);
        if (b.kind==Operation::sum) {
            work=sum_work(device,t,*bound.reduction,!full);
        } else if (b.kind==Operation::dot || b.kind==Operation::vdot) {
            work=dot_work(device,t,element_count(a),flat(ins.left) && flat(ins.right));
            if (!full) work.temporary_bytes=std::max(work.temporary_bytes,bytes(id));
        } else if (b.kind==Operation::matmul || b.kind==Operation::matvec) {
            work=matrix_work(device,t,a[0],a[1],b.kind==Operation::matmul ? shape[1] : 1,false);
            work.shape=shape;
        } else if (tensor::collective(b.kind)) {
            work.route=route(device,tensor::collective_name(b.kind),t,false);
            work.staged=!full;
            if (work.staged) work.temporary_bytes=bytes(id);
        } else {
            for (auto reg:b.inputs) {
                const auto strides=b.map_input(bound.inputs.size(),layout(reg).strides);
                bound.inputs.push_back({shape,strides});
            }
            const auto& kernel=*b.kernel;
            const bool direct=kernel.code().size()==1 && flat(id) &&
                std::all_of(b.inputs.begin(),b.inputs.end(),[&](auto i){return flat(i) && s.shapes[i]==shape;});
            work.route=route(device,direct && !tensor::conversion(ins.op) ? tensor::info(ins.op).name :
                              std::string_view("program"),t,direct);
            if (b.conversion && !flat(id)) work.temporary_bytes=bytes(id);
        }
        for (auto i:b.outputs) if (s.last_use[i]!=p.code().size()) live=add_bytes(live,bytes(i));
        result.temporary_bytes=std::max(result.temporary_bytes,add_bytes(live,work.temporary_bytes));
        result.read_bytes=add_bytes(result.read_bytes,work.read_bytes);
        for (auto i:b.inputs) if (i>=p.inputs() && s.last_use[i]<b.end) live-=bytes(i);
    }
    return result;
}

static void run_bound(const tensor::Executable& exe, const Binding& binding,
                      std::span<const View> inputs, std::span<const View> outputs) {
    const auto& p=exe.program();
    const auto& s=exe.schedule();
    const auto& final=binding.final;
    std::vector<Slot> values(inputs.begin(),inputs.end()), destinations(outputs.begin(),outputs.end());
    auto& d=driver(exe.device());
    values.resize(p.types().size());
    for (auto i:binding.staged)
        destinations[i]=View(Array(exe.device(),outputs[i].dtype(),outputs[i].shape()));
    for (std::size_t j=0; j<s.blocks.size(); ++j) {
        const auto& b=s.blocks[j];
        const auto& bound=binding.blocks[j];
        const auto& work=bound.work;
        for (auto id:b.outputs) {
            values[id]=final[id]<outputs.size() ? *destinations[final[id]] :
                View(Array(exe.device(),p.types()[id],s.shapes[id]));
        }
        const auto& out=*values[b.outputs.front()];
        const auto n=element_count(out.shape());
        if (tensor::collective(b.kind)) {
            run_collective(bound,p.code()[b.begin],values,out);
        } else if (n) {
            std::vector<View> src,dst;
            std::vector<void*> args;
            for (auto id:b.inputs) {
                src.emplace_back(values[id]->storage(),bound.inputs[src.size()],values[id]->origin(),false);
                args.push_back(Access::get(src.back().storage()));
            }
            for (auto id:b.outputs) {
                dst.push_back(*values[id]);
                args.push_back(Access::get(dst.back().storage()));
            }
            if (b.conversion) {
                if (!out.origin() && is_contiguous(out.shape(),out.layout().strides))
                    submit(d,source::cast(d.api_kind,src.front(),out.dtype()),args,n);
                else copy_into(View(convert(src.front(),out.dtype())),out);
            } else if (work.route!="cuda_static" || !try_fixed(d,*b.kernel,out,args,n))
                submit(d,source::program(d.api_kind,*b.kernel,src,dst),args,n);
        }
        for (auto id:b.inputs) if (s.last_use[id]<b.end) values[id].reset();
    }
    for (std::size_t i=0; i<outputs.size(); ++i) {
        const auto id=p.outputs()[i];
        if (id<inputs.size() || i!=final[id]) copy_into(*values[id],*destinations[i]);
    }
    for (auto i:binding.staged) copy_into(*destinations[i],outputs[i]);
}

BoundPlan::BoundPlan(std::shared_ptr<const tensor::Executable> exe, std::vector<Slot> inputs,
                     std::vector<Slot> outputs)
    : exe_(std::move(exe)), inputs_(std::move(inputs)), outputs_(std::move(outputs)) {
    if (!exe_) throw ShapeError("missing executable");
    binding_=gpu::bind(*exe_,inputs_,outputs_);
}

std::vector<View> BoundPlan::run(std::span<const View> inputs) const {
    const auto& p=exe_->program();
    const auto& shapes=exe_->schedule().shapes;
    if (inputs.size()!=inputs_.size()) throw ShapeError("incorrect bound input count");
    for (std::size_t i=0; i<inputs.size(); ++i) {
        const auto& v=inputs[i];
        if (inputs_[i]) {
            if (!v.identical(*inputs_[i]) || v.dtype()!=p.types()[i] || v.device()!=exe_->device())
                throw ShapeError("changed resident view requires rebinding");
        } else {
            if (v.device()!=exe_->device() || v.dtype()!=p.types()[i] || v.shape()!=shapes[i] ||
                v.origin() || !is_contiguous(v.shape(),v.layout().strides))
                throw ShapeError("expected a fresh, dense input");
            for (const auto& dst:outputs_) if (dst && v.overlaps(*dst))
                throw ShapeError("fresh input overlaps a bound destination");
        }
    }
    std::vector<View> targets;
    for (std::size_t i=0; i<outputs_.size(); ++i) {
        const auto id=p.outputs()[i];
        if (outputs_[i]) targets.push_back(*outputs_[i]);
        else targets.emplace_back(Array(exe_->device(),p.types()[id],shapes[id]));
    }
    run_bound(*exe_,binding_,inputs,targets);
    return targets;
}

void evaluate_into(const tensor::Executable& exe, std::span<const View> inputs, std::span<const View> outputs) {
    const std::vector<Slot> src(inputs.begin(),inputs.end()), dst(outputs.begin(),outputs.end());
    run_bound(exe,gpu::bind(exe,src,dst),inputs,outputs);
}

void evaluate_into(const tensor::TypedProgram& p, std::span<const View> inputs, std::span<const View> outputs) {
    if (inputs.empty()) throw ShapeError("missing GPU inputs");
    std::vector<Shape> shapes;
    for (const auto& v:inputs) shapes.push_back(v.shape());
    evaluate_into(compile(inputs.front().device(),p,std::move(shapes)),inputs,outputs);
}

Array evaluate(const tensor::Program& p, std::span<const Array> inputs) {
    if (inputs.size()!=p.inputs()) throw ShapeError("incorrect GPU input count");
    const auto type = inputs.front().dtype();
    auto program = p.typed(type);
    Shape shape;
    std::vector<View> views;
    for (const auto& a : inputs) {
        shape = broadcast_shape(shape,a.shape());
        views.emplace_back(a);
    }
    Array result(inputs.front().device(),type,shape);
    const View dst(result);
    evaluate_into(program,views,{&dst,1});
    return result;
}

Array reduce_mask(const View& src, const std::optional<Axes>& axes, bool keep, bool every) {
    if (src.dtype()!=DType::boolean) throw std::invalid_argument("boolean mask required");
    const ReductionPlan plan(src.layout(),axes,keep);
    Array result(src.device(),DType::boolean,plan.shape());
    run_mask(plan,src,every,View(result));
    return result;
}

}  // namespace radix::gpu
