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
    std::lock_guard lock(d.mutex);
    d.launch(code,args,n,0);
    ++d.stats.copies;
}

void copy_into(const Array& src, const Layout& from, std::size_t start,
               Array& dst, const Layout& to, std::size_t origin) {
    copy_into(View(src,from,start,false),View(dst,to,origin,true));
}

namespace {
// Static CUDA kernels take flat, unbroadcast real operands in argument order.
// Aliases are safe because every lane reads its inputs before writing.
bool try_fixed(Driver& d, const tensor::TypedProgram& p, std::span<const View> inputs,
               const View& dst, std::span<void* const> args, std::size_t count) {
    if (d.api_kind != ApiKind::cuda || p.code().size()!=1 || p.outputs().size()!=1 ||
        p.outputs()[0]!=inputs.size() || (dst.dtype()!=DType::float32 && dst.dtype()!=DType::float64))
        return false;
    const auto ins = p.code()[0].instruction;
    if (!fixed_op(ins.op)) return false;
    auto flat = [&](const View& v) {
        return !v.origin() && v.shape()==dst.shape() && is_contiguous(v.shape(),v.layout().strides);
    };
    if (!flat(dst) || !std::all_of(inputs.begin(),inputs.end(),flat)) return false;
    const auto name = std::string(tensor::info(ins.op).name)+(wide_type(dst.dtype()) ? "_f64" : "_f32");
    std::lock_guard lock(d.mutex);
    void* ordered[]{args[ins.left],args[ins.right],args.back(),args.back()};
    const auto arity = tensor::info(ins.op).arity;
    if (arity==3) ordered[2]=args[ins.third];
    return d.fixed(name,std::span{ordered}.first(arity+1),count,count);
}
// Map global register numbers to the local numbering of one kernel. Live
// values alone cross a block boundary. Queue order permits immediate pool reuse.
void execute_blocks(Driver& d, const tensor::TypedProgram& p, const tensor::ExecutionPlan& schedule,
                    std::span<const View> inputs, std::span<const View> targets, std::size_t n) {
    const auto& shape = targets.front().shape();
    const auto device = inputs.front().device();
    std::vector<std::optional<View>> values(p.types().size());
    std::vector<std::size_t> local(values.size()), final(values.size(),targets.size());
    for (std::size_t i=0; i<inputs.size(); ++i) values[i] = inputs[i];
    for (std::size_t i=0; i<targets.size(); ++i) final[p.outputs()[i]] = i;

    for (const auto& block : schedule.blocks) {
        std::vector<DType> types;
        std::vector<View> src, dst;
        std::vector<void*> args;
        for (auto id : block.inputs) {
            local[id] = src.size();
            src.push_back(*values[id]);
            args.push_back(Access::get(src.back().storage()));
            types.push_back(p.types()[id]);
        }
        tensor::TypedProgram kernel(std::move(types));
        for (auto i=block.begin; i<block.end; ++i) {
            const auto id = inputs.size()+i;
            if (!schedule.needed[id]) continue;
            const auto& [op,t] = p.code()[i];
            const auto arity = tensor::arity(op.op);
            local[id] = kernel.append({op.op,local[op.left],arity>1 ? local[op.right] : 0,
                                                           arity>2 ? local[op.third] : 0},t);
        }
        for (auto id : block.outputs) {
            kernel.output(local[id]);
            values[id] = final[id]<targets.size() ? targets[final[id]] : View(Array(device,p.types()[id],shape));
            dst.push_back(*values[id]);
            args.push_back(Access::get(dst.back().storage()));
        }
        if (block.conversion) {
            // Precision-changing casts are the only two-width kernels.
            const auto& a = src.front();
            const View expanded(a.storage(),{shape,broadcast_strides(a.layout(),shape)},a.origin(),false);
            const auto& out = dst.front();
            if (!out.origin() && is_contiguous(shape,out.layout().strides))
                submit(d,source::cast(d.api_kind,expanded,out.dtype()),args,n);
            else copy_into(View(convert(expanded,out.dtype())),out);
        } else if (!try_fixed(d,kernel,src,dst.front(),args,n))
            submit(d,source::program(d.api_kind,kernel,src,dst),args,n);
        for (auto id : block.inputs)
            if (schedule.last_use[id]<block.end) values[id].reset();
    }
    // Multiple outputs can reference one register. Input results and repeated
    // destinations are copied only after every block has consumed its inputs.
    for (std::size_t i=0; i<targets.size(); ++i) {
        const auto id = p.outputs()[i];
        if (id>=inputs.size() && i==final[id]) continue;
        const auto& a = *values[id];
        copy_into(View(a.storage(),{shape,broadcast_strides(a.layout(),shape)},a.origin(),false),targets[i]);
    }
}
}  // namespace

tensor::Limits limits(int device) {
    return {.buffers=driver(device).api_kind==ApiKind::metal ? 31u : 64u};
}

tensor::ExecutionPlan execution_plan(int device, const tensor::TypedProgram& p) {
    const auto& d = driver(device);
    auto schedule = tensor::plan(p,limits(device));
    for (std::size_t i=0; i<p.types().size(); ++i) {
        if (!schedule.needed[i]) continue;
        if (wide_type(p.types()[i]) && !d.desc.fp64) throw std::invalid_argument("FP64 unavailable");
        if (i<p.inputs()) continue;
        const auto& [ins,type] = p.code()[i-p.inputs()];
        if (tensor::conversion(ins.op)) continue;
        auto c = capability(device,ins.op,type);
        if (!c.supported) throw std::invalid_argument(std::string(c.reason));
    }
    return schedule;
}

void evaluate_into(const tensor::TypedProgram& p, std::span<const View> inputs, std::span<const View> outputs) {
    if (inputs.size()!=p.inputs() || outputs.empty() || outputs.size()!=p.outputs().size())
        throw ShapeError("incorrect GPU input or output count");
    const auto device = inputs.front().device();
    auto& d = driver(device);
    Shape shape;
    for (std::size_t i=0; i<inputs.size(); ++i) {
        const auto& v = inputs[i];
        if (v.device()!=device || v.dtype()!=p.types()[i]) throw ShapeError("invalid GPU input");
        shape = broadcast_shape(shape,v.shape());
    }
    const auto schedule = execution_plan(device,p);
    const bool stage_alias = schedule.blocks.size()!=1 ||
        std::any_of(p.outputs().begin(),p.outputs().end(),[&](auto reg) { return reg<inputs.size(); });
    std::vector<View> targets;
    for (std::size_t i=0; i<outputs.size(); ++i) {
        const auto& v = outputs[i];
        if (v.device()!=device || !v.writable() || v.shape()!=shape || v.dtype()!=p.types()[p.outputs()[i]])
            throw ShapeError("invalid GPU destination");
        for (const auto& other : outputs.first(i))
            if (v.overlaps(other)) throw ShapeError("overlapping GPU outputs");
        const bool stage = std::any_of(inputs.begin(), inputs.end(), [&](const View& src) {
            return v.overlaps(src) && (stage_alias || !v.identical(src));
        });
        targets.push_back(stage ? View(Array(device,v.dtype(),shape)) : v);
    }
    const auto n = element_count(shape);
    if (!n) return;
    execute_blocks(d,p,schedule,inputs,targets,n);
    for (std::size_t i=0; i<outputs.size(); ++i)
        if (!targets[i].identical(outputs[i])) copy_into(targets[i],outputs[i]);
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
    if (!result.bytes()) return result;
    auto& d = driver(src.device());
    void* args[]{Access::get(plan.length() ? src.storage() : result),Access::get(result)};
    submit(d,source::mask(d.api_kind,plan,src.origin(),every),args,plan.rows());
    return result;
}

}  // namespace radix::gpu
