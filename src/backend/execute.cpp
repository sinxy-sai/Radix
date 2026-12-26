#include "dialect.hpp"
#include <algorithm>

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
    const bool custom = complex_type(type) || spec.real_symbol.starts_with("rdx_") ||
        (lang.special && (op <= Operation::multiply || op == Operation::multiply_add ||
                          op == Operation::cbrt || op == Operation::nextafter || op == Operation::ieee_remainder ||
                          op == Operation::log1p || op == Operation::expm1 || op == Operation::hypot));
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
    return origin_ + hi >= b.origin_ + other_lo && b.origin_ + other_hi >= origin_ + lo;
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
    using tensor::Operation;
    if (d.api_kind != ApiKind::cuda || p.code().size()!=1 || p.outputs().size()!=1 ||
        p.outputs()[0]!=inputs.size() || (dst.dtype()!=DType::float32 && dst.dtype()!=DType::float64))
        return false;
    const auto ins = p.code()[0].instruction;
    if (ins.op > Operation::divide && ins.op != Operation::multiply_add && ins.op != Operation::fma) return false;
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
// A generated math library has one component precision. Keep all casts
// and their rounding points explicit when the program spans both widths.
// Intermediate registers stay on device and no output is exposed until all
// reads finish, including programs that return an input in another slot.
void mixed_program(const tensor::TypedProgram& p, std::span<const View> inputs,
                   std::span<const View> outputs) {
    std::vector<View> regs(inputs.begin(),inputs.end());
    const auto device = inputs.front().device();
    for (const auto& [ins,compute] : p.code()) {
        if (ins.op==tensor::Operation::cast) {
            regs.emplace_back(convert(regs[ins.left],compute));
            continue;
        }
        const auto arity = tensor::conversion(ins.op) ? 1u : tensor::info(ins.op).arity;
        const std::array indices{ins.left,ins.right,ins.third};
        Shape shape;
        std::vector<View> args;
        std::vector<DType> types;
        for (unsigned j=0; j<arity; ++j) {
            const auto& v = regs[indices[j]];
            shape = broadcast_shape(shape,v.shape());
            args.push_back(v);
            types.push_back(v.dtype());
        }
        tensor::TypedProgram step(std::move(types));
        step.output(step.append({ins.op,0,arity>1 ? 1u : 0u,arity>2 ? 2u : 0u},compute));
        View dst(Array(device,p.types()[regs.size()],shape));
        evaluate_into(step,args,{&dst,1});
        regs.push_back(dst);
    }
    const auto& shape = outputs.front().shape();
    std::vector<View> results;
    for (auto id : p.outputs()) {
        const auto& v = regs[id];
        View expanded(v.storage(),{shape,broadcast_strides(v.layout(),shape)},v.origin(),false);
        if (id < inputs.size()) {
            View snapshot(Array(device,v.dtype(),shape));
            copy_into(expanded,snapshot);
            results.push_back(snapshot);
        } else results.push_back(expanded);
    }
    for (std::size_t i=0; i<outputs.size(); ++i) copy_into(results[i],outputs[i]);
}
}  // namespace

void evaluate_into(const tensor::TypedProgram& p, std::span<const View> inputs, std::span<const View> outputs) {
    if (inputs.size()!=p.inputs() || outputs.empty() || outputs.size()!=p.outputs().size())
        throw ShapeError("incorrect GPU input or output count");
    const auto device = inputs.front().device();
    auto& d = driver(device);
    Shape shape;
    std::vector<void*> args;
    for (std::size_t i=0; i<inputs.size(); ++i) {
        const auto& v = inputs[i];
        if (v.device()!=device || v.dtype()!=p.types()[i]) throw ShapeError("invalid GPU input");
        shape = broadcast_shape(shape,v.shape());
        args.push_back(Access::get(v.storage()));
    }
    for (const auto& [ins,type] : p.code()) {
        if (wide_type(type) && !d.desc.fp64) throw std::invalid_argument("FP64 unavailable");
        if (tensor::conversion(ins.op)) continue;
        auto c = capability(device,ins.op,type);
        if (!c.supported) throw std::invalid_argument(std::string(c.reason));
    }
    std::vector<View> targets;
    for (std::size_t i=0; i<outputs.size(); ++i) {
        const auto& v = outputs[i];
        if (v.device()!=device || !v.writable() || v.shape()!=shape || v.dtype()!=p.types()[p.outputs()[i]])
            throw ShapeError("invalid GPU destination");
        for (const auto& other : outputs.first(i))
            if (v.overlaps(other)) throw ShapeError("overlapping GPU outputs");
        const bool stage = std::any_of(inputs.begin(), inputs.end(), [&](const View& src) {
            return v.overlaps(src) && !v.identical(src);
        });
        targets.push_back(stage ? View(Array(device,v.dtype(),shape)) : v);
        args.push_back(Access::get(targets.back().storage()));
    }
    const auto n = element_count(shape);
    if (!n) return;
    const auto& types=p.types();
    const bool mixed=std::any_of(types.begin(),types.end(),wide_type) &&
        std::any_of(types.begin(),types.end(),[](DType t) { return t==DType::float32 || t==DType::complex64; });
    if (mixed) return mixed_program(p,inputs,outputs);
    if (!try_fixed(d,p,inputs,targets.front(),args,n))
        submit(d,source::program(d.api_kind,p,inputs,targets),args,n);
    for (std::size_t i=0; i<outputs.size(); ++i)
        if (!targets[i].identical(outputs[i])) copy_into(targets[i],outputs[i]);
}

// Adapt the homogeneous C++ array API at this boundary only. Its masks and
// components are stored in the computation type, including complex values.
Array evaluate(const tensor::Program& p, std::span<const Array> inputs) {
    if (inputs.size()!=p.inputs()) throw ShapeError("incorrect GPU input count");
    const auto type = inputs.front().dtype();
    if (type<DType::float32) throw std::invalid_argument("invalid expression computation type");
    p.validate_domain(complex_type(type));
    Shape shape;
    std::vector<View> views;
    std::vector<std::size_t> regs;
    tensor::TypedProgram plan(std::vector<DType>(inputs.size(),type));
    for (const auto& a : inputs) {
        shape = broadcast_shape(shape,a.shape());
        views.emplace_back(a);
        regs.push_back(regs.size());
    }
    auto cast = [&](std::size_t reg,DType t) {
        return plan.types()[reg]==t ? reg : plan.append({tensor::Operation::cast,reg,0},t);
    };
    for (const auto& ins : p.code()) {
        const auto& spec = tensor::info(ins.op);
        const auto compute = spec.rule==tensor::ResultRule::logical ? DType::boolean : type;
        const auto sig = tensor::signature(ins.op,compute);
        const auto x = cast(regs[ins.left],sig.operands[0]);
        auto y = x;
        if (spec.arity>1) {
            const auto rhs = regs[ins.right];
            const auto t = plan.types()[rhs];
            // The homogeneous API stores even integer exponents in floating
            // registers. A normal cast can turn a large positive power negative.
            y = spec.rule==tensor::ResultRule::scale && (t==DType::float32 || t==DType::float64)
                ? plan.append({tensor::Operation::scale_exponent,rhs,0},DType::int32)
                : cast(rhs,sig.operands[1]);
        }
        const auto z = spec.arity>2 ? cast(regs[ins.third],sig.operands[2]) : x;
        regs.push_back(plan.append({ins.op,x,y,z},compute));
    }
    plan.output(cast(regs.back(),type));
    Array result(inputs.front().device(),type,shape);
    const View dst(result);
    evaluate_into(plan,views,{&dst,1});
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
