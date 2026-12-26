#include <radix/core/program.hpp>
#include <radix/core/reduction.hpp>
#include <algorithm>

namespace radix::tensor {
namespace {
unsigned width_mask(DType t) {
    if (t==DType::float32 || t==DType::complex64) return 1;
    if (t==DType::float64 || t==DType::complex128) return 2;
    return 0;
}
}

Shape collective_shape(Operation op, const Shape& a, const Shape& b, const AxisList& axes, bool keep) {
    if (!collective(op)) throw ShapeError("unknown array operation");
    if (op<Operation::dot) {
        ReductionPlan reduction({a,contiguous_strides(a)},axes,keep);
        if ((op==Operation::reduce_min || op==Operation::reduce_max) &&
            reduction.rows() && !reduction.length()) throw ShapeError("empty extrema reduction");
        return reduction.shape();
    }
    if (axes || keep) throw ShapeError("products do not accept reduction axes");
    if (op==Operation::vdot) {
        if (element_count(a)!=element_count(b)) throw ShapeError("vdot requires equal lengths");
        return {};
    }
    if (a.size()!=(op==Operation::dot ? 1u : 2u) ||
        b.size()!=(op==Operation::matmul ? 2u : 1u) || a.back()!=b.front())
        throw ShapeError("incompatible product dimensions");
    if (op==Operation::dot) return {};
    if (op==Operation::matvec) return {a.front()};
    return {a.front(),b.back()};
}

Strides Block::map_input(std::size_t slot, const Strides& physical) const {
    auto mapped=input_maps.at(slot);
    if (mapped.size()<physical.size()) throw ShapeError("invalid input rank");
    const auto shift=mapped.size()-physical.size();
    for (std::size_t i=0; i<physical.size(); ++i)
        if (mapped[i+shift]) mapped[i+shift]=physical[i];
    return mapped;
}

static ExecutionPlan partition(const TypedProgram& p, Limits limits, std::vector<Shape> shapes) {
    if (!limits.instructions || limits.buffers < 4 || p.outputs().empty())
        throw ShapeError("invalid execution limits or missing outputs");
    ExecutionPlan result;
    const auto n = p.code().size(), first = p.inputs();
    auto& last = result.last_use;
    auto& needed = result.needed;
    last.resize(p.types().size());
    needed.resize(p.types().size());
    for (auto id : p.outputs()) {
        last[id] = n;
        needed[id] = true;
    }
    // Walking backward also prunes unreachable branches, including their inputs.
    for (auto i=n; i--;) {
        if (!needed[first+i]) continue;
        const auto& op = p.code()[i].instruction;
        const std::array args{op.left,op.right,op.third};
        for (unsigned j=0; j<arity(op.op); ++j) {
            const auto id = args[j];
            needed[id] = true;
            last[id] = std::max(last[id],i);
        }
    }
    if (!shapes.empty()) {
        result.mappings.resize(n);
        for (std::size_t i=0; i<n; ++i) {
            if (!needed[first+i]) { shapes.emplace_back(); continue; }
            const auto& step=p.code()[i];
            const auto& ins=step.instruction;
            const std::array args{ins.left,ins.right,ins.third};
            Shape shape=shapes[ins.left];
            if (collective(ins.op)) {
                shape=collective_shape(ins.op,shape,arity(ins.op)==2 ? shapes[ins.right] : Shape{},
                                       step.axes,step.keepdims);
            } else {
                for (unsigned j=1; j<arity(ins.op); ++j) shape=broadcast_shape(shape,shapes[args[j]]);
                for (unsigned j=0; j<arity(ins.op); ++j) {
                    const auto& a=shapes[args[j]];
                    result.mappings[i].push_back(broadcast_strides({a,contiguous_strides(a)},shape));
                }
            }
            (void)element_count(shape);
            shapes.push_back(std::move(shape));
        }
        result.shapes=std::move(shapes);
    }
    std::vector<bool> seen(first+n);
    std::vector<std::size_t> local(first+n);
    std::size_t live = 0;
    for (std::size_t i=0; i<n;) {
        if (!needed[first+i]) { ++i; continue; }
        Block b;
        b.begin = i;
        unsigned widths = 0;
        std::size_t exports = 0;
        for (; i<n && i-b.begin<limits.instructions; ++i) {
            if (!needed[first+i]) continue;
            const auto& op = p.code()[i].instruction;
            const std::array args{op.left,op.right,op.third};
            if (i>b.begin && (collective(op.op) || (!result.shapes.empty() &&
                result.shapes[first+i]!=result.shapes[first+b.begin]))) break;
            if (collective(op.op)) b.kind=op.op;
            auto mask = width_mask(p.types()[first+i]);
            auto count = exports+1;
            const auto previous = b.inputs.size();
            for (unsigned j=0; j<arity(op.op); ++j) {
                const auto id = args[j];
                mask |= width_mask(p.types()[id]);
                if (id < first+b.begin) {
                    if (!seen[id]) { seen[id] = true; b.inputs.push_back(id); }
                } else if (last[id] == i && std::find(args.begin(),args.begin()+j,id)==args.begin()+j)
                    --count;
            }
            const bool crossing = limits.split_precision && mask==3;
            if (b.inputs.size()+count>limits.buffers ||
                (limits.split_precision && i>b.begin && (widths|mask)==3)) {
                while (b.inputs.size()>previous) { seen[b.inputs.back()]=false; b.inputs.pop_back(); }
                break;
            }
            widths |= mask;
            exports = count;
            if (collective(op.op)) { ++i; break; }
            if (crossing) { b.conversion = true; ++i; break; }
        }
        b.end = i;
        for (auto j=b.begin; j<b.end; ++j) {
            const auto id = first+j;
            if (needed[id] && last[id]>=b.end) {
                b.outputs.push_back(id);
                if (last[id]!=n) ++live;
            }
        }
        result.peak_intermediates = std::max(result.peak_intermediates,live);
        for (auto id : b.inputs) {
            seen[id] = false;
            if (id>=first && last[id]<b.end) --live;
        }
        if (!result.shapes.empty() && !collective(b.kind)) {
            std::vector<DType> types;
            for (auto id:b.inputs) {
                local[id]=types.size();
                types.push_back(p.types()[id]);
            }
            b.input_maps.resize(b.inputs.size());
            auto& kernel=b.kernel.emplace(std::move(types));
            for (auto j=b.begin; j<b.end; ++j) {
                if (!needed[first+j]) continue;
                const auto& op=p.code()[j].instruction;
                const auto count=arity(op.op);
                const std::array args{op.left,op.right,op.third};
                for (unsigned k=0; k<count; ++k) if (args[k]<first+b.begin)
                    b.input_maps[local[args[k]]]=result.mappings[j][k];
                local[first+j]=kernel.append({op.op,local[op.left],count>1 ? local[op.right] : 0,
                                             count>2 ? local[op.third] : 0},p.code()[j].compute);
            }
            for (auto id:b.outputs) kernel.output(local[id]);
            b.last_use.resize(kernel.types().size());
            for (std::size_t j=0; j<kernel.code().size(); ++j) {
                const auto& ins=kernel.code()[j].instruction;
                const std::array args{ins.left,ins.right,ins.third};
                for (unsigned k=0; k<arity(ins.op); ++k) b.last_use[args[k]]=j;
            }
            for (auto id:kernel.outputs()) b.last_use[id]=kernel.code().size();
        }
        result.blocks.push_back(std::move(b));
    }
    return result;
}

ExecutionPlan plan(const TypedProgram& p, Limits limits) { return partition(p,limits,{}); }

Executable::Executable(TypedProgram p, std::vector<Shape> shapes, Limits limits, int device)
    : program_(std::move(p)), device_(device) {
    if (shapes.size()!=program_.inputs()) throw ShapeError("incorrect input shapes");
    for (const auto& s:shapes) (void)element_count(s);
    schedule_=partition(program_,limits,std::move(shapes));
}

}  // namespace radix::tensor
