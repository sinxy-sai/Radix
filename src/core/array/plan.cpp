#include <radix/core/program.hpp>
#include <radix/core/reduction.hpp>
#include <algorithm>
#include <map>
#include <set>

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
    const bool left_matrix = op==Operation::matmul || op==Operation::matvec;
    const bool right_matrix = op==Operation::matmul || op==Operation::vecmat;
    if (a.size()!=(left_matrix ? 2u : 1u) ||
        b.size()!=(right_matrix ? 2u : 1u) || a.back()!=b.front())
        throw ShapeError("incompatible product dimensions");
    if (op==Operation::dot) return {};
    if (op==Operation::matvec) return {a.front()};
    if (op==Operation::vecmat) return {b.back()};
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

// Stable topological order. Prefer a ready instruction in the current
// elementwise domain. Never commute arithmetic or change register identities.
static std::vector<std::size_t> schedule_order(const TypedProgram& p, const ExecutionPlan& s,
                                               Limits limits) {
    const auto n=p.code().size(), first=p.inputs();
    using Key=std::pair<Shape,unsigned>;
    std::vector<Key> keys(n);
    std::vector<std::vector<std::size_t>> uses(n);
    std::vector<unsigned> pending(n);
    std::set<std::size_t> ready;
    std::map<Key,std::set<std::size_t>> groups;
    auto enqueue=[&](std::size_t i) {
        ready.insert(i);
        if (keys[i].second<3) groups[keys[i]].insert(i);
    };
    for (std::size_t i=0; i<n; ++i) {
        if (!s.needed[first+i]) continue;
        const auto& ins=p.code()[i].instruction;
        const std::array args{ins.left,ins.right,ins.third};
        auto mask=width_mask(p.types()[first+i]);
        for (unsigned k=0; k<arity(ins.op); ++k) {
            const auto id=args[k];
            mask |= width_mask(p.types()[id]);
            if (id>=first) {
                ++pending[i];
                uses[id-first].push_back(i);
            }
        }
        if (!s.shapes.empty()) keys[i].first=s.shapes[first+i];
        keys[i].second=collective(ins.op) ? 3u : limits.split_precision ? mask : 0;
        if (!pending[i]) enqueue(i);
    }
    std::vector<std::size_t> order;
    order.reserve(n);
    while (!ready.empty()) {
        auto i=*ready.begin();
        if (!order.empty()) {
            const auto it=groups.find(keys[order.back()]);
            if (it!=groups.end() && !it->second.empty()) i=*it->second.begin();
        }
        ready.erase(i);
        if (keys[i].second<3) groups[keys[i]].erase(i);
        order.push_back(i);
        for (auto consumer:uses[i]) if (!--pending[consumer]) enqueue(consumer);
    }
    for (std::size_t i=0; i<n; ++i) if (!s.needed[first+i]) order.push_back(i);
    return order;
}

Shape compact_shape(const Layout& view) {
    auto shape=view.shape;
    if (shape.size()!=view.strides.size()) throw ShapeError("incorrect storage rank");
    if (element_count(shape))
        for (std::size_t i=0; i<shape.size(); ++i)
            if (!view.strides[i]) shape[i]=1;
    return shape;
}

Layout stored_as(const Shape& logical, const Shape& storage) {
    if (storage.size()!=logical.size()) throw ShapeError("incorrect storage rank");
    return {logical,broadcast_strides({storage,contiguous_strides(storage)},logical)};
}

StoragePlan bind_storage(const ExecutionPlan& s, std::span<const Layout> inputs) {
    if (inputs.size()+s.order.size()!=s.shapes.size()) throw ShapeError("invalid storage bindings");
    StoragePlan plan;
    plan.layouts.resize(s.shapes.size());
    plan.storage=s.shapes;
    for (std::size_t i=0; i<inputs.size(); ++i) {
        if (inputs[i].shape!=s.shapes[i]) throw ShapeError("input layout does not match plan");
        plan.layouts[i]=inputs[i];
        plan.storage[i]=compact_shape(inputs[i]);
    }
    for (const auto& b:s.blocks) {
        const auto& logical=s.shapes[b.outputs.front()];
        auto shape=logical;
        // An exported result has its own destination and must be fully written.
        if (!collective(b.kind) && element_count(logical) &&
            std::none_of(b.outputs.begin(),b.outputs.end(),[&](auto id){return s.last_use[id]==s.order.size();})) {
            shape.assign(logical.size(),1);
            for (std::size_t k=0; k<b.inputs.size(); ++k) {
                const auto steps=b.map_input(k,plan.layouts[b.inputs[k]].strides);
                for (std::size_t j=0; j<steps.size(); ++j) if (steps[j]) shape[j]=logical[j];
            }
        }
        for (auto id:b.outputs) {
            plan.storage[id]=shape;
            plan.layouts[id]=stored_as(logical,shape);
        }
    }
    return plan;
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
    result.order=schedule_order(p,result,limits);
    const auto& order=result.order;
    std::vector<std::size_t> defined(first+n);
    for (std::size_t i=0; i<n; ++i) {
        const auto j=order[i];
        if (!needed[first+j]) continue;
        defined[first+j]=i+1;
        const auto& ins=p.code()[j].instruction;
        const std::array args{ins.left,ins.right,ins.third};
        for (unsigned k=0; k<arity(ins.op); ++k)
            last[args[k]]=std::max(last[args[k]],i);
    }
    std::vector<bool> seen(first+n);
    std::vector<std::size_t> local(first+n);
    std::size_t live = 0;
    for (std::size_t i=0; i<n;) {
        if (!needed[first+order[i]]) break;
        Block b;
        b.begin = i;
        unsigned widths = 0;
        std::size_t exports = 0;
        for (; i<n && i-b.begin<limits.instructions; ++i) {
            if (!needed[first+order[i]]) break;
            const auto& op = p.code()[order[i]].instruction;
            const std::array args{op.left,op.right,op.third};
            if (i>b.begin && (collective(op.op) || (!result.shapes.empty() &&
                result.shapes[first+order[i]]!=result.shapes[first+order[b.begin]]))) break;
            if (collective(op.op)) b.kind=op.op;
            auto mask = width_mask(p.types()[first+order[i]]);
            auto count = exports+1;
            const auto previous = b.inputs.size();
            for (unsigned j=0; j<arity(op.op); ++j) {
                const auto id = args[j];
                mask |= width_mask(p.types()[id]);
                if (defined[id]<=b.begin) {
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
            const auto id = first+order[j];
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
                const auto index=order[j];
                const auto& op=p.code()[index].instruction;
                const auto count=arity(op.op);
                const std::array args{op.left,op.right,op.third};
                for (unsigned k=0; k<count; ++k) if (defined[args[k]]<=b.begin)
                    b.input_maps[local[args[k]]]=result.mappings[index][k];
                local[first+index]=kernel.append({op.op,local[op.left],count>1 ? local[op.right] : 0,
                                             count>2 ? local[op.third] : 0},p.code()[index].compute);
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
