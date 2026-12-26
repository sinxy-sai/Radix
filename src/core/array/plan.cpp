#include <radix/core/program.hpp>
#include <algorithm>

namespace radix::tensor {
namespace {
unsigned width_mask(DType t) {
    if (t==DType::float32 || t==DType::complex64) return 1;
    if (t==DType::float64 || t==DType::complex128) return 2;
    return 0;
}
}

ExecutionPlan plan(const TypedProgram& p, Limits limits) {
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
    std::vector<bool> seen(first+n);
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
        result.blocks.push_back(std::move(b));
    }
    return result;
}

}  // namespace radix::tensor
