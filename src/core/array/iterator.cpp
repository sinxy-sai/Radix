#include <radix/core/iterator.hpp>
#include <radix/core/workspace.hpp>

namespace radix {

IterationPlan::IterationPlan(std::span<const Layout* const> inputs, const Layout& output) {
    if (inputs.empty()) throw ShapeError("iteration requires an input");
    for (auto* input : inputs) {
        if (!input) throw ShapeError("missing array layout");
        (void)offset_range(input->shape, input->strides);
        shape_ = broadcast_shape(shape_, input->shape);
    }
    if (output.shape != shape_) throw ShapeError("incorrect elementwise output dimensions");
    if (!non_overlapping(shape_, output.strides)) throw ShapeError("output elements overlap");
    steps_.reserve(inputs.size() + 1);
    for (auto* input : inputs) steps_.push_back(broadcast_strides(*input, shape_));
    steps_.push_back(output.strides);
    collapse();
}

IterationPlan::IterationPlan(Shape shape, std::vector<Strides> inputs)
    : shape_(std::move(shape)), steps_(std::move(inputs)) {
    if (steps_.empty()) throw ShapeError("iteration requires an input");
    for (const auto& strides:steps_) (void)offset_range(shape_,strides);
    steps_.push_back(contiguous_strides(shape_));
    collapse();
}

void IterationPlan::collapse() {
    const auto n=element_count(shape_);
    if (!n) return;
    for (auto i = shape_.size(); i-- > 0;) {
        if (shape_[i] != 1) continue;
        shape_.erase(shape_.begin() + i);
        for (auto& steps : steps_) steps.erase(steps.begin() + i);
    }
    if (shape_.empty()) {
        shape_.push_back(1);
        for (auto& steps : steps_) steps.push_back(1);
    }
    // Put the smallest output stride innermost. The common C-order case
    // needs neither a permutation vector nor any swaps.
    auto magnitude = [](std::ptrdiff_t s) { return s < 0 ? -s : s; };
    for (std::size_t i = 1; i < shape_.size(); ++i) {
        for (auto j = i; j && magnitude(steps_.back()[j]) > magnitude(steps_.back()[j-1]); --j) {
            std::swap(shape_[j], shape_[j-1]);
            for (auto& s : steps_) std::swap(s[j], s[j-1]);
        }
    }
    // Use division to test adjacency without overflowing a signed stride.
    for (auto i = shape_.size() - 1; i > 0; --i) {
        const auto extent = static_cast<std::ptrdiff_t>(shape_[i]);
        bool merge = true;
        for (auto& s : steps_)
            if (s[i-1] % extent || s[i-1] / extent != s[i]) { merge = false; break; }
        if (!merge) continue;
        shape_[i] *= shape_[i-1];
        shape_.erase(shape_.begin() + i-1);
        for (auto& s : steps_) s.erase(s.begin() + i-1);
    }
    width_ = shape_.back();
    blocks_ = n / width_;
}

std::ptrdiff_t IterationPlan::offset(std::size_t operand, std::size_t block) const noexcept {
    std::ptrdiff_t result = 0;
    const auto& steps = steps_[operand];
    for (auto i = shape_.size() - 1; i-- > 0 && block;) {
        result += static_cast<std::ptrdiff_t>(block % shape_[i]) * steps[i];
        block /= shape_[i];
    }
    return result;
}

namespace detail {

template<Real T>
void map_blocks(const IterationPlan& plan, execution::Context ctx, T* output, const T* const* inputs,
                std::size_t count, BlockKernel<T> kernel, const void* fn) {
    if (!plan.blocks()) return;
    // General views also pay for gathering, scattering or broadcasting.
    // Budget at least a pair of two-float transfers per element, even for
    // narrow FP32 inputs. A cheap contiguous call bypasses this adapter.
    const auto traffic = std::max<std::size_t>(16, (count+1)*sizeof(T));
    const auto schedule = ctx.schedule(plan.width() * plan.blocks(), plan.blocks(), traffic);
    const auto tile = schedule.tile;
    ctx.grain = schedule.grain;
    ctx.threads = schedule.workers;
    const auto dst_step = plan.step(count);
    bool constant = true, pack = dst_step != 1;
    bool reverse = dst_step == 1;
    for (std::size_t k = 0; k < count; ++k) {
        constant &= plan.step(k) == 0;
        reverse &= plan.step(k) == -1 || plan.step(k) == 0;
        pack |= plan.step(k) != 1 && plan.step(k) != 0;
    }
    if (constant) pack = reverse = false;
    const auto chunk = pack ? std::min(tile, plan.width()) : plan.width();
    plan.visit(ctx, [&](std::size_t begin, std::size_t end) {
        // Reserve half of L1 across all streams, independent of tensor size.
        memory::Workspace scratch;
        auto storage = pack ? scratch.get<T>((reverse ? 1 : count + 1) * chunk) : std::span<T>{};
        for (auto block = begin; block < end; ++block) {
            const T* base[3]{};
            for (std::size_t k = 0; k < count; ++k) base[k] = inputs[k] + plan.offset(k, block);
            T* dst = output + plan.offset(count, block);
            if (constant) {
                // Pre-broadcast views may supply *only* zero strides. A
                // vector kernel receiving all singleton spans produces one value.
                VectorView<T> src[3];
                for (std::size_t k = 0; k < count; ++k) src[k] = {base[k], 1};
                T value;
                kernel(fn, src, {&value, 1});
                if (dst_step == 1) std::fill_n(dst, plan.width(), value);
                else for (std::size_t i = 0; i < plan.width(); ++i)
                    dst[static_cast<std::ptrdiff_t>(i) * dst_step] = value;
                continue;
            }
            for (std::size_t j = 0; j < plan.width(); j += chunk) {
                const auto n = std::min(chunk, plan.width() - j);
                VectorView<T> src[3];
                if (reverse) {
                    // All nonconstant inputs share the reversed direction.
                    // Read them in physical order and reverse only the result.
                    for (std::size_t k = 0; k < count; ++k)
                        src[k] = plan.step(k) ? VectorView<T>{base[k] - (j + n - 1), n}
                                             : VectorView<T>{base[k], 1};
                    kernel(fn, src, storage.first(n));
                    std::reverse_copy(storage.data(), storage.data() + n, dst + j);
                    continue;
                }
                for (std::size_t k = 0; k < count; ++k) {
                    const auto step = plan.step(k);
                    const auto* ptr = base[k] + static_cast<std::ptrdiff_t>(j) * step;
                    if (step == 1) src[k] = {ptr, n};
                    else if (!step) src[k] = {ptr, 1};
                    else {
                        auto* tmp = storage.data() + k * chunk;
                        if (step == -1) std::reverse_copy(ptr - (n - 1), ptr + 1, tmp);
                        else for (std::size_t i = 0; i < n; ++i) tmp[i] = ptr[static_cast<std::ptrdiff_t>(i) * step];
                        src[k] = {tmp, n};
                    }
                }
                if (dst_step == 1) kernel(fn, src, {dst + j, n});
                else {
                    auto* tmp = storage.data() + count * chunk;
                    kernel(fn, src, {tmp, n});
                    if (dst_step == -1) std::reverse_copy(tmp, tmp + n, dst - (j + n - 1));
                    else for (std::size_t i = 0; i < n; ++i)
                        dst[static_cast<std::ptrdiff_t>(i + j) * dst_step] = tmp[i];
                }
            }
        }
    });
}

template void map_blocks(const IterationPlan&, execution::Context, float*, const float* const*, std::size_t,
                         BlockKernel<float>, const void*);
template void map_blocks(const IterationPlan&, execution::Context, double*, const double* const*, std::size_t,
                         BlockKernel<double>, const void*);

}  // namespace detail
}  // namespace radix
