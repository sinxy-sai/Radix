#include "line.hpp"
#include <radix/core/workspace.hpp>

namespace radix::detail {
namespace {

using Step = std::ptrdiff_t;

template <class T> void gather(T* dst, const T* src, Step step, std::size_t n) {
    if (step == -1) {
        std::reverse_copy(src - (n - 1), src + 1, dst);
    } else if (step == 2) {
        for (std::size_t i = 0; i < n; ++i) dst[i] = src[2 * i];
    } else {
        for (std::size_t i = 0; i < n; ++i) dst[i] = src[static_cast<Step>(i) * step];
    }
}

template <class T> void scatter(T* dst, Step step, const T* src, std::size_t n) {
    if (step == -1) {
        std::reverse_copy(src, src + n, dst - (n - 1));
    } else if (step == 2) {
        for (std::size_t i = 0; i < n; ++i) dst[2 * i] = src[i];
    } else {
        for (std::size_t i = 0; i < n; ++i) dst[static_cast<Step>(i) * step] = src[i];
    }
}

template <Real T>
execution::Schedule budget(execution::Context ctx, std::size_t n, std::size_t tasks, std::size_t count) {
    // Leave half of L1 for the other streams, even with narrow inputs.
    const auto traffic = std::max<std::size_t>(16, (count + 1) * sizeof(T));
    return ctx.schedule(n, tasks, traffic);
}

template <Real T> class LineKernel {
public:
    LineKernel(std::size_t width, std::size_t tile, Step output, std::span<const Step> inputs,
               BlockKernel<T> kernel, const void* fn)
        : count_(inputs.size()), output_(output), kernel_(kernel), fn_(fn) {
        // Traverse a reversed output in ascending address order. In
        // particular, reversing every operand requires no scratch space.
        flip_ = output == -1;
        if (flip_) output_ = 1;
        bool reversed = output_ == 1;
        std::size_t buffers = 0;
        for (std::size_t k = 0; k < count_; ++k) {
            const Step step = steps_[k] = flip_ ? -inputs[k] : inputs[k];
            constant_ &= step == 0;
            reversed &= step == -1 || step == 0;
            if (step && step != 1) slots_[k] = buffers++;
        }
        reverse_ = reversed && !constant_;
        if (constant_)
            buffers = 0;
        else if (reverse_)
            buffers = 1;
        else if (output_ != 1)
            destination_ = buffers++;
        chunk_ = buffers ? std::min(tile, width) : width;
        scratch_ = buffers * chunk_;
    }

    std::size_t scratch() const noexcept { return scratch_; }
    bool constant() const noexcept { return constant_; }

    void apply(std::size_t width, T* dst, const T* const* base, T* storage) const {
        VectorView<T> src[3];
        if (constant_) {
            // The vector kernel receives only singleton spans.
            for (std::size_t k = 0; k < count_; ++k) src[k] = {base[k], 1};
            T value;
            kernel_(fn_, src, {&value, 1});
            if (flip_) dst -= width - 1;
            if (output_ == 1)
                std::fill_n(dst, width, value);
            else
                for (std::size_t i = 0; i < width; ++i) dst[static_cast<Step>(i) * output_] = value;
            return;
        }
        const auto start = flip_ ? -static_cast<Step>(width - 1) : 0;
        if (flip_) dst -= width - 1;
        for (std::size_t j = 0; j < width; j += chunk_) {
            const auto n = std::min(chunk_, width - j);
            const auto position = start + static_cast<Step>(j);
            if (reverse_) {
                // Read all nonconstant inputs in physical order and
                // reverse just one result tile.
                for (std::size_t k = 0; k < count_; ++k)
                    src[k] = steps_[k] ? VectorView<T>{base[k] - position - (n - 1), n}
                                       : VectorView<T>{base[k], 1};
                kernel_(fn_, src, {storage, n});
                std::reverse_copy(storage, storage + n, dst + j);
                continue;
            }
            for (std::size_t k = 0; k < count_; ++k) {
                const auto step = steps_[k];
                const auto* ptr = base[k] + position * step;
                if (step == 1)
                    src[k] = {ptr, n};
                else if (!step)
                    src[k] = {ptr, 1};
                else {
                    auto* tmp = storage + slots_[k] * chunk_;
                    gather(tmp, ptr, step, n);
                    src[k] = {tmp, n};
                }
            }
            if (output_ == 1)
                kernel_(fn_, src, {dst + j, n});
            else {
                auto* tmp = storage + destination_ * chunk_;
                kernel_(fn_, src, {tmp, n});
                scatter(dst + static_cast<Step>(j) * output_, output_, tmp, n);
            }
        }
    }

private:
    std::size_t count_, chunk_, scratch_, destination_{};
    std::array<std::size_t, 3> slots_{};
    std::array<Step, 3> steps_{};
    Step output_;
    BlockKernel<T> kernel_;
    const void* fn_;
    bool flip_, constant_ = true, reverse_;
};

template <Real T> struct Scratch {
    // A short reversed slice needs neither an allocation nor a full
    // multidimensional iteration plan.
    alignas(memory::alignment) T local[1536 / sizeof(T)];
    memory::Workspace workspace;
    T* get(std::size_t size) { return size <= std::size(local) ? local : workspace.get<T>(size).data(); }
};

} // namespace

template <Real T>
void map_line(std::size_t width, Line<T> output, std::span<const Line<const T>> inputs, BlockKernel<T> kernel,
              const void* fn, DirectLine<T> direct) {
    if (!width) return;
    const auto ctx = execution::current_context();
    const auto schedule = budget<T>(ctx, width, width, inputs.size());
    Step steps[3];
    for (std::size_t k = 0; k < inputs.size(); ++k) steps[k] = inputs[k].step;
    const LineKernel<T> line(width, schedule.tile, output.step, {steps, inputs.size()}, kernel, fn);
    const auto teams = line.constant() ? 1 : schedule.workers;
    const auto run = [&](std::size_t first, std::size_t n) {
        if (direct && output.step != 1 && line.scratch() && direct(first, n, output, inputs.data())) return;
        Scratch<T> scratch;
        const T* base[3];
        for (std::size_t k = 0; k < inputs.size(); ++k) base[k] = inputs[k].at(first);
        line.apply(n, output.at(first), base, scratch.get(line.scratch()));
    };
    if (teams == 1) return run(0, width);
    execution::parallel_for(teams, teams, [&](std::size_t i) {
        execution::ScopedContext scope(ctx);
        const auto count = width / teams, extra = width % teams;
        run(i * count + std::min(i, extra), count + (i < extra));
    });
}

template <Real T>
void map_blocks(const IterationPlan& plan, execution::Context ctx, T* output, const T* const* inputs,
                std::size_t count, BlockKernel<T> kernel, const void* fn) {
    if (!plan.blocks()) return;
    const auto schedule = budget<T>(ctx, plan.width() * plan.blocks(), plan.blocks(), count);
    ctx.grain = schedule.grain;
    ctx.threads = schedule.workers;
    Step steps[3];
    for (std::size_t k = 0; k < count; ++k) steps[k] = plan.step(k);
    const LineKernel<T> line(plan.width(), schedule.tile, plan.step(count), {steps, count}, kernel, fn);
    plan.visit(ctx, [&](std::size_t begin, std::size_t end) {
        Scratch<T> scratch;
        T* storage = scratch.get(line.scratch());
        for (auto block = begin; block < end; ++block) {
            const T* base[3];
            for (std::size_t k = 0; k < count; ++k) base[k] = inputs[k] + plan.offset(k, block);
            line.apply(plan.width(), output + plan.offset(count, block), base, storage);
        }
    });
}

template void map_blocks(const IterationPlan&, execution::Context, float*, const float* const*, std::size_t,
                         BlockKernel<float>, const void*);
template void map_blocks(const IterationPlan&, execution::Context, double*, const double* const*, std::size_t,
                         BlockKernel<double>, const void*);
template void map_line(std::size_t, Line<float>, std::span<const Line<const float>>, BlockKernel<float>,
                       const void*, DirectLine<float>);
template void map_line(std::size_t, Line<double>, std::span<const Line<const double>>, BlockKernel<double>,
                       const void*, DirectLine<double>);

} // namespace radix::detail
