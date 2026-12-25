#include <radix/tensor.hpp>
#include <radix/core/workspace.hpp>
#include <radix/arithmetic.hpp>
#include <radix/elementary.hpp>

namespace radix::tensor {

Program::Program(std::size_t count, std::vector<Instruction> code)
    : inputs_(count), code_(std::move(code)) {
    if (!count || count > 64 || code_.empty() || code_.size() > 256)
        throw ShapeError("expression requires 1..64 inputs and 1..256 operations");
    for (auto op : code_) {
        if (op.op < Operation::add || op.op > Operation::conj || op.left >= count || op.right >= count)
            throw ShapeError("invalid expression instruction");
        ++count;
    }
}

bool Program::multiply_add() const noexcept {
    return code_.size() == 2 && code_[0].op == Operation::multiply && code_[1].op == Operation::add &&
           code_[1].left == inputs_ && code_[1].right < inputs_;
}

namespace {
template<Real T>
void step(Operation op, VectorView<T> x, VectorView<T> y, std::span<T> z) {
    switch (op) {
        case Operation::add: return arithmetic::add_into<T>(x, y, z);
        case Operation::subtract: return arithmetic::subtract_into<T>(x, y, z);
        case Operation::multiply: return arithmetic::multiply_into<T>(x, y, z);
        case Operation::divide: return arithmetic::divide_into<T>(x, y, z);
        case Operation::sqrt: return elementary::sqrt_into<T>(x, z);
        case Operation::exp: return elementary::exp_into<T>(x, z);
        case Operation::log: return elementary::log_into<T>(x, z);
        case Operation::sin: return elementary::sin_into<T>(x, z);
        case Operation::cos: return elementary::cos_into<T>(x, z);
        case Operation::negate:
            for (std::size_t i = 0; i < z.size(); ++i) z[i] = -x[i];
            return;
        case Operation::conj: std::copy(x.begin(), x.end(), z.begin()); return;
    }
}

template<Real T>
void step(Operation op, VectorView<Complex<T>> x, VectorView<Complex<T>> y, std::span<Complex<T>> z) {
    // A complex array is a contiguous sequence of interleaved components.
    if (op == Operation::add || op == Operation::subtract) {
        return step<T>(op, {reinterpret_cast<const T*>(x.data()), 2*x.size()},
                       {reinterpret_cast<const T*>(y.data()), 2*y.size()},
                       {reinterpret_cast<T*>(z.data()), 2*z.size()});
    }
    for (std::size_t i = 0; i < z.size(); ++i) {
        switch (op) {
            case Operation::multiply: z[i] = x[i]*y[i]; break;
            case Operation::divide: z[i] = x[i]/y[i]; break;
            case Operation::negate: z[i] = -x[i]; break;
            case Operation::sqrt: z[i] = std::sqrt(x[i]); break;
            case Operation::exp: z[i] = std::exp(x[i]); break;
            case Operation::log: z[i] = std::log(x[i]); break;
            case Operation::sin: z[i] = std::sin(x[i]); break;
            case Operation::cos: z[i] = std::cos(x[i]); break;
            case Operation::conj: z[i] = std::conj(x[i]); break;
            default: break;
        }
    }
}
}  // namespace

template<Scalar T>
void evaluate(const Program& p, std::span<const ArrayView<const T>> src, ArrayView<T> dst) {
    if (src.size() != p.inputs()) throw ShapeError("expression input count mismatch");
    std::vector<const Layout*> layouts;
    for (const auto& s : src) {
        layouts.push_back(&s.layout());
        detail::check_overlap(dst, s);
    }
    const IterationPlan plan(layouts, dst.layout());
    if (!plan.blocks()) return;
    const auto& code = p.code();
    if constexpr (Real<T>) {
        if (p.multiply_add()) {
            const auto& a = src[code[0].left];
            const auto& b = src[code[0].right];
            const auto& c = src[code[1].right];
            if (a.contiguous() && b.contiguous() && c.contiguous() && dst.contiguous()
                && a.shape() == dst.shape() && b.shape() == dst.shape() && c.shape() == dst.shape()) {
                const auto n = dst.size();
                const auto ctx = execution::current_context();
                const auto workers = ctx.schedule(n, n, 4*sizeof(T)).workers;
                return execution::parallel_for(workers, workers, [&](std::size_t i) {
                    execution::ScopedContext scope(ctx);
                    const auto size = n/workers, extra = n%workers;
                    const auto start = i*size + std::min(i, extra);
                    const auto length = size + (i < extra);
                    arithmetic::multiply_add_into<T>({a.data()+start, length}, {b.data()+start, length},
                                                      {c.data()+start, length}, {dst.data()+start, length});
                });
            }
            return map_into(dst, arithmetic::multiply_add_into<T>, a, b, c);
        }
    }
    const auto ctx = execution::current_context();
    const auto slots = src.size() + code.size();
    const auto schedule = ctx.schedule(dst.size(), dst.size(), slots * sizeof(T), execution::Work::arithmetic);
    const auto tile = std::min(plan.width(), schedule.tile);
    const auto per_row = 1 + (plan.width() - 1) / tile;
    const auto tasks = per_row * plan.blocks();
    const auto workers = std::min(tasks, schedule.workers);
    execution::parallel_for(workers, workers, [&](std::size_t worker) {
        execution::ScopedContext scope(ctx);
        // Each register holds at most one cache tile, including common
        // subexpressions referred to by multiple later instructions.
        std::pmr::vector<T> temp(slots * tile, &memory::resource());
        std::vector<VectorView<T>> values(slots);
        const auto part = tasks/workers, rest = tasks%workers;
        const auto begin = worker*part + std::min(worker,rest);
        for (auto task = begin; task < begin + part + (worker < rest); ++task) {
            const auto row = task/per_row, start = task%per_row*tile;
            const auto n = std::min(tile, plan.width() - start);
            for (std::size_t i = 0; i < src.size(); ++i) {
                const auto stride = plan.step(i);
                const auto* ptr = src[i].data() + plan.offset(i,row) + std::ptrdiff_t(start)*stride;
                if (stride == 1) values[i] = {ptr,n};
                else {
                    auto* data = temp.data() + i*tile;
                    for (std::size_t j = 0; j < n; ++j) data[j] = ptr[std::ptrdiff_t(j)*stride];
                    values[i] = {data,n};
                }
            }
            auto reg = src.size();
            for (const auto op : code) {
                std::span<T> buf{temp.data() + reg*tile,n};
                step(op.op, values[op.left], values[op.right], buf);
                values[reg++] = buf;
            }
            auto* out = dst.data() + plan.offset(src.size(), row);
            const auto stride = plan.step(src.size());
            if (stride == 1) std::copy_n(values.back().data(), n, out + start);
            else for (std::size_t j = 0; j < n; ++j) out[std::ptrdiff_t(start+j)*stride] = values.back()[j];
        }
    });
}

#define RADIX_EVAL(T) template void evaluate<T>(const Program&, std::span<const ArrayView<const T>>, ArrayView<T>)
RADIX_EVAL(float);
RADIX_EVAL(double);
RADIX_EVAL(Complex<float>);
RADIX_EVAL(Complex<double>);
#undef RADIX_EVAL
}  // namespace radix::tensor
