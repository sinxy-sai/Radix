#include <radix/core/execution.hpp>
#include <radix/tensor.hpp>
#include <radix/linalg.hpp>
#include <radix/core/workspace.hpp>
#include <radix/core/backend.hpp>
#include "kernels/extrema.hpp"
#include "kernels/columns.hpp"
#include "core/backend/simd/features.hpp"
#include "linalg/reductions.hpp"
#include <cmath>
#include <limits>

namespace radix {
namespace {

template <Real T, class Load> T total(std::size_t n, Load load, bool mean) {
    if (mean) return linalg::detail::reduce_values<Reduction::mean, T>(n, load);
    return linalg::detail::reduce_values<Reduction::sum, T>(n, load);
}

template <Scalar T> T row_result(const ReductionPlan& plan, const T* data, Reduction op) {
    const auto n = plan.length();
    const auto& inner = plan.inner();
    const bool linear = inner.shape.size() <= 1;
    const auto step = inner.shape.empty() ? 0 : inner.strides[0];
    auto get = [&](auto i) { return data[linear ? std::ptrdiff_t(i) * step : plan.offset(i)]; };
    if constexpr (Real<T>) {
        if (linear) {
            if (op == Reduction::sum) return linalg::detail::reduce_linear<Reduction::sum>(data, step, n);
            if (op == Reduction::norm) return linalg::detail::reduce_linear<Reduction::norm>(data, step, n);
            if (op == Reduction::mean) return linalg::detail::reduce_linear<Reduction::mean>(data, step, n);
            if (n && step == 0 && (op == Reduction::minimum || op == Reduction::maximum)) return data[0];
        }
        if (n && plan.contiguous()) {
            if (op == Reduction::mean) return linalg::mean<T>({data, n});
            if (op == Reduction::sum) return linalg::sum<T>({data, n});
            if (op == Reduction::norm) return linalg::norm<T>({data, n});
#ifdef RADIX_HAS_AVX2
            if ((op == Reduction::minimum || op == Reduction::maximum) && n >= 32 &&
                execution::current_context().simd != execution::Simd::scalar && backend::cpu_info().avx2)
                return tensor::avx2::extreme<T>({data, n}, op == Reduction::maximum);
#endif
        }
        if ((op == Reduction::sum || op == Reduction::mean) && n >= 64 && n <= 32768 && !linear &&
            inner.strides.back() == 1) {
            // A reduction such as (0,2) of a rank-three tensor consists
            // of contiguous runs. Pay the offset computation once per run.
            memory::Workspace scratch;
            auto row = scratch.get<T>(n);
            const auto width = inner.shape.back();
            for (std::size_t i = 0; i < n; i += width)
                std::copy_n(data + plan.offset(i), width, row.data() + i);
            return op == Reduction::mean ? linalg::mean<T>(row) : linalg::sum<T>(row);
        }
        if (op == Reduction::minimum || op == Reduction::maximum) {
            auto extreme = [&](auto compare) {
                T result = get(0);
                for (std::size_t i = 1; i < n; ++i) {
                    const T x = get(i);
                    if (std::isnan(x)) return x;
                    if (compare(x, result)) result = x;
                }
                return result;
            };
            return op == Reduction::minimum ? extreme(std::less_equal<>{}) : extreme(std::greater_equal<>{});
        }
        if (op == Reduction::norm) return numeric::norm<T>(n, get);
    }
    if (op == Reduction::product) {
        T result{1};
        for (std::size_t i = 0; i < n; ++i) result *= get(i);
        return result;
    }
    const bool mean = op == Reduction::mean;
    if constexpr (Real<T>)
        return total<T>(n, get, mean);
    else {
        using V = typename T::value_type;
        return {total<V>(
                    n, [&](auto i) { return get(i).real(); }, mean),
                total<V>(n, [&](auto i) { return get(i).imag(); }, mean)};
    }
}

// Removing a broadcast axis leaves the mean and the order of the last
// occurrence of each distinct item unchanged. For sums and norms the
// repetition count must be applied *before* the final rounding.
template <Scalar T>
T repeated_row(const ReductionPlan& unique, const T* data, Reduction op, std::size_t count) {
    if (op != Reduction::sum && op != Reduction::norm) return row_result(unique, data, op);
    if constexpr (Real<T>) {
        numeric::ExactSum<T> acc;
        for (std::size_t i = 0; i < unique.length(); ++i) {
            const T x = data[unique.offset(i)];
            if (op == Reduction::norm && std::isinf(x)) return std::numeric_limits<T>::infinity();
            acc.repeat(x, op == Reduction::norm ? x : T{1}, count);
        }
        return op == Reduction::norm ? acc.root() : acc.rounded();
    } else {
        numeric::ExactSum<typename T::value_type> real, imag;
        for (std::size_t i = 0; i < unique.length(); ++i) {
            const T x = data[unique.offset(i)];
            real.repeat(x.real(), 1, count);
            imag.repeat(x.imag(), 1, count);
        }
        return {real.rounded(), imag.rounded()};
    }
}

} // namespace

template <class T>
void reduce_into(ArrayView<T> dst, ArrayView<const T> src, Reduction op, const ReductionPlan& plan) {
    if (plan.input().shape != src.shape() || plan.input().strides != src.strides() ||
        dst.shape() != plan.shape() || !dst.contiguous())
        throw ShapeError("incompatible reduction layout");
    if (op < Reduction::sum || op > Reduction::norm) throw std::invalid_argument("unknown reduction");
    if constexpr (!Real<T>) {
        if (op != Reduction::sum && op != Reduction::mean && op != Reduction::product)
            throw std::invalid_argument("complex reduction requires sum, product or mean");
    }
    if (!plan.length() && (op == Reduction::minimum || op == Reduction::maximum))
        throw ShapeError("empty minimum or maximum");
    detail::check_overlap(dst, src);
    const auto& inner = plan.inner();
    if (op != Reduction::product && plan.length() > 1 &&
        std::find(inner.strides.begin(), inner.strides.end(), 0) != inner.strides.end()) {
        Layout compact;
        for (std::size_t i = 0; i < inner.shape.size(); ++i) {
            if (!inner.strides[i]) continue;
            compact.shape.push_back(inner.shape[i]);
            compact.strides.push_back(inner.strides[i]);
        }
        const ReductionPlan unique(compact, std::nullopt, false);
        const auto repetitions = plan.length() / unique.length();
        return plan.visit(sizeof(T), [&](std::size_t row) {
            dst.data()[row] = repeated_row(unique, src.data() + plan.base(row), op, repetitions);
        });
    }
    if constexpr (Real<T>) {
        const auto n = plan.length();
#ifdef RADIX_HAS_FMA
        if (n >= 4 && plan.rows() >= 8 && inner.shape.size() == 1 && plan.outer().shape.size() == 1 &&
            plan.outer().strides[0] == 1 && !plan.contiguous() && backend::use_fma()) {
            const auto stride = inner.strides[0];
            const auto columns = plan.rows();
            constexpr std::size_t block = 512 / sizeof(T);
            const auto tasks = (columns + block - 1) / block;
            const auto ctx = execution::current_context();
            const auto workers =
                ctx.schedule(src.size(), tasks, sizeof(T), execution::Work::reduction).workers;
            auto kernel = tensor::detail::columns256<T>;
#ifdef RADIX_HAS_AVX512
            if (columns >= 16 && backend::use_avx512()) kernel = tensor::detail::columns512<T>;
#endif
            return execution::parallel_for(workers, workers, [&](std::size_t w) {
                const auto first = (w * tasks / workers) * block;
                const auto end = std::min(columns, ((w + 1) * tasks / workers) * block);
                const auto done =
                    kernel({src.data() + first, dst.data() + first, stride, n, end - first}, op);
                for (auto i = first + done; i < end; ++i)
                    dst.data()[i] = row_result(plan, src.data() + i, op);
            });
        }
#endif
        // Read adjacent columns together, then reuse the compensated
        // contiguous kernel. Padding avoids mapping all columns to one set.
        if ((op == Reduction::sum || op == Reduction::mean) && n >= 64 && n <= 4096 && plan.rows() >= 8 &&
            plan.inner().shape.size() == 1 && plan.outer().shape.size() == 1 &&
            plan.outer().strides[0] == 1 && !plan.contiguous()) {
            const auto step = plan.inner().strides[0];
            constexpr std::size_t columns = 8;
            const auto tasks = 1 + (plan.rows() - 1) / columns;
            const auto ctx = execution::current_context();
            const auto workers =
                ctx.schedule(src.size(), tasks, sizeof(T), execution::Work::reduction).workers;
            return execution::parallel_for(tasks, workers, [&](std::size_t task) {
                execution::ScopedContext scope(ctx);
                const auto first = task * columns;
                const auto width = std::min(columns, plan.rows() - first);
                const auto pitch = n + 64 / sizeof(T);
                memory::Workspace scratch;
                auto block = scratch.get<T>(width * pitch);
                for (std::size_t i = 0; i < n; ++i) {
                    const T* p = src.data() + first + std::ptrdiff_t(i) * step;
                    for (std::size_t j = 0; j < width; ++j) block[j * pitch + i] = p[j];
                }
                for (std::size_t j = 0; j < width; ++j) {
                    const auto row = block.subspan(j * pitch, n);
                    dst.data()[first + j] =
                        op == Reduction::mean ? linalg::mean<T>(row) : linalg::sum<T>(row);
                }
            });
        }
    }
    plan.visit(sizeof(T), [&](std::size_t row) {
        const auto* base = src.data();
        if (plan.length()) base += plan.base(row);
        dst.data()[row] = row_result(plan, base, op);
    });
}

#define RADIX_REDUCE(T)                                                                                      \
    template void reduce_into(ArrayView<T>, ArrayView<const T>, Reduction, const ReductionPlan&)
RADIX_REDUCE(float);
RADIX_REDUCE(double);
RADIX_REDUCE(Complex<float>);
RADIX_REDUCE(Complex<double>);
#undef RADIX_REDUCE

} // namespace radix
