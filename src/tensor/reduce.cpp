#include <radix/tensor.hpp>
#include <radix/linalg.hpp>
#include <radix/core/workspace.hpp>
#include <radix/core/backend.hpp>
#include "kernels/extrema.hpp"
#include "linalg/reduction.hpp"
#include <cmath>
#include <limits>

namespace radix {
namespace {

template<Real T, class Load>
T total(std::size_t n, Load load, bool mean) {
    using A = typename NumericTraits<T>::accumulator_type;
    if (!n) return mean ? std::numeric_limits<T>::quiet_NaN() : T{};
    if (!mean) {
        linalg::detail::Accumulator<T> acc;
        for (std::size_t i = 0; i < n; ++i) acc.add(load(i));
        return acc.finish(n, [&](auto i) { return std::pair{load(i), T{1}}; });
    }
    // A finite mean may have an overflowing unscaled sum. Retry in units
    // of a power of two only in this case, preserving ordinary subnormals.
    auto scaled_sum = [&](int exponent) {
        auto get = [&](auto i) {
            const auto x = static_cast<A>(load(i));
            return exponent ? std::scalbn(x, -exponent) : x;
        };
        linalg::detail::Accumulator<A> acc;
        for (std::size_t i = 0; i < n; ++i) acc.add(get(i));
        return acc.finish(n, [&](auto i) { return std::pair{get(i), A{1}}; });
    };
    A value = scaled_sum(0);
    if (!std::isfinite(value)) {
        const int exponent = static_cast<int>(std::bit_width(n));
        return static_cast<T>(std::scalbn(scaled_sum(exponent) / static_cast<A>(n), exponent));
    }
    return static_cast<T>(value / static_cast<A>(n));
}

template<Scalar T>
T row_result(const ReductionPlan& plan, const T* data, Reduction op) {
    const auto n = plan.length();
    const auto& inner = plan.inner();
    const bool linear = inner.shape.size() <= 1;
    const auto step = inner.shape.empty() ? 0 : inner.strides[0];
    auto get = [&](auto i) { return data[linear ? std::ptrdiff_t(i)*step : plan.offset(i)]; };
    if constexpr (Real<T>) {
        if (n && plan.contiguous()) {
            if (op == Reduction::sum) return linalg::sum<T>({data,n});
            if (op == Reduction::norm) return linalg::norm<T>({data,n});
#ifdef RADIX_HAS_AVX2
            if ((op == Reduction::minimum || op == Reduction::maximum) && n >= 32 &&
                execution::current_context().simd != execution::Simd::scalar && backend::cpu_info().avx2)
                return tensor::avx2::extreme<T>({data,n}, op == Reduction::maximum);
#endif
            if (op == Reduction::mean) {
                double sum;
                if constexpr (std::same_as<T, double>) {
                    sum = linalg::sum<double>({data,n});
                } else {
                    if (n > 32768) return total<T>(n, get, true);
                    memory::Workspace scratch;
                    auto wide = scratch.get<double>(n);
                    std::copy_n(data, n, wide.begin());
                    sum = linalg::sum<double>(wide);
                }
                if (std::isfinite(sum)) return static_cast<T>(sum / static_cast<double>(n));
            }
        }
        if (op == Reduction::sum && n >= 64 && n <= 32768 && !linear && inner.strides.back() == 1) {
            // A reduction such as (0,2) of a rank-three tensor consists
            // of contiguous runs. Pay the offset computation once per run.
            memory::Workspace scratch;
            auto row = scratch.get<T>(n);
            const auto width = inner.shape.back();
            for (std::size_t i = 0; i < n; i += width)
                std::copy_n(data + plan.offset(i), width, row.data() + i);
            return linalg::sum<T>(row);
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
        if (op == Reduction::norm) {
            double scale = 0;
            bool nan = false;
            for (std::size_t i = 0; i < n; ++i) {
                const auto x = std::abs(static_cast<double>(get(i)));
                nan |= std::isnan(x);
                scale = std::max(x, scale);
                if (std::isnan(scale)) scale = 0;
                if (std::isinf(x)) return static_cast<T>(x);
            }
            if (nan) return std::numeric_limits<T>::quiet_NaN();
            if (!scale) return T{};
            const int exponent = std::ilogb(scale);
            linalg::detail::Accumulator<double> sum;
            for (std::size_t i = 0; i < n; ++i) {
                const double v = std::scalbn(static_cast<double>(get(i)), -exponent);
                sum.product(v, v);
            }
            return static_cast<T>(std::scalbn(std::sqrt(sum.approximate()), exponent));
        }
    }
    if (op == Reduction::product) {
        T result{1};
        for (std::size_t i = 0; i < n; ++i) result *= get(i);
        return result;
    }
    const bool mean = op == Reduction::mean;
    if constexpr (Real<T>) return total<T>(n, get, mean);
    else {
        using V = typename T::value_type;
        return {total<V>(n, [&](auto i) { return get(i).real(); }, mean),
                total<V>(n, [&](auto i) { return get(i).imag(); }, mean)};
    }
}

}  // namespace

template<class T>
void reduce_into(ArrayView<T> dst, ArrayView<const T> src, Reduction op, const ReductionPlan& plan) {
    if (plan.input().shape != src.shape() || plan.input().strides != src.strides() ||
        dst.shape() != plan.shape() || !dst.contiguous()) throw ShapeError("incompatible reduction layout");
    if (op < Reduction::sum || op > Reduction::norm) throw std::invalid_argument("unknown reduction");
    if constexpr (!Real<T>) {
        if (op != Reduction::sum && op != Reduction::mean && op != Reduction::product)
            throw std::invalid_argument("complex reduction requires sum, product or mean");
    }
    if (!plan.length() && (op == Reduction::minimum || op == Reduction::maximum))
        throw ShapeError("empty minimum or maximum");
    detail::check_overlap(dst, src);
    if constexpr (Real<T>) {
        // Read adjacent columns together, then reuse the compensated
        // contiguous kernel. Padding avoids mapping all columns to one set.
        const auto n = plan.length();
        if (op == Reduction::sum && n >= 64 && n <= 4096 && plan.rows() >= 8 &&
            plan.inner().shape.size() == 1 && plan.outer().shape.size() == 1 &&
            plan.outer().strides[0] == 1 && !plan.contiguous()) {
            const auto step = plan.inner().strides[0];
            constexpr std::size_t columns = 8;
            const auto tasks = 1 + (plan.rows()-1) / columns;
            const auto ctx = execution::current_context();
            const auto workers = ctx.schedule(src.size(), tasks, sizeof(T), execution::Work::reduction).workers;
            return execution::parallel_for(tasks, workers, [&](std::size_t task) {
                execution::ScopedContext scope(ctx);
                const auto first = task*columns;
                const auto width = std::min(columns, plan.rows()-first);
                const auto pitch = n + 64/sizeof(T);
                memory::Workspace scratch;
                auto block = scratch.get<T>(width*pitch);
                for (std::size_t i = 0; i < n; ++i) {
                    const T* p = src.data() + first + std::ptrdiff_t(i)*step;
                    for (std::size_t j = 0; j < width; ++j) block[j*pitch+i] = p[j];
                }
                for (std::size_t j = 0; j < width; ++j)
                    dst.data()[first+j] = linalg::sum<T>(block.subspan(j*pitch,n));
            });
        }
    }
    plan.visit(sizeof(T), [&](std::size_t row) {
        const auto* base = src.data();
        if (plan.length()) base += plan.base(row);
        dst.data()[row] = row_result(plan, base, op);
    });
}

#define RADIX_REDUCE(T) template void reduce_into(ArrayView<T>, ArrayView<const T>, Reduction, const ReductionPlan&)
RADIX_REDUCE(float);
RADIX_REDUCE(double);
RADIX_REDUCE(Complex<float>);
RADIX_REDUCE(Complex<double>);
#undef RADIX_REDUCE

}  // namespace radix
