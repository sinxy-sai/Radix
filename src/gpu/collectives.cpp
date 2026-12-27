#include "launch.hpp"
#include <radix/core/execution.hpp>
#include <limits>
#include "review.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <stdexcept>

namespace radix::gpu {

using source::Pass;
using source::Product;

namespace {
void check_destination(const View& a, const Shape& shape, const View* out) {
    if (out && (out->device() != a.device() || !out->writable() || out->dtype() != a.dtype() ||
                out->shape() != shape))
        throw ShapeError("invalid GPU destination");
}

bool needs_reduction_buffer(const View& src, Reduction op, const View& dst) {
    return dst.origin() || !is_contiguous(dst.shape(), dst.layout().strides) ||
           element_count(dst.storage().shape()) != element_count(dst.shape()) ||
           (op != Reduction::sum && src.overlaps(dst));
}

std::size_t partial_bytes(int device, DType type, std::size_t groups) {
    return memory::checked_product(groups, (complex_type(type) ? 8u : 4u) *
                                               (driver(device).desc.fp64 ? sizeof(double) : sizeof(float)));
}
} // namespace

WorkPlan plan_sum(const View& a, const ReductionPlan& plan, const View* out) {
    if (a.dtype() < DType::float32 || plan.input().shape != a.shape() ||
        plan.input().strides != a.layout().strides)
        throw ShapeError("invalid sum layout or dtype");
    check_destination(a, plan.shape(), out);
    return sum_work(a.device(), a.dtype(), plan, out && needs_reduction_buffer(a, Reduction::sum, *out));
}

WorkPlan sum_work(int device, DType type, const ReductionPlan& plan, bool stage, bool mean) {
    WorkPlan w{plan.shape()};
    if (!plan.rows()) return w;
    if (stage) {
        w.staged = true;
        w.temporary_bytes = memory::checked_product(plan.rows(), width(type));
    }
    if (!plan.length()) return w;
    w.groups = std::min<std::size_t>(512, 1 + (plan.length() - 1) / 8192);
    w.read_bytes = partial_bytes(device, type, memory::checked_product(plan.rows(), w.groups));
    const auto bytes = partial_bytes(device, DType::float32, w.groups);
    w.temporary_bytes += std::min(w.read_bytes, review::page_budget / bytes * bytes);
    w.route = route(device, mean ? "mean" : "sum", type, false);
    return w;
}

WorkPlan plan_dot(const View& a, const View& b, bool conjugate, std::optional<DType> compute) {
    if (a.dtype() < DType::float32 || a.device() != b.device() || a.dtype() != b.dtype())
        throw std::invalid_argument("GPU dot requires one device and one dtype");
    const auto type = compute.value_or(a.dtype());
    if (!can_cast(a.dtype(), type) || (wide_type(type) && !driver(a.device()).desc.fp64))
        throw std::invalid_argument("unsupported dot promotion");
    const auto k = element_count(a.shape());
    if ((!conjugate && (a.shape().size() != 1 || b.shape().size() != 1)) || k != element_count(b.shape()))
        throw ShapeError("GPU dot requires equal lengths");
    if (type != a.dtype()) {
        using tensor::Operation;
        // Ask the same planner that decides whether a cast can be shared
        // or stored compactly. Distinct slots may be rebound independently.
        tensor::TypedProgram graph({a.dtype(), b.dtype()});
        const auto x = graph.append({Operation::cast, 0, 0}, type);
        const auto y = &a == &b ? x : graph.append({Operation::cast, 1, 0}, type);
        graph.output(graph.append({conjugate ? Operation::vdot : Operation::dot, x, y}, type));
        auto exe = compile(a.device(), graph, {a.shape(), b.shape()});
        const std::array<std::optional<View>, 2> src{a, b};
        const std::array<std::optional<View>, 1> dst{};
        auto binding = gpu::bind(exe, src, dst);
        auto work = binding.blocks.back().work;
        work.temporary_bytes = binding.temporary_bytes;
        return work;
    }
    const bool flat = !a.origin() && !b.origin() && is_contiguous(a.shape(), a.layout().strides) &&
                      is_contiguous(b.shape(), b.layout().strides);
    return dot_work(a.device(), type, k, flat);
}

WorkPlan dot_work(int device, DType type, std::size_t k, bool flat) {
    WorkPlan w{};
    if (!k) return w;
    w.route = route(device, "dot", type, flat);
    w.groups = std::min<std::size_t>(1024, 1 + (k - 1) / 1024);
    w.temporary_bytes = w.read_bytes = partial_bytes(device, type, w.groups);
    return w;
}

WorkPlan plan_matmul(const View& a, const View& b, const View* out) {
    if (a.dtype() < DType::float32 || a.device() != b.device() || a.dtype() != b.dtype())
        throw std::invalid_argument("GPU matmul requires one device and one dtype");
    if (a.shape().size() != 2 || b.shape().size() != 2 || a.shape()[1] != b.shape()[0])
        throw ShapeError("matmul requires (m,k) and (k,n)");
    const auto m = a.shape()[0], k = a.shape()[1], n = b.shape()[1];
    check_destination(a, {m, n}, out);
    return matrix_work(a.device(), a.dtype(), m, k, n, out && (out->overlaps(a) || out->overlaps(b)));
}

WorkPlan matrix_work(int device, DType type, std::size_t m, std::size_t k, std::size_t n, bool stage) {
    WorkPlan w{{m, n}};
    const auto cells = element_count(w.shape);
    if (!cells) return w;
    if (!k) {
        w.route = "zero";
        w.temporary_bytes = width(type);
        return w;
    }
    if (cells > std::numeric_limits<unsigned>::max())
        throw ShapeError("GPU product exceeds compact index range");
    w.route = route(device, "matmul", type, false);
    w.staged = stage;
    w.rows = n == 1 || (cells <= 128 && k >= 128);
    w.read_bytes = sizeof(unsigned);
    w.temporary_bytes = sizeof(unsigned) * (cells + 1) + (w.staged ? cells * width(type) : 0);
    return w;
}

void dot(const Array& a, const Array& b, std::span<std::byte> dst) {
    dot(View(a), View(b), dst);
}

void dot(const View& a, const View& b, std::span<std::byte> dst, bool conjugate) {
    run_dot(plan_dot(a, b, conjugate), a, b, dst, conjugate);
}

void run_dot(const WorkPlan& work, const View& a, const View& b, std::span<std::byte> dst, bool conjugate,
             detail::PreparedLaunch* prepared) {
    const auto k = element_count(a.shape());
    if (dst.size() != width(a.dtype())) throw ShapeError("invalid dot output size");
    if (!k) {
        std::fill(dst.begin(), dst.end(), std::byte{});
        return;
    }
    auto& d = driver(a.device());
    const auto groups = work.groups;
    const Product plan{a.dtype(), 1, k, 1, d.desc.fp64, a, b, {}, conjugate};
    Array parts(a.device(), plan.fp64 ? DType::float64 : DType::float32,
                {groups, complex_type(plan.type) ? 8u : 4u});
    void* args[]{Access::get(a.storage()), Access::get(b.storage()), Access::get(parts)};
    bool submitted = false;
    if (work.route == "cuda_static") {
        std::lock_guard lock(d.mutex);
        submitted = d.fixed(wide_type(plan.type) ? "dot_f64" : "dot_f32", args, groups * plan.lanes, k);
    }
    if (!submitted)
        dispatch(
            d, prepared, args, groups * plan.lanes,
            [&] { return source::product(d.api_kind, plan, Pass::dot, groups); }, plan.lanes);
    review::dot(a, b, parts, dst, conjugate);
}

void sum(const Array& src, const std::optional<Axes>& axes, bool keepdims, std::span<std::byte> dst) {
    sum(View(src), axes, keepdims, dst);
}

void run_sum(const WorkPlan& work, const ReductionPlan& plan, const View& src, std::span<std::byte> dst,
             bool mean, detail::PreparedLaunch* prepared) {
    if (dst.size() != memory::checked_product(plan.rows(), width(src.dtype())))
        throw ShapeError("incorrect GPU reduction output size");
    if (!plan.rows()) return;
    if (!plan.length()) {
        // All-ones is a quiet NaN for either IEEE representation.
        std::fill(dst.begin(), dst.end(), mean ? std::byte{0xff} : std::byte{});
        return;
    }
    auto& d = driver(src.device());
    const auto block = std::bit_ceil(static_cast<unsigned>(std::min<std::size_t>(128, plan.length())));
    const auto groups = work.groups;
    const auto count = memory::checked_product(plan.rows(), complex_type(src.dtype()) ? 2 : 1);
    const auto budget = review::page_budget / partial_bytes(src.device(), DType::float32, groups);
    // A component's partials are never split, so the merging order is fixed.
    review::Pages pages;
    for (std::size_t first = 0; first < count;) {
        const auto chunk = std::min(count - first, budget);
        Array temp(src.device(), d.desc.fp64 ? DType::float64 : DType::float32, {chunk * groups, 4});
        void* args[]{Access::get(src.storage()), Access::get(temp)};
        // Later chunks use a different row offset. Keep retention bounded
        // by the number of blocks even for arbitrarily large outputs.
        dispatch(
            d, first ? nullptr : prepared, args, chunk * groups * block,
            [&] {
                return source::reduction(d.api_kind, plan, src.dtype(), block, groups, d.desc.fp64,
                                         src.origin(), first);
            },
            block);
        review::sum(src, plan, groups, temp, dst, first, pages, mean);
        first += chunk;
    }
}

void sum(const View& src, const std::optional<Axes>& axes, bool keepdims, std::span<std::byte> dst) {
    const ReductionPlan plan(src.layout(), axes, keepdims);
    run_sum(plan_sum(src, plan), plan, src, dst);
}

void run_mask(const ReductionPlan& plan, const View& src, bool every, const View& dst,
              detail::PreparedLaunch* prepared) {
    if (!plan.rows()) return;
    auto& d = driver(src.device());
    void* args[]{Access::get(plan.length() ? src.storage() : dst.storage()), Access::get(dst.storage())};
    dispatch(d, prepared, args, plan.rows(),
             [&] { return source::mask(d.api_kind, plan, src.origin(), every); });
}

Array reduce_mask(const View& src, const std::optional<Axes>& axes, bool keep, bool every) {
    if (src.dtype() != DType::boolean) throw std::invalid_argument("boolean mask required");
    const ReductionPlan plan(src.layout(), axes, keep);
    Array result(src.device(), DType::boolean, plan.shape());
    run_mask(plan, src, every, View(result));
    return result;
}

namespace {
DType reduction_type(DType t, Reduction op) {
    if (op < Reduction::sum || op > Reduction::norm) throw std::invalid_argument("invalid reduction");
    return tensor::collective_result(static_cast<tensor::Operation>(int(tensor::Operation::sum) + int(op)),
                                     t);
}
} // namespace

void reduce_into(const View& a, Reduction op, const std::optional<Axes>& axes, bool keep, const View& dst) {
    const ReductionPlan plan(a.layout(), axes, keep);
    const auto type = reduction_type(a.dtype(), op);
    if (dst.dtype() != type || a.device() != dst.device() || !dst.writable() || dst.shape() != plan.shape())
        throw ShapeError("invalid reduction destination");
    if (op == Reduction::minimum || op == Reduction::maximum) {
        if (!plan.length() && plan.rows()) throw ShapeError("empty extrema reduction");
    }
    WorkPlan work{plan.shape()};
    if (op == Reduction::sum || op == Reduction::mean)
        work = sum_work(a.device(), a.dtype(), plan, needs_reduction_buffer(a, Reduction::sum, dst),
                        op == Reduction::mean);
    else
        work.staged = needs_reduction_buffer(a, op, dst);
    run_reduction(work, plan, a, op, dst);
}

void run_reduction(const WorkPlan& work, const ReductionPlan& plan, const View& a, Reduction op,
                   const View& dst, detail::PreparedLaunch* prepared) {
    if (!plan.rows()) return;
    if (work.staged) {
        View tmp(Array(a.device(), dst.dtype(), plan.shape()));
        auto direct = work;
        direct.staged = false;
        run_reduction(direct, plan, a, op, tmp, prepared);
        copy_into(tmp, dst);
        return;
    }
    if (op == Reduction::sum || op == Reduction::mean) {
        auto storage = dst.storage();
        std::vector<std::byte> data(storage.bytes());
        run_sum(work, plan, a, data, op == Reduction::mean, prepared);
        storage.upload(data);
        return;
    }
    auto& d = driver(a.device());
    // Empty groups need a valid dummy buffer on some drivers.
    void* args[]{Access::get(plan.length() ? a.storage() : dst.storage()), Access::get(dst.storage())};
    dispatch(d, prepared, args, plan.rows(),
             [&] { return source::reduce(d.api_kind, a.dtype(), plan, op, d.desc.fp64, a.origin()); });
}

Array reduce(const View& a, Reduction op, const std::optional<Axes>& axes, bool keep) {
    const ReductionPlan plan(a.layout(), axes, keep);
    Array dst(a.device(), reduction_type(a.dtype(), op), plan.shape());
    reduce_into(a, op, axes, keep, View(dst));
    return dst;
}

Array reduce(const Array& a, Reduction op, const std::optional<Axes>& axes, bool keep) {
    return reduce(View(a), op, axes, keep);
}

Array matmul(const Array& a, const Array& b) {
    if (a.shape().size() != 2 || b.shape().size() != 2 || a.shape()[1] != b.shape()[0])
        throw ShapeError("matmul requires (m,k) and (k,n)");
    Array result(a.device(), a.dtype(), {a.shape()[0], b.shape()[1]});
    matmul_into(View(a), View(b), View(result));
    return result;
}

void matmul_into(const View& a, const View& b, const View& result) {
    run_matrix(plan_matmul(a, b, &result), a, b, result);
}

void run_matrix(const WorkPlan& work, const View& a, const View& b, const View& result,
                detail::PreparedLaunch* prepared) {
    const auto m = a.shape()[0], k = a.shape()[1], n = b.shape()[1];
    if (!m || !n) return;
    if (work.staged) {
        const View tmp(Array(a.device(), a.dtype(), {m, n}));
        auto direct = work;
        direct.staged = false;
        run_matrix(direct, a, b, tmp, prepared);
        copy_into(tmp, result);
        return;
    }
    if (!k) {
        Array zero(a.device(), a.dtype(), {});
        zero.upload(std::vector<std::byte>(zero.bytes()));
        copy_into(View(zero, {{m, n}, {0, 0}}, 0, false), result);
        return;
    }
    const auto cells = m * n; // validated by the output allocation
    auto& d = driver(a.device());
    const Product p{a.dtype(), m, k, n, d.desc.fp64, a, b, result};
    Array ids(a.device(), DType::float32, {cells});
    Array counter(a.device(), DType::float32, {1});
    auto run = [&](Pass pass, std::size_t blocks, const Array* previous = nullptr) {
        unsigned count = 0;
        counter.upload(std::as_bytes(std::span{&count, 1}));
        void* args[]{Access::get(a.storage()),      Access::get(b.storage()),
                     Access::get(result.storage()), Access::get(ids),
                     Access::get(counter),          previous ? Access::get(*previous) : nullptr};
        dispatch(
            d, previous && prepared ? prepared->refinement() : prepared,
            std::span{args}.first(previous ? 6 : 5), memory::checked_product(blocks, p.lanes),
            [&] { return source::product(d.api_kind, p, pass); }, p.lanes);
        counter.download(std::as_writable_bytes(std::span{&count, 1}));
        if (count > blocks && pass != Pass::tiled) throw std::runtime_error("invalid GPU replay count");
        if (count > cells) throw std::runtime_error("invalid GPU replay count");
        return count;
    };
    const bool rows = work.rows;
    const auto tiles = ((m + p.rows() - 1) / p.rows()) * ((n + p.cols() - 1) / p.cols());
    auto count = rows ? run(Pass::row, cells) : run(Pass::tiled, tiles);
    if (count && !rows && p.screen()) {
        Array previous = std::move(ids);
        ids = Array(a.device(), DType::float32, {count});
        count = run(Pass::refine, count, &previous);
    }
    if (count) review::matrix(a, b, result, ids, p, count);
}

} // namespace radix::gpu
