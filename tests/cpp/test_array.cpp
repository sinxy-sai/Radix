#include "check.hpp"
#include <radix/core.hpp>
#include <radix/arithmetic.hpp>
#include <radix/elementary.hpp>
#include <atomic>
#include <barrier>
#include <thread>
#include <limits>
#include <numeric>

namespace {
using namespace radix;

void layouts() {
    Array<double> a({2, 3});
    std::iota(a.span().begin(), a.span().end(), 0.);
    const auto v = a.view();
    auto t = v.transpose();
    check(t.shape() == Shape{3, 2} && t.strides() == Strides{1, 3}, "transpose metadata");
    t.at({2, 1}) = 15;
    check(v.at({1, 2}) == 15 && !t.contiguous(), "shared storage");
    auto r = t.slice(-2, 2, 3, -1);
    check(r.at({0, 1}) == 15 && r.at({2, 0}) == 0, "negative steps");
    check(r.slice(1, 2, 0).size() == 0 && r.transpose().at({1, 2}) == 3, "view composition");
    auto b = v.slice(0, 1, 1).broadcast_to({3, 2, 3});
    static_assert(std::same_as<decltype(b.at({})), const double&>);
    check(b.strides() == Strides{0, 0, 1} && &b.at({1, 0, 2}) == &v.at({1, 2}), "broadcast view");
    check(v.reshape({6}).data() == v.data(), "reshape does not copy");
    check(broadcast_shape({2, 0, 1}, {4}) == Shape{2, 0, 4}, "empty broadcast");
    check(Array<float>({}).size() == 1 && Array<float>({3, 0}).size() == 0, "scalar and empty");
    expect_error<ShapeError>([&]{ (void)t.reshape({6}); }, "reshape noncontiguous");
    expect_error<ShapeError>([&]{ (void)v.transpose({1, 1}); }, "duplicate axis");
    expect_error<ShapeError>([&]{ (void)v.slice(1, 1, 3, -1); }, "slice past beginning");
    expect_error<ShapeError>([&]{ (void)v.slice(1, 1, 1, 0); }, "zero step");
    expect_error<ShapeError>([&]{ (void)v.at({2, 0}); }, "out of bounds");
    expect_error<ShapeError>([&]{ (void)v.broadcast_to({3, 3}); }, "incompatible broadcast");
    expect_error<ShapeError>([&]{ ArrayView<double>(a.span(), {2, 3}, {-3, 1}); }, "invalid origin");
    expect_error<ShapeError>([&]{ ArrayView<double>(a.span(), {2, 4}); }, "invalid extent");
    expect_error<ShapeError>([]{ (void)normalize_axis(-3, 2); }, "invalid axis");
    constexpr auto max = std::numeric_limits<std::ptrdiff_t>::max();
    expect_error<SizeOverflowError>([]{ (void)offset_range({2, 2}, {max, -1}); }, "span overflow");
    expect_error<SizeOverflowError>([]{ (void)stride_product(-max - 1, 1); }, "stride overflow");
    expect_error<SizeOverflowError>([]{ Array<double> bad({0, max, 2}); }, "empty stride overflow");
}

template<Real T>
void traversal() {
    constexpr std::size_t n = 2063;
    Array<T> a({5, 1}), b({n}), c({5, n * 2});
    std::iota(a.span().begin(), a.span().end(), T(1));
    std::iota(b.span().begin(), b.span().end(), T(2));
    auto reversed = b.view().slice(0, n - 1, n, -1);
    auto dst = c.view().slice(1, 1, n, 2);
    map_into({4, 1}, dst, arithmetic::add_into<T>, a.view(), reversed);
    auto even = c.view().slice(1, 0, n, 2);
    map_into(even, elementary::sqrt_into<T>, dst);
    for (std::size_t i = 0; i < 5; ++i) for (std::size_t j = 0; j < n; ++j) {
        const T x = T(n + 2 + i - j);
        check(dst.at({i, j}) == x && even.at({i, j}) == std::sqrt(x), "strided tiles and tails");
    }
    map_into(dst, arithmetic::multiply_add_into<T>, a.view(), reversed, dst);
    check(dst.at({1, 0}) == 3 * (n + 1) + 2, "ternary in place");
    const auto one = a.view().slice(0, 0, 1).broadcast_to(dst.shape());
    map_into(dst, arithmetic::add_into<T>, one, one);
    check(dst.at({1, n-1}) == 2, "all singleton spans");
    expect_error<ShapeError>([&]{ map_into(dst, elementary::log_into<T>, dst.slice(1, n-1, n, -1)); },
                             "unsafe alias");
    expect_error<ShapeError>([&]{ map_into(ArrayView<T>(c.span(), {5,n}, {0,1}),
                                             arithmetic::add_into<T>, a.view(), b.view()); }, "overlapping output");
    check(dst.at({1, n-1}) == 2, "invalid calls did not write");
    Array<T> scalar({});
    scalar.view().at({}) = 9;
    map_into(scalar.view(), elementary::sqrt_into<T>, scalar.view());
    check(scalar.view().at({}) == 3, "rank zero");
    Array<T> empty({0, n});
    map_into(empty.view(), arithmetic::add_into<T>, empty.view(), b.view());
    Array<Complex<double>> z({5, n});
    transform_into({3, 1}, z.view(), [](T x, T y) { return Complex<double>{x+y, x-y}; }, a.view(), reversed);
    check(z.view().at({0, n-1}) == Complex<double>{3., -1.}, "mixed fused transform");
    transform_into(z.view(), [](auto x) { return std::conj(x); }, z.view());
    check(z.view().at({0, n-1}) == Complex<double>{3., 1.}, "complex expression");
}

void storage() {
    alignas(64) std::byte region[4096];
    std::fill_n(region, sizeof(region), std::byte{0xa5});
    std::pmr::monotonic_buffer_resource arena(region, sizeof(region), std::pmr::null_memory_resource());
    memory::Workspace scratch(arena);
    auto* p = scratch.get<float>(64).data();
    check(memory::is_aligned(p, 64) && scratch.get<float>(16).data() == p, "reuse and alignment");
    expect_error<std::bad_alloc>([&]{ scratch.reserve(8192); }, "custom resource");
    check(scratch.capacity() == 256, "failed reserve preserves workspace");
    scratch.release();
    check(!scratch.capacity(), "release");
    Array<double> a({2, 4}, arena);
    Array<Mask> flags({37}, arena);
    Array<Complex<double>> z({8}, arena);
    for (auto value : a.span()) check(value == 0. && !std::signbit(value), "positive zero fill");
    for (auto value : flags.span()) check(value == Mask::no, "mask fill");
    for (auto value : z.span()) check(value == Complex<double>{}, "complex fill");
    a.data()[0] = 1;
    Array<double> denied({0}, *std::pmr::null_memory_resource());
    expect_error<std::bad_alloc>([&] { denied = a; }, "copy honors target allocator");
    expect_error<std::bad_alloc>([&] { denied = std::move(a); }, "move honors target allocator");
    check(!denied.size() && denied.shape() == Shape{0} && a.size() == 8 && a.data()[0] == 1,
          "failed allocation preserves both arrays");
    auto copy = a;
    copy.data()[0] = 2;
    Array<double> moved(std::move(copy)), other({3});
    other = std::move(moved);
    check(a.data()[0] == 1 && other.data()[0] == 2 && copy.size() == 0 && moved.size() == 0, "ownership");
    static_assert(std::is_nothrow_move_constructible_v<Array<double>>);
    check(copy.shape() == Shape{0} && moved.shape() == Shape{0} && copy.view().size() == 0,
          "moved-from shape and view");
    Array<double> scalar({});
    scalar.data()[0] = 9.;
    Array<double> value(std::move(scalar));
    check(value.shape().empty() && value.size() == 1 && value.span()[0] == 9., "scalar ownership");
    check(scalar.shape() == Shape{0} && scalar.view().size() == 0, "moved-from scalar");
    scalar = value;
    check(scalar.shape().empty() && scalar.size() == 1, "reuse moved-from scalar");
    check(memory::is_aligned(other.data(), memory::alignment), "pool alignment");
    const DType types[]{DType::complex64, DType::integer};
    check(promote(types) == DType::complex128 && precision(DType::float32).accumulator == DType::float64,
          "precision policy");
    float input[]{1.f, -0.f, std::numeric_limits<float>::denorm_min()}, result[3];
    double wide[3];
    convert(input, wide);
    convert(wide, result);
    check(std::equal(result, result + 3, input) && std::signbit(result[1]), "exact widening");
    expect_error<ShapeError>([&]{ convert(input, std::span<double>{wide, 2}); }, "length mismatch");
}

void pool() {
    memory::clear_cache();
    check(memory::cached_bytes() == 0, "empty pool");
    Buffer<float> live(65536);
    live[0] = 17;
    {
        Buffer<float> a(65536);
        Buffer<double> b(65536);
        Buffer<double> c(1024 * 1024);
        Buffer<double> d(8);
    }
    check(memory::cached_bytes() <= 65536 * sizeof(double) + memory::alignment, "bounded large slot");
#ifndef __MINGW32__
    check(memory::cached_bytes() == 65536 * sizeof(float) + memory::alignment, "latest large slot");
#endif
    memory::clear_cache();
    check(memory::cached_bytes() == 0 && live[0] == 17, "live allocations survive trim");
}

#ifndef __MINGW32__
void large_pool() {
    constexpr std::size_t count = 1 << 20;
    constexpr std::size_t bytes = count * sizeof(double);
    memory::clear_cache();
    { Buffer<double> first(count); }
    check(memory::cached_bytes() == 0, "one-off large allocation");
    { Array<float> next({2 * count}); std::fill_n(next.data(), next.size(), -1.f); }
    check(memory::cached_bytes() == bytes, "repeated large byte count");
    {
        Buffer<double> reuse(count);
        check(memory::cached_bytes() == 0, "borrowed allocation is live");
        for (auto value : reuse) check(value == 0. && !std::signbit(value), "cleared on reuse");
    }
    { Buffer<double> replace(16384); }
    check(memory::cached_bytes() == 16384 * sizeof(double), "smaller array evicts large allocation");
    memory::clear_cache();
    for (int pass = 0; pass < 2; ++pass) {
        // Hold every reservation until all six workers have reported it.
        // Exercise both explicit trimming and implicit release at thread exit.
        std::atomic<std::size_t> total{};
        std::barrier ready(6);
        {
            std::thread threads[6];
            for (auto& t : threads) t = std::thread([&] {
                { Buffer<double> first(count); }
                { Buffer<double> second(count); }
                total += memory::cached_bytes();
                ready.arrive_and_wait();
                if (pass) memory::clear_cache();
            });
            for (auto& t : threads) t.join();
        }
        check(total == 32 * 1024 * 1024, "shared large allocation budget restored");
    }
}
#endif

void workers() {
    using namespace execution;
    const auto before = current_context();
    check(backend::cpu_info().logical_threads > 0 && thread_limit() >= 1, "CPU capabilities");
    check(Context{3, 10}.participants(10, 10) == 1 && Context{}.participants(0, 5) == 0, "scheduler");
    expect_error<std::runtime_error>([]{
        ScopedContext scope({3, 1, Simd::scalar});
        check(backend::select(backend::Op::add, 32, 2048) == backend::Kernel::scalar, "SIMD cap");
        Array<double> input({8, 1}), row({64}), out({8, 64});
        transform_into(out.view(), [](double, double) -> double {
            check(current_context().simd == Simd::scalar, "worker context");
            throw std::runtime_error("expected");
        }, input.view(), row.view());
    }, "worker error propagation");
    check(current_context().simd == before.simd, "context restoration");
    std::atomic<int> hits{0};
    parallel_for(10, 4, [&](auto) { parallel_for(9, 2, [&](auto) { ++hits; }); });
    check(hits == 90, "nested jobs after exception");
}
}  // namespace

int main() {
    layouts();
    traversal<float>();
    traversal<double>();
    storage();
    pool();
#ifndef __MINGW32__
    large_pool();
#endif
    workers();
}
