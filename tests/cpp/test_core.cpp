#include <radix/core.hpp>
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <ranges>
#include <type_traits>
#include <utility>

namespace {

using namespace radix;

static_assert(Real<float> && Real<double> && !Real<int> && !Real<Complex<double>>);
static_assert(Scalar<Complex<float>> && Scalar<Complex<double>> && !Scalar<int>);
static_assert(NumericTraits<float>::bits == 32 && NumericTraits<float>::digits == 24);
static_assert(NumericTraits<double>::bits == 64 && NumericTraits<double>::digits == 53);
static_assert(std::same_as<NumericTraits<float>::accumulator_type, double>);
static_assert(!NumericTraits<float>::needs_product_residual);
static_assert(NumericTraits<double>::needs_product_residual);
static_assert(std::ranges::contiguous_range<Buffer<float>>);
static_assert(std::same_as<decltype(std::declval<const Buffer<float>&>().span()), VectorView<float>>);
static_assert(std::is_nothrow_move_constructible_v<Buffer<double>>);
static_assert(std::is_nothrow_move_assignable_v<Buffer<double>>);
static_assert(constants::pi<float> == 0x1.921fb6p+1f && constants::pi<double> == 0x1.921fb54442d18p+1);
static_assert(constants::tau<double> == 2 * constants::pi<double>);

template<Scalar T>
void test_buffer() {
    Buffer<T> empty;
    check(empty.empty() && empty.data() == nullptr && empty.begin() == empty.end(), "empty");
    Buffer<T> a(33);
    check(memory::is_aligned(a.data()) && a.size() == 33, "aligned allocation");
    check(!memory::is_aligned(a.data() + 1), "offset address");
    check(memory::is_aligned(a.data() + 1, alignof(T)), "natural alignment");
    for (const auto& v : a) check(v == T{}, "zero initialization");
    a.span()[1] = T{5};
    const auto snapshot = a;
    a[1] = T{7};
    check(snapshot[1] == T{5} && snapshot.data() != a.data(), "independent copy");
    Buffer<T> slice(snapshot.span().subspan(1, 2));
    check(slice.size() == 2 && slice[0] == T{5} && memory::is_aligned(slice.data()), "copy span");
    const T* original = a.data();
    auto moved = std::move(a);
    check(a.empty() && a.data() == nullptr && moved.data() == original, "move constructor");
    slice = std::move(moved);
    check(moved.span().empty() && slice.data() == original && slice[1] == T{7}, "move assignment");
    empty = snapshot;
    check(empty.data() != snapshot.data() && empty[1] == T{5}, "copy assignment");
    empty = Buffer<T>(0);
    check(empty.empty() && empty.span().empty(), "zero-length assignment");

    constexpr auto limit = std::numeric_limits<std::ptrdiff_t>::max();
    expect_error<SizeOverflowError>([] { Buffer<T> b(limit / sizeof(T) + 1); }, "byte overflow");
}

void test_small_buffers() {
    const void* released;
    {
        Buffer<double> x(5);
        released = x.data();
        for (auto& v : x) v = -1.;
    }
    // The free block must support a different element type and length.
    Buffer<float> y(16);
    check(y.data() == released && memory::is_aligned(y.data()), "reuse small block");
    for (auto v : y) check(v == 0.f && !std::signbit(v), "reuse clears old values");
    y[15] = 7.f;
    auto copy = y;
    auto moved = std::move(y);
    copy[15] = -3.f;
    check(moved.data() == released && !y.data() && moved[15] == 7.f, "independent live buffers");
    Buffer<double> large(9);
    check(memory::is_aligned(large.data()) && large[8] == 0., "above small block limit");
    Buffer<Complex<double>> complex(4);
    check(complex[3] == Complex<double>{} && copy[15] == -3.f, "small complex storage");
}

void test_retained_buffers() {
    // First exercise a full cache, then single hits on that same cache.
    std::array<const void*, 64> released{};
    {
        std::array<Buffer<double>, 64> batch;
        for (std::size_t i = 0; i < batch.size(); ++i) {
            batch[i] = Buffer<double>(5);
            batch[i][4] = static_cast<double>(i + 1);
            released[i] = batch[i].data();
        }
        for (std::size_t i = 0; i < batch.size(); ++i)
            check(batch[i][4] == static_cast<double>(i + 1), "independent retained buffers");
    }
    for (int i = 0; i < 256; ++i) {
        Buffer<float> x(3);
        check(std::ranges::find(released, static_cast<const void*>(x.data())) != released.end(),
              "reuse from a full cache");
        check(x[2] == 0.f && !std::signbit(x[2]), "clear a reused single block");
        x[2] = -1.f;
    }
    // Cross the cache limit with live buffers, then release the excess.
    std::array<Buffer<float>, 97> live;
    for (std::size_t i = 0; i < live.size(); ++i) {
        live[i] = Buffer<float>(16);
        if (i < released.size()) {
            auto it = std::ranges::find(released, static_cast<const void*>(live[i].data()));
            check(it != released.end(), "reuse a batch of small blocks");
            *it = nullptr;
        }
        check(memory::is_aligned(live[i].data()) && live[i][15] == 0.f, "clean retained storage");
        live[i][15] = static_cast<float>(i + 1);
    }
    for (std::size_t i = 0; i < live.size(); ++i)
        check(live[i][15] == static_cast<float>(i + 1), "no alias after cache overflow");
}

void test_memory() {
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    check(memory::checked_product(max, 0) == 0 && memory::checked_product(0, max) == 0, "zero extent");
    check(memory::checked_product(7, 13) == 91, "element count");
    check(!memory::is_aligned(nullptr), "no storage");
    alignas(memory::alignment) float x{};
    check(!memory::is_aligned(&x, 0) && !memory::is_aligned(&x, 3), "invalid alignment");
    expect_error<SizeOverflowError>([] { (void)memory::checked_product(max, 2); }, "product overflow");
}

void test_matrix() {
    const float a[] = {1, 2, -99, 3, 4};
    const MatrixView<float> v(a, 2, 2, 3);
    check(v.row_stride() == 3 && v(1, 0) == 3, "padded matrix view");
    Matrix<double> storage(2, 3);
    check(memory::is_aligned(storage.data()) && storage(1, 2) == 0, "aligned zero matrix");
    storage(1, 2) = 42;
    check(storage.view()(1, 2) == 42 && storage.data()[5] == 42, "row-major ownership");
    auto m = std::move(storage);
    check(storage.view().rows() == 0 && storage.cols() == 0, "moved matrix shape");
    storage = m;
    storage(1, 2) = 7;
    check(m(1, 2) == 42, "matrix deep copy");
    storage = std::move(m);
    check(m.view().cols() == 0 && m.rows() == 0 && storage(1, 2) == 42, "matrix transfer");
    check(MatrixView<double>({}, 2, 0, 0).cols() == 0, "zero width");
    expect_error<ShapeError>([&] { MatrixView<float> bad(a, 2, 2); }, "size mismatch");
    expect_error<ShapeError>([&] { MatrixView<float> bad(a, 2, 2, 1); }, "short stride");
    expect_error<ShapeError>([&] { MatrixView<float> bad(a, 2, 2, 4); }, "short buffer");
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    expect_error<SizeOverflowError>([] { Matrix<double> huge(max, 2); }, "shape overflow");
    expect_error<ShapeError>([&] { MatrixView<float> bad(a, max, 1, max); }, "stride overflow");
}

}  // namespace

int main() {
    test_memory();
    test_small_buffers();
    test_retained_buffers();
    test_buffer<float>();
    test_buffer<double>();
    test_buffer<radix::Complex<float>>();
    test_buffer<radix::Complex<double>>();
    test_matrix();
}
