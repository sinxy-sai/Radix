#include "driver.hpp"
#include <numeric>
#include <utility>

namespace radix::gpu {

View::View(Array storage)
    : storage_(std::move(storage)), layout_{storage_.shape(), contiguous_strides(storage_.shape())},
      origin_(0), writable_(true) {
}

View::View(Array storage, Layout layout, std::size_t origin, bool writable)
    : storage_(std::move(storage)), layout_(std::move(layout)), origin_(origin), writable_(writable) {
    const auto [lo, hi] = offset_range(shape(), layout_.strides);
    const auto n = element_count(storage_.shape());
    if (origin > n ||
        (hi >= 0 && (static_cast<std::size_t>(-lo) > origin || static_cast<std::size_t>(hi) >= n - origin)))
        throw ShapeError("device view exceeds storage");
    if (writable && !non_overlapping(shape(), layout_.strides)) throw ShapeError("overlapping device output");
}

bool View::identical(const View& b) const {
    return device() == b.device() && dtype() == b.dtype() &&
           Access::get(storage_) == Access::get(b.storage_) && origin_ == b.origin_ && shape() == b.shape() &&
           layout_.strides == b.layout_.strides;
}

bool View::overlaps(const View& b) const {
    if (device() != b.device() || Access::get(storage_) != Access::get(b.storage_) ||
        !element_count(shape()) || !element_count(b.shape()))
        return false;
    const auto [lo, hi] = offset_range(shape(), layout_.strides);
    const auto [other_lo, other_hi] = offset_range(b.shape(), b.layout_.strides);
    if (origin_ + hi < b.origin_ + other_lo || b.origin_ + other_hi < origin_ + lo) return false;
    // A common stride divisor separates interleaved columns even when the
    // bounding intervals overlap. Retain the conservative answer otherwise.
    std::size_t divisor = 0;
    for (const auto* view : {this, &b}) {
        for (std::size_t i = 0; i < view->shape().size(); ++i)
            if (view->shape()[i] > 1) {
                const auto stride = view->layout().strides[i];
                const auto magnitude =
                    stride < 0 ? std::size_t(0) - std::size_t(stride) : std::size_t(stride);
                divisor = std::gcd(divisor, magnitude);
            }
    }
    return !divisor || origin_ % divisor == b.origin_ % divisor;
}

void copy_into(const View& src, const View& dst) {
    if (!dst.writable() || src.device() != dst.device() || src.dtype() != dst.dtype() ||
        src.shape() != dst.shape())
        throw ShapeError("copy requires matching views and a writable destination");
    const auto n = element_count(src.shape());
    if (!n || src.identical(dst)) return;
    if (src.overlaps(dst)) {
        View tmp(Array(src.device(), src.dtype(), src.shape()));
        copy_into(src, tmp);
        copy_into(tmp, dst);
        return;
    }
    auto& d = driver(src.device());
    void* args[]{Access::get(src.storage()), Access::get(dst.storage())};
    auto code =
        source::copy(d.api_kind, src.dtype(), src.layout(), src.origin(), dst.layout(), dst.origin());
    submit(d, std::move(code), args, n);
    std::lock_guard lock(d.mutex);
    ++d.stats.copies;
}

Array cast(const View& a, DType target) {
    if (!can_cast(a.dtype(), target)) throw std::invalid_argument("lossy GPU conversion");
    return convert(a, target);
}

Array convert(const View& a, DType target) {
    Array result(a.device(), target, a.shape());
    if (!result.bytes()) return result;
    if (a.dtype() == target) {
        copy_into(a, View(result));
        return result;
    }
    auto& d = driver(a.device());
    void* args[]{Access::get(a.storage()), Access::get(result)};
    submit(d, source::cast(d.api_kind, a, target), args, element_count(a.shape()));
    return result;
}

} // namespace radix::gpu
