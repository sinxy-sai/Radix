#pragma once

#include <radix/core/broadcast.hpp>
#include <radix/core/memory.hpp>
#include <radix/core/types.hpp>
#include <algorithm>
#include <initializer_list>
#include <numeric>
#include <type_traits>
#include <utility>

namespace radix {

// A non-owning view. The owner must outlive all slices and permutations.
template<class T> requires Storage<std::remove_const_t<T>>
class ArrayView {
public:
    using value_type = std::remove_const_t<T>;

    ArrayView(std::span<T> storage, Shape shape)
        : ArrayView(storage, shape, contiguous_strides(shape), 0) {}

    ArrayView(std::span<T> storage, Shape shape, Strides steps, std::size_t origin = 0)
        : layout_{std::move(shape), std::move(steps)} {
        auto [lo, hi] = offset_range(layout_.shape, layout_.strides);
        if (origin > storage.size() || (hi >= 0 &&
            (static_cast<std::size_t>(-lo) > origin || static_cast<std::size_t>(hi) >= storage.size() - origin)))
            throw ShapeError("view exceeds storage");
        if (hi >= 0) (void)memory::checked_product(static_cast<std::size_t>(hi - lo + 1), sizeof(T));
        data_ = origin ? storage.data() + origin : storage.data();
    }

    template<class U> requires (std::is_const_v<T> && std::same_as<U, value_type>)
    ArrayView(const ArrayView<U>& view) : data_(view.data()), layout_(view.layout()) {}

    [[nodiscard]] T* data() const noexcept { return data_; }
    // Smallest backing span, including gaps. A reversed view need not
    // start at data() and a broadcast needs no repeated storage.
    [[nodiscard]] std::span<T> storage() const {
        const auto [lo, hi] = offset_range(shape(), strides());
        if (hi < 0) return {data_, std::size_t{0}};
        return {data_ + lo, static_cast<std::size_t>(hi - lo + 1)};
    }
    [[nodiscard]] const Layout& layout() const noexcept { return layout_; }
    [[nodiscard]] const Shape& shape() const noexcept { return layout_.shape; }
    [[nodiscard]] const Strides& strides() const noexcept { return layout_.strides; }
    [[nodiscard]] std::size_t rank() const noexcept { return shape().size(); }
    [[nodiscard]] std::size_t size() const { return element_count(shape()); }
    [[nodiscard]] bool contiguous() const { return is_contiguous(shape(), strides()); }

    // Read in logical row-major order without reshaping noncontiguous storage.
    T& flat(std::size_t index) const {
        if (index>=size()) throw ShapeError("index outside view");
        std::ptrdiff_t offset=0;
        for (auto j=rank(); j-- && index;) {
            offset+=static_cast<std::ptrdiff_t>(index%shape()[j])*strides()[j];
            index/=shape()[j];
        }
        return data_[offset];
    }

    T& at(std::span<const std::size_t> indices) const {
        if (indices.size() != rank()) throw ShapeError("incorrect number of indices");
        std::ptrdiff_t offset = 0;
        for (std::size_t i = 0; i < rank(); ++i) {
            if (indices[i] >= shape()[i]) throw ShapeError("index outside view");
            offset += static_cast<std::ptrdiff_t>(indices[i]) * strides()[i];
        }
        return data_[offset];
    }
    T& at(std::initializer_list<std::size_t> indices) const {
        return at(std::span<const std::size_t>(indices.begin(), indices.size()));
    }

    [[nodiscard]] ArrayView slice(std::ptrdiff_t axis, std::size_t start, std::size_t count,
                                  std::ptrdiff_t step = 1) const {
        auto i = normalize_axis(axis, rank());
        if (!step || start > shape()[i] || (count && start == shape()[i])) throw ShapeError("invalid slice");
        if (count) {
            const auto room = step < 0 ? start : shape()[i] - 1 - start;
            const auto magnitude = step < 0 ? std::size_t{0} - std::size_t(step) : std::size_t(step);
            if (count - 1 > room / magnitude) throw ShapeError("slice outside view");
        }
        auto result = *this;
        result.layout_.shape[i] = count;
        if (result.size()) result.data_ += static_cast<std::ptrdiff_t>(start) * strides()[i];
        result.layout_.strides[i] = count > 1 ? stride_product(strides()[i], step) : 0;
        return result;
    }

    [[nodiscard]] ArrayView transpose(Shape order = {}) const {
        if (order.empty()) {
            order.resize(rank());
            std::iota(order.rbegin(), order.rend(), std::size_t{0});
        }
        if (order.size() != rank()) throw ShapeError("permutation rank mismatch");
        std::vector<bool> seen(rank());
        auto result = *this;
        for (std::size_t i = 0; i < rank(); ++i) {
            const auto axis = order[i];
            if (axis >= rank() || seen[axis]) throw ShapeError("invalid axis permutation");
            seen[axis] = true;
            result.layout_.shape[i] = shape()[axis];
            result.layout_.strides[i] = strides()[axis];
        }
        return result;
    }

    [[nodiscard]] ArrayView reshape(Shape shape) const {
        if (!contiguous() || element_count(shape) != size()) throw ShapeError("reshape requires contiguous storage of equal size");
        return ArrayView(std::span<T>{data_, size()}, std::move(shape));
    }

    [[nodiscard]] ArrayView<const value_type> broadcast_to(Shape target) const {
        auto steps = broadcast_strides(layout_, target);
        const auto [lo, hi] = offset_range(target, steps);
        const auto width = static_cast<std::size_t>(hi - lo + 1);
        return {{width ? data_ + lo : data_, width}, std::move(target), std::move(steps),
                static_cast<std::size_t>(-lo)};
    }

private:
    T* data_{};
    Layout layout_;
};

}  // namespace radix
