#pragma once

#include "tile.hpp"
#include "core/memory/buffer_access.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <tuple>
#include <variant>

namespace radix::tensor::host {

struct Register {
    Read src;
    Write dst;

    template <Storage T> void assign(std::span<T> x) {
        dst = x;
        src = VectorView<T>(x);
    }
};

using Registers = std::vector<Register>;

// One destination can be supplied by the caller. Multi-output blocks
// hold their own arrays until every result has been computed.
struct TileOutputs {
    std::span<HostArray> arrays;
    Write external{};
};

template <Storage T> VectorView<T> read(const Registers& regs, std::size_t reg, std::size_t n) {
    return std::get<VectorView<T>>(regs[reg].src).first(n);
}

template <Storage T>
void gather(std::span<T> dst, const HostView& src, std::ptrdiff_t start, std::ptrdiff_t step) {
    constexpr auto width = static_cast<std::ptrdiff_t>(sizeof(T));
    const auto* data = src.data + start * width;
    if (step == 1) {
        std::memcpy(dst.data(), data, dst.size_bytes());
    } else if (!step) {
        T value;
        std::memcpy(&value, data, sizeof(T));
        std::fill(dst.begin(), dst.end(), value);
    } else {
        for (std::size_t i = 0; i < dst.size(); ++i)
            std::memcpy(dst.data() + i, data + static_cast<std::ptrdiff_t>(i) * step * width, sizeof(T));
    }
    if constexpr (std::same_as<T, Mask>)
        for (auto& v : dst) v = v == Mask::no ? Mask::no : Mask::yes;
}

// Addresses belong to this worker for one invocation. Rebinding a tile
// only changes external registers and reloads gathered inputs.
class Tile {
    const TileCode& code_;
    Typed<Buffer, std::tuple> buffers_;
    Registers regs_;

public:
    Tile(const TypedProgram& p, const TileCode& code, std::size_t size)
        : code_(code), regs_(p.types().size()) {
        for (std::size_t id = 0; id < code.slot.size(); ++id) {
            const auto slot = code.slot[id];
            if (slot == TileCode::external) continue;
            storage_type(p.types()[id], [&]<Storage T> {
                // At most one allocation per dtype. Keep every slot aligned
                // even for tiles shorter than a vector.
                constexpr auto lanes = memory::alignment / sizeof(T);
                const auto pitch = ((size + lanes - 1) / lanes) * lanes;
                auto& buffer = std::get<Buffer<T>>(buffers_);
                if (buffer.empty()) {
                    const auto count = code.counts[type_index<T>];
                    buffer = memory::detail::BufferAccess::output<T>(memory::checked_product(pitch, count));
                }
                regs_[id].assign(buffer.span().subspan(slot * pitch, size));
            });
        }
    }

    const Registers& bind(const IterationPlan& it, std::span<const HostView> inputs, const TypedProgram& p,
                          const TileOutputs& results, std::size_t row, std::size_t start, std::size_t n) {
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto& x = inputs[i];
            const auto step = it.step(i);
            const auto offset = it.offset(i, row) + static_cast<std::ptrdiff_t>(start) * step;
            if (code_.slot[i] == TileCode::external) {
                storage_type(x.type, [&]<Storage T>() {
                    regs_[i].src = VectorView<T>{reinterpret_cast<const T*>(x.data) + offset, n};
                });
            } else {
                std::visit([&](auto dst) { gather(dst.first(n), x, offset, step); }, regs_[i].dst);
            }
        }
        // The last layout in an IterationPlan describes the dense output.
        const auto base = static_cast<std::size_t>(it.offset(inputs.size(), row)) + start;
        if (results.arrays.empty()) {
            auto& dest = regs_[p.outputs().front()];
            std::visit([&](auto span) { dest.assign(span.subspan(base, n)); }, results.external);
        } else {
            for (std::size_t j = 0; j < results.arrays.size(); ++j) {
                auto& dest = regs_[p.outputs()[j]];
                std::visit([&](auto& a) { dest.assign(a.span().subspan(base, n)); }, results.arrays[j]);
            }
        }
        return regs_;
    }
};

} // namespace radix::tensor::host
