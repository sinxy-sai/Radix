#pragma once
#include "driver.hpp"
#include <map>
#include <variant>

namespace radix::gpu::review {

inline constexpr std::size_t page_budget = 8u << 20;

// One instance per source and fixed inner layout, discarded after an
// operation. No borrowed device pointer or result survives a later write.
class Pages {
    using Key=std::array<std::size_t,3>; // origin, component, compact page offset
    std::map<Key,std::variant<std::vector<float>,std::vector<double>>> data_;
    std::size_t used_{};
public:
    template<Real T, class Load>
    std::span<const T> read(Key key, std::size_t n, std::size_t budget, Load load) {
        if (const auto it=data_.find(key); it!=data_.end())
            return std::get<std::vector<T>>(it->second);
        const auto bytes=n*sizeof(T);
        if (data_.size()>=4096 || bytes>budget-used_) {
            data_.clear();
            used_=0;
        }
        auto& page=data_[key].template emplace<std::vector<T>>(n);
        load(std::span<T>(page));
        used_+=bytes;
        return page;
    }
};

// Device kernels hand off bounded partials or a compact list of uncertain
// cells. Only this layer may request the original terms for exact replay.
void sum(const View& src, const ReductionPlan&, std::size_t groups, const Array& parts,
         std::span<std::byte> dst, std::size_t first, Pages&, bool mean);
void dot(const View& left, const View& right, const Array& parts, std::span<std::byte> dst, bool conjugate);
void matrix(const View& left, const View& right, const View& dst, const Array& ids,
            const source::Product& plan, std::size_t count);

}  // namespace radix::gpu::review
