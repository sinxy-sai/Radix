#include "review.hpp"
#include <radix/core/execution.hpp>
#include <limits>
#include "numeric/accumulator.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <stdexcept>

namespace radix::gpu::review {
using source::Product;

namespace {
void record(int device, std::size_t replayed) {
    auto& d = driver(device);
    std::lock_guard lock(d.mutex);
    ++d.stats.host_reviews;
    d.stats.replayed += replayed;
}

template<Real T>
std::vector<T> host_copy(const Array& array) {
    std::vector<T> data(array.bytes()/sizeof(T));
    array.download(std::as_writable_bytes(std::span{data}));
    return data;
}


template<Real T, Real Partial>
void finish_sum(const View& src, const ReductionPlan& plan, std::size_t groups,
                const std::vector<std::array<Partial,4>>& partials, std::span<std::byte> dst) {
    std::size_t replayed = 0;
    std::vector<T> host;
    const auto channels = complex_type(src.dtype()) ? 2u : 1u;
    for (std::size_t row = 0; row < plan.rows()*channels; ++row) {
        using Acc = numeric::Accumulator<T>;
        Acc value;
        for (auto i = row*groups; i < (row+1)*groups; ++i) {
            const auto& v = partials[i];
            value.merge(Acc::bounded(v[0], v[1], v[2]));
        }
        const auto result = value.finish(plan.length(), [&](std::size_t i) {
            if (!i) ++replayed;
            if (host.empty()) host = host_copy<T>(src.storage());
            const auto index = src.origin() + plan.base(row/channels) + plan.offset(i);
            return std::pair{host[channels*index + row%channels], T{1}};
        });
        std::memcpy(dst.data()+row*sizeof(T), &result, sizeof(T));
    }
    record(src.device(),replayed);
}

template<Real T, class Pair>
T channel_product(std::size_t k, unsigned channels, unsigned ch, const Pair& pair) {
    return numeric::products<T>(k*channels, [&](auto term) {
        const auto part = term%channels;
        const auto [x,y] = pair(term/channels);
        return std::pair{part && !ch ? -x[part] : x[part], y[part^ch]};
    });
}

// Fetch just the requested row/column pairs for sparse exceptions. For a
// dense replay it is cheaper to download each input once. Neither path
// needs the old output, even if only one component was ambiguous.
template<Real T>
void repair(const Array& left, const Array& right, Array& dst, const Array& ids,
            const Product& p, std::size_t count) {
    const unsigned channels = complex_type(p.type) ? 2 : 1;
    const auto device = left.device();
    auto& d = driver(device);
    std::vector<T> a, b, pairs, corrected(count*channels);
    std::vector<unsigned> cells;
    if (count < (p.m + p.n)/2 && count <= (8u << 20)/width(p.type)/p.k) {
        Array packed(device, p.type, {count, p.k, 2});
        void* args[]{Access::get(left), Access::get(right), Access::get(ids), Access::get(packed)};
        submit(d,source::gather(d.api_kind,p,count),args,count*p.k);
        pairs = host_copy<T>(packed);
    } else {
        cells.resize(count);
        {
            std::lock_guard lock(d.mutex);
            d.read(Access::get(ids), std::as_writable_bytes(std::span{cells}));
            d.stats.read_bytes += cells.size()*sizeof(unsigned);
        }
        a = host_copy<T>(left);
        b = host_copy<T>(right);
    }
    const auto work = count > std::numeric_limits<std::size_t>::max()/p.k
        ? std::numeric_limits<std::size_t>::max() : count*p.k;
    const auto team = execution::current_context().schedule(work,count,2*sizeof(T),execution::Work::reduction);
    execution::parallel_for(count, team.workers, [&](std::size_t i) {
        for (unsigned ch=0; ch<channels; ++ch) {
            corrected[i*channels+ch] = channel_product<T>(p.k,channels,ch,[&](auto j) {
                if (!pairs.empty()) {
                    auto x = pairs.data()+2*channels*(i*p.k+j);
                    return std::pair{x,x+channels};
                }
                const auto cell=cells[i];
                return std::pair{a.data()+channels*((cell/p.n)*p.k+j),
                                 b.data()+channels*(j*p.n+cell%p.n)};
            });
        }
    });
    Array patch(device,p.type,{count});
    patch.upload(std::as_bytes(std::span{corrected}));
    void* args[]{Access::get(ids),Access::get(patch),Access::get(dst)};
    submit(d,source::scatter(d.api_kind,p.type,count),args,count);
}

template<Real T, Real Partial>
void finish_dot(const Array& left, const Array& right, const Array& parts, std::span<std::byte> dst) {
    const auto channels = complex_type(left.dtype()) ? 2u : 1u;
    const auto k = left.shape()[0];
    std::vector<std::array<Partial,4>> sums(parts.bytes()/(4*sizeof(Partial)));
    parts.download(std::as_writable_bytes(std::span{sums}));
    std::size_t replayed = 0;
    std::vector<T> x,y;
    for (unsigned ch=0; ch<channels; ++ch) {
        using Acc = numeric::Accumulator<T>;
        Acc total;
        bool underflow = false;
        for (auto i=ch; i<sums.size(); i+=channels) {
            const auto& v=sums[i];
            total.merge(Acc::bounded(v[0],v[1],v[2]));
            underflow |= v[3]!=0;
        }
        auto terms = [&](std::size_t term) {
            if (!term) ++replayed;
            if (x.empty()) { x=host_copy<T>(left); y=host_copy<T>(right); }
            const auto part = term%channels;
            return std::pair{part && !ch ? -x[term] : x[term], y[term-part+(part^ch)]};
        };
        const T result = underflow ? numeric::exact<T>(k*channels,terms)
                                   : total.finish(k*channels,terms);
        std::memcpy(dst.data()+ch*sizeof(T),&result,sizeof(T));
    }
    record(left.device(),replayed);
}

}  // namespace

void dot(const Array& a, const Array& b, const Array& parts, std::span<std::byte> dst) {
    if (parts.dtype()==DType::float32) finish_dot<float,float>(a,b,parts,dst);
    else if (wide_type(a.dtype())) finish_dot<double,double>(a,b,parts,dst);
    else finish_dot<float,double>(a,b,parts,dst);
}

void sum(const View& src, const ReductionPlan& plan, std::size_t groups, const Array& temp,
         std::span<std::byte> dst) {
    const auto count = temp.shape()[0];
    if (temp.dtype()==DType::float32) {
        // FP32-only hardware. Merge the two components and their absolute
        // error bounds in binary64 on the host, with the same replay guard.
        std::vector<std::array<float,4>> partials(count);
        temp.download(std::as_writable_bytes(std::span{partials}));
        return finish_sum<float>(src, plan, groups, partials, dst);
    }
    std::vector<std::array<double,4>> partials(count);
    temp.download(std::as_writable_bytes(std::span{partials}));
    if (wide_type(src.dtype())) finish_sum<double>(src, plan, groups, partials, dst);
    else finish_sum<float>(src, plan, groups, partials, dst);
}

void matrix(const Array& a, const Array& b, Array& result, const Array& ids, const Product& p, std::size_t count) {
    if (wide_type(a.dtype())) repair<double>(a,b,result,ids,p,count);
    else repair<float>(a,b,result,ids,p,count);
    record(a.device(),count*(complex_type(a.dtype()) ? 2u : 1u));
}

}  // namespace radix::gpu::review
