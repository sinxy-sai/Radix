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


// A retry must never turn a small view into a full allocation download.
// Pack in logical order only when the storage itself is not that sequence.
template<Real T>
std::vector<T> host_copy(const View& view) {
    if (!view.origin() && is_contiguous(view.shape(),view.layout().strides) &&
        element_count(view.shape())==element_count(view.storage().shape()))
        return host_copy<T>(view.storage());
    Array packed(view.device(),view.dtype(),view.shape());
    copy_into(view,View(packed));
    return host_copy<T>(packed);
}

template<Real T, Real Partial>
void finish_sum(const View& src, const ReductionPlan& plan, std::size_t groups,
                const std::vector<std::array<Partial,4>>& partials, std::span<std::byte> dst) {
    using Acc = numeric::Accumulator<T>;
    struct Pending { std::size_t component; Acc accumulator; };
    const auto channels = complex_type(src.dtype()) ? 2u : 1u;
    const auto limit = std::max<std::size_t>(1,(8u<<20)/sizeof(T)/plan.length());
    std::vector<Pending> pending;
    std::size_t replayed = 0;
    auto replay = [&] {
        if (pending.empty()) return;
        std::vector<std::array<std::uint32_t,2>> ids;
        for (const auto& v : pending) {
            const auto id = static_cast<std::uint64_t>(v.component);
            ids.push_back({static_cast<std::uint32_t>(id),static_cast<std::uint32_t>(id>>32)});
        }
        const auto n = memory::checked_product(pending.size(),plan.length());
        Array indices(src.device(),DType::int32,{ids.size(),2});
        indices.upload(std::as_bytes(std::span{ids}));
        Array batch(src.device(),dtype_of<T>,{n});
        auto& d = driver(src.device());
        void* args[]{Access::get(src.storage()),Access::get(indices),Access::get(batch)};
        submit(d,source::gather_terms(d.api_kind,plan,src,n),args,n);
        const auto terms = host_copy<T>(batch);
        for (std::size_t j=0; j<pending.size(); ++j) {
            const auto& item = pending[j];
            const auto result = item.accumulator.finish(plan.length(), [&](std::size_t i) {
                return std::pair{terms[j*plan.length()+i],T{1}};
            });
            std::memcpy(dst.data()+item.component*sizeof(T),&result,sizeof(T));
        }
        replayed += pending.size();
        pending.clear();
    };
    for (std::size_t row=0; row<plan.rows()*channels; ++row) {
        Acc value;
        for (auto i=row*groups; i<(row+1)*groups; ++i) {
            const auto& v = partials[i];
            value.merge(Acc::bounded(v[0],v[1],v[2]));
        }
        if (auto rounded = value.certified(plan.length()))
            std::memcpy(dst.data()+row*sizeof(T),&*rounded,sizeof(T));
        else {
            pending.push_back({row,value});
            if (pending.size()==limit) replay();
        }
    }
    replay();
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
void repair(const View& left, const View& right, const View& dst, const Array& ids,
            const Product& p, std::size_t count) {
    const unsigned channels = complex_type(p.type) ? 2 : 1;
    const auto device = left.device();
    auto& d = driver(device);
    std::vector<T> a, b, pairs, corrected(count*channels);
    std::vector<unsigned> cells;
    if (count < (p.m + p.n)/2 && count <= (8u << 20)/width(p.type)/p.k) {
        Array packed(device, p.type, {count, p.k, 2});
        void* args[]{Access::get(left.storage()), Access::get(right.storage()), Access::get(ids), Access::get(packed)};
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
    void* args[]{Access::get(ids),Access::get(patch),Access::get(dst.storage())};
    submit(d,source::scatter(d.api_kind,p,count),args,count);
}

template<Real T, Real Partial>
void finish_dot(const View& left, const View& right, const Array& parts, std::span<std::byte> dst, bool conjugate) {
    const auto channels = complex_type(left.dtype()) ? 2u : 1u;
    const auto k = element_count(left.shape());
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
        bool retried = false;
        auto terms = [&](std::size_t term) {
            retried = true;
            if (x.empty()) { x=host_copy<T>(left); y=host_copy<T>(right); }
            const auto part = term%channels;
            return std::pair{part && (conjugate!=(!ch)) ? -x[term] : x[term], y[term-part+(part^ch)]};
        };
        const T result = underflow ? numeric::exact<T>(k*channels,terms)
                                   : total.finish(k*channels,terms);
        replayed += retried;
        std::memcpy(dst.data()+ch*sizeof(T),&result,sizeof(T));
    }
    record(left.device(),replayed);
}

}  // namespace

void dot(const View& a, const View& b, const Array& parts, std::span<std::byte> dst, bool conjugate) {
    if (parts.dtype()==DType::float32) finish_dot<float,float>(a,b,parts,dst,conjugate);
    else if (wide_type(a.dtype())) finish_dot<double,double>(a,b,parts,dst,conjugate);
    else finish_dot<float,double>(a,b,parts,dst,conjugate);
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

void matrix(const View& a, const View& b, const View& result, const Array& ids, const Product& p, std::size_t count) {
    if (wide_type(a.dtype())) repair<double>(a,b,result,ids,p,count);
    else repair<float>(a,b,result,ids,p,count);
    record(a.device(),count*(complex_type(a.dtype()) ? 2u : 1u));
}

}  // namespace radix::gpu::review
