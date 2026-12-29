#include "review.hpp"
#include <radix/core/execution.hpp>
#include <limits>
#include "core/numeric/accumulator.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <stdexcept>
#include <utility>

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

// One host page per operand. Read zero-stride axes only once and map
// repeated terms back to their original logical positions during rounding.
bool repeated(const Layout& layout) {
    for (std::size_t i=0; i<layout.shape.size(); ++i)
        if (layout.shape[i]>1 && !layout.strides[i]) return true;
    return false;
}

template<Real T>
class Reader {
    const View& src_;
    Layout layout_, compact_;
    std::size_t origin_, capacity_, count_, first_{};
    unsigned component_, channels_;
    Pages& pages_;
    std::span<const T> page_;

    std::size_t logical(std::size_t index) const {
        if (layout_.shape.size()==compact_.shape.size()) return index;
        if (count_==1) return 0;
        std::size_t result=0, stride=1;
        for (auto i=layout_.shape.size(); i--;) {
            const auto n=layout_.shape[i];
            if (layout_.strides[i]) {
                result += (index%n)*stride;
                stride *= n;
            }
            index /= n;
        }
        return result;
    }

    void fetch(std::size_t i) {
        first_ = (i/capacity_)*capacity_;
        const auto size = std::min(capacity_,count_-first_);
        page_=pages_.read<T>({origin_,component_,first_},size*channels_,capacity_*sizeof(T)*channels_,
            [&](std::span<T> dst) {
                auto& d = driver(src_.device());
                Array buffer(src_.device(),dtype_of<T>,{size,channels_});
                void* args[]{Access::get(src_.storage()),Access::get(buffer)};
                auto kernel=source::window(d.api_kind,src_.dtype(),compact_,origin_,first_,size,component_,channels_);
                submit(d, std::move(kernel), args, size);
                buffer.download(std::as_writable_bytes(dst));
            });
    }
public:
    Reader(Pages& pages, const View& src, Layout layout, std::size_t origin, std::size_t budget,
           unsigned component, unsigned channels)
        : src_(src), layout_(std::move(layout)), origin_(origin),
          capacity_(std::max<std::size_t>(1,budget/sizeof(T)/channels)),
          component_(component), channels_(channels), pages_(pages) {
        for (std::size_t i=0; i<layout_.shape.size(); ++i) if (layout_.strides[i]) {
            compact_.shape.push_back(layout_.shape[i]);
            compact_.strides.push_back(layout_.strides[i]);
        }
        count_ = element_count(compact_.shape);
    }
    std::size_t unique_count() const noexcept { return count_; }

    const T* unique(std::size_t i) {
        if (i<first_ || i-first_>=page_.size()/channels_) fetch(i);
        return page_.data()+(i-first_)*channels_;
    }

    const T* operator()(std::size_t position) { return unique(logical(position)); }
};

template<Real T, Real Partial>
void finish_sum(const View& src, const ReductionPlan& plan, std::size_t groups,
                const std::vector<std::array<Partial,4>>& partials, std::span<std::byte> dst, std::size_t first, Pages& pages, bool mean) {
    using Acc = numeric::Accumulator<T>;
    struct Pending { std::size_t component; Acc accumulator; };
    const auto channels = complex_type(src.dtype()) ? 2u : 1u;
    const bool shared = repeated(plan.outer());
    const bool segmented = shared || repeated(plan.inner()) || plan.length()>page_budget/sizeof(T);
    struct LastRow { std::size_t origin{}; T value{}; bool valid{}; };
    std::array<LastRow,2> previous{};
    const auto limit = std::max<std::size_t>(1,page_budget/sizeof(T)/plan.length());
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
            const auto load = [&](std::size_t i) { return terms[j*plan.length()+i]; };
            const auto result = mean ? item.accumulator.finish_mean(plan.length(),load)
                                     : item.accumulator.finish(plan.length(), [&](std::size_t i) {
                                           return std::pair{load(i),T{1}};
                                       });
            std::memcpy(dst.data()+item.component*sizeof(T),&result,sizeof(T));
        }
        replayed += pending.size();
        pending.clear();
    };
    for (auto row=first; row<first+partials.size()/groups; ++row) {
        Acc value;
        for (auto i=(row-first)*groups; i<(row-first+1)*groups; ++i) {
            const auto& v = partials[i];
            value.merge(Acc::bounded(v[0],v[1],v[2]));
        }
        if (auto rounded = mean ? value.certified_mean(plan.length()) : value.certified(plan.length()))
            std::memcpy(dst.data()+row*sizeof(T),&*rounded,sizeof(T));
        else if (segmented) {
            const auto origin=src.origin()+plan.base(row/channels);
            const auto ch=static_cast<unsigned>(row%channels);
            auto& last=previous[ch];
            if (!shared || !last.valid || last.origin!=origin) {
                Reader<T> input(pages,src,plan.inner(),origin,page_budget,ch,1);
                const auto count=input.unique_count();
                if (mean) {
                    // Every unique term has the same multiplicity, which
                    // cancels in the ratio before either operand is rounded.
                    last={origin,numeric::exact_mean<T>(count,[&](std::size_t i) {
                        return *input.unique(i);
                    }),true};
                } else if (count<plan.length()) {
                    // All terms occur equally often. Multiply their exact
                    // contributions before rounding, never the rounded sum.
                    numeric::ExactSum<T> exact;
                    const auto copies=plan.length()/count;
                    for (std::size_t i=0; i<count; ++i) exact.repeat(*input.unique(i),T{1},copies);
                    last={origin,exact.rounded(),true};
                } else {
                    last={origin,value.finish(count,[&](std::size_t i) {
                        return std::pair{*input.unique(i),T{1}};
                    }),true};
                }
            }
            std::memcpy(dst.data()+row*sizeof(T),&last.value,sizeof(T));
            ++replayed;
        } else {
            pending.push_back({row,value});
            if (pending.size()==limit) replay();
        }
    }
    replay();
    record(src.device(),replayed);
}

template<Real T, class Pair>
T channel_product(std::size_t k, unsigned channels, unsigned ch, const Pair& pair,
                  bool conjugate=false, std::size_t copies=1, bool exact=false) {
    const auto n=memory::checked_product(k,channels);
    auto product = [&](std::size_t term) {
        const auto part = term%channels;
        const auto [x,y] = pair(term/channels);
        return std::pair{part && (conjugate!=(!ch)) ? -x[part] : x[part], y[part^ch]};
    };
    if (copies==1) return exact ? numeric::exact<T>(n,product) : numeric::products<T>(n,product);
    numeric::ExactSum<T> sum;
    for (std::size_t i=0; i<n; ++i) {
        const auto [x,y]=product(i);
        sum.repeat(x,y,copies);
    }
    return sum.rounded();
}

// Wide or repeated operands cannot be materialized for a retry. Page
// through the exception list and each row/column in logical term order.
template<Real T>
void repair_pages(const View& left, const View& right, const View& dst, const Array& ids,
                  const Product& p, std::size_t count) {
    const unsigned channels = complex_type(p.type) ? 2 : 1;
    const auto device = left.device();
    auto& d = driver(device);
    Pages rows,columns;
    constexpr std::size_t batch = 4096;
    const auto& a=left.layout().strides;
    const auto& b=right.layout().strides;
    const bool shared=!a[0] || !b[1];
    const auto terms=!a[1] && !b[0] ? std::size_t{1} : p.k;
    for (std::size_t start=0; start<count; start+=batch) {
        const auto n=std::min(batch,count-start);
        Array indices(device,ids.dtype(),{n});
        copy_into(View(ids,{{n},{1}},start,false),View(indices));
        std::vector<unsigned> cells(n);
        indices.download(std::as_writable_bytes(std::span{cells}));
        std::vector<T> corrected(n*channels);
        std::map<std::pair<std::size_t,std::size_t>,std::size_t> seen;
        for (std::size_t i=0; i<n; ++i) {
            const auto row=cells[i]/p.n, col=cells[i]%p.n;
            if (row>=p.m) throw ShapeError("invalid product review index");
            const auto ra=left.origin()+row*a[0], cb=right.origin()+col*b[1];
            if (shared) {
                const auto [it,inserted]=seen.try_emplace(std::pair{ra,cb},i);
                if (!inserted) {
                    std::copy_n(corrected.data()+it->second*channels,channels,corrected.data()+i*channels);
                    continue;
                }
            }
            Reader<T> x(rows,left,{{p.k},{a[1]}},ra,page_budget/2,0,channels);
            Reader<T> y(columns,right,{{p.k},{b[0]}},cb,page_budget/2,0,channels);
            for (unsigned ch=0; ch<channels; ++ch)
                corrected[i*channels+ch]=channel_product<T>(terms,channels,ch,
                    [&](std::size_t j){ return std::pair{x(j),y(j)}; },false,p.k/terms);
        }
        Array patch(device,p.type,{n});
        patch.upload(std::as_bytes(std::span{corrected}));
        void* args[]{Access::get(indices),Access::get(patch),Access::get(dst.storage())};
        submit(d,source::scatter(d.api_kind,p,n),args,n);
    }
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
    const auto budget = page_budget/width(p.type)/p.k;
    const bool sparse = count<(p.m+p.n)/2 && count<=budget/2;
    if ((sparse && count>1) || repeated(left.layout()) || repeated(right.layout()) ||
        (!sparse && p.m+p.n>budget) || count>page_budget/width(p.type))
        return repair_pages<T>(left,right,dst,ids,p,count);
    std::vector<T> a, b, pairs, corrected(count*channels);
    std::vector<unsigned> cells;
    if (sparse) {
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
    const auto n = memory::checked_product(k,channels);
    std::vector<std::array<Partial,4>> sums(parts.bytes()/(4*sizeof(Partial)));
    parts.download(std::as_writable_bytes(std::span{sums}));
    std::size_t replayed = 0;
    Pages rows,columns;
    // Drop only jointly broadcast dimensions. Flattened vdot also accepts
    // different shapes, whose zero strides need not identify the same pairs.
    auto a=left.layout(), b=right.layout();
    if (a.shape==b.shape) {
        for (std::size_t j=0; j<a.shape.size(); ++j)
            if (!a.strides[j] && !b.strides[j]) a.shape[j]=b.shape[j]=1;
    }
    const auto terms=element_count(a.shape);
    Reader<T> x(rows,left,std::move(a),left.origin(),page_budget/2,0,channels);
    Reader<T> y(columns,right,std::move(b),right.origin(),page_budget/2,0,channels);
    for (unsigned ch=0; ch<channels; ++ch) {
        using Acc = numeric::Accumulator<T>;
        Acc total;
        bool underflow = false;
        for (auto i=ch; i<sums.size(); i+=channels) {
            const auto& v=sums[i];
            total.merge(Acc::bounded(v[0],v[1],v[2]));
            underflow |= v[3]!=0;
        }
        auto result=underflow ? std::optional<T>{} : total.certified(n);
        if (!result) {
            result=channel_product<T>(terms,channels,ch,
                [&](std::size_t j){ return std::pair{x(j),y(j)}; },conjugate,k/terms,underflow);
            ++replayed;
        }
        std::memcpy(dst.data()+ch*sizeof(T),&*result,sizeof(T));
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
         std::span<std::byte> dst, std::size_t first, Pages& pages, bool mean) {
    const auto count = temp.shape()[0];
    if (temp.dtype()==DType::float32) {
        // FP32-only hardware. Merge the two components and their absolute
        // error bounds in binary64 on the host, with the same replay guard.
        std::vector<std::array<float,4>> partials(count);
        temp.download(std::as_writable_bytes(std::span{partials}));
        return finish_sum<float>(src, plan, groups, partials, dst, first, pages, mean);
    }
    std::vector<std::array<double,4>> partials(count);
    temp.download(std::as_writable_bytes(std::span{partials}));
    if (wide_type(src.dtype())) finish_sum<double>(src, plan, groups, partials, dst, first, pages, mean);
    else finish_sum<float>(src, plan, groups, partials, dst, first, pages, mean);
}

void matrix(const View& a, const View& b, const View& result, const Array& ids, const Product& p, std::size_t count) {
    if (wide_type(a.dtype())) repair<double>(a,b,result,ids,p,count);
    else repair<float>(a,b,result,ids,p,count);
    record(a.device(),count*(complex_type(a.dtype()) ? 2u : 1u));
}

}  // namespace radix::gpu::review
