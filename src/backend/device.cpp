#include "driver.hpp"
#include <radix/core/execution.hpp>
#include <limits>
#include "numeric/accumulator.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <stdexcept>

namespace radix::gpu {

// Every driver uses one ordered queue. Reuse on that queue needs no fence.
// The final Array (including reshapes) can die on another thread or while
// the submission mutex is held. Cache returns neither allocate nor take it.
class Pool {
    struct Block {
        std::size_t bytes{};
        Memory memory;
    };
    std::mutex mutex_;
    std::array<Block, 64> blocks_{};
    std::size_t count_{};
    PoolInfo stats_{};

    void recycle(Block block) noexcept {
        std::lock_guard lock(mutex_);
        if (count_ == blocks_.size() || block.bytes > stats_.limit_bytes - stats_.cached_bytes) return;
        stats_.cached_bytes += block.bytes;
        blocks_[count_++] = std::move(block);
    }

    Block take(std::size_t bytes) {
        std::lock_guard lock(mutex_);
        for (auto i = count_; i-- > 0;) {
            if (blocks_[i].bytes != bytes) continue;
            auto block = std::move(blocks_[i]);
            if (i != --count_) blocks_[i] = std::move(blocks_[count_]);
            stats_.cached_bytes -= bytes;
            ++stats_.hits;
            return block;
        }
        ++stats_.misses;
        return {bytes, {}};
    }

public:
    explicit Pool(std::size_t total) {
        stats_.limit_bytes = std::min<std::size_t>(total / 16, 256u << 20);
    }

    PoolInfo info() {
        std::lock_guard lock(mutex_);
        return stats_;
    }

    void trim(std::optional<std::size_t> limit = {}) {
        std::array<Block, 64> release;
        std::lock_guard lock(mutex_);
        if (limit) stats_.limit_bytes = *limit;
        while (stats_.cached_bytes > limit.value_or(0)) {
            --count_;
            stats_.cached_bytes -= blocks_[count_].bytes;
            release[count_] = std::move(blocks_[count_]);
        }
    }

    Memory acquire(Driver& driver, std::size_t bytes) {
        auto block = take(bytes);
        if (!block.memory) {
            try { block.memory = driver.allocate(bytes); }
            catch (...) {
                if (!info().cached_bytes) throw;
                trim();
                block.memory = driver.allocate(bytes);
            }
        }
        void* p = block.memory.get();
        return Memory(p, [pool = std::weak_ptr{driver.pool}, block = std::move(block)](void*) mutable {
            if (auto owner = pool.lock()) owner->recycle(std::move(block));
        });
    }
};

namespace {

const Drivers& drivers() {
    static const auto list = [] {
        Drivers result;
        [[maybe_unused]] auto probe = [&](auto discover) {
            // A broken or missing vendor installation must not mask the others.
            try { discover(result); } catch (const std::runtime_error&) {}
        };
#ifdef RADIX_USE_OPENCL
        probe(discover_opencl);
#endif
#ifdef RADIX_USE_CUDA
        probe(discover_cuda);
#endif
#ifdef RADIX_USE_HIP
        probe(discover_hip);
#endif
#ifdef RADIX_USE_METAL
        probe(discover_metal);
#endif
        for (auto& d : result) d->pool = std::make_shared<Pool>(d->desc.bytes);
        return result;
    }();
    return list;
}

Driver& driver(int device) {
    if (device < 0 || static_cast<std::size_t>(device) >= drivers().size())
        throw std::invalid_argument("GPU index unavailable");
    return *drivers()[device];
}

std::size_t width(DType type) {
    return (wide_type(type) ? 8u : 4u) * (complex_type(type) ? 2u : 1u);
}

template<Real T>
std::vector<T> host_copy(const Array& array) {
    std::vector<T> data(array.bytes()/sizeof(T));
    array.download(std::as_writable_bytes(std::span{data}));
    return data;
}

}  // namespace

struct Access {
    static void* get(const Array& a) { return a.memory_.get(); }
};

std::vector<Device> devices() {
    std::vector<Device> result;
    for (auto& d : drivers()) result.push_back(d->desc);
    return result;
}

void synchronize(int device) {
    auto& d = driver(device);
    std::lock_guard lock(d.mutex);
    d.synchronize();
}

PoolInfo pool_info(int device) { return driver(device).pool->info(); }

void clear_cache(int device) { driver(device).pool->trim(); }

void set_cache_limit(int device, std::size_t bytes) { driver(device).pool->trim(bytes); }

Array::Array(int device, DType type, Shape shape)
    : device_(device), type_(type), shape_(std::move(shape)) {
    auto& d = driver(device);
    if (type < DType::float32 || type > DType::complex128 || (wide_type(type) && !d.desc.fp64))
        throw std::invalid_argument("unsupported device dtype");
    bytes_ = memory::checked_product(element_count(shape_), width(type));
    if (!bytes_) return;
    std::lock_guard lock(d.mutex);
    memory_ = d.pool->acquire(d, bytes_);
}

Array Array::reshape(Shape shape) const {
    if (element_count(shape) != element_count(shape_)) throw ShapeError("cannot change device array size");
    auto result = *this;
    result.shape_ = std::move(shape);
    return result;
}

void Array::upload(std::span<const std::byte> data) {
    if (data.size() != bytes_) throw ShapeError("incorrect GPU upload length");
    if (!bytes_) return;
    auto& d = driver(device_);
    std::lock_guard lock(d.mutex);
    d.write(memory_.get(), data);
}

void Array::download(std::span<std::byte> data) const {
    if (data.size() != bytes_) throw ShapeError("incorrect GPU download length");
    if (!bytes_) return;
    auto& d = driver(device_);
    std::lock_guard lock(d.mutex);
    d.read(memory_.get(), data);
}

Array evaluate(const tensor::Program& p, std::span<const Array> inputs) {
    if (inputs.empty() || inputs.size() != p.inputs()) throw ShapeError("incorrect GPU input count");
    const auto device = inputs.front().device();
    const auto type = inputs.front().dtype();
    auto& d = driver(device);
    Shape shape;
    std::vector<void*> args;
    for (const auto& a : inputs) {
        if (a.device() != device || a.dtype() != type) throw std::invalid_argument("GPU inputs must match");
        shape = broadcast_shape(shape, a.shape());
        args.push_back(Access::get(a));
    }
    for (auto op : p.code())
        if (op.op == tensor::Operation::divide && type == DType::float32 && !d.desc.accurate_divide)
            throw std::invalid_argument("device cannot guarantee correctly rounded FP32 division");
    Array result(device, type, shape);
    if (!result.bytes()) return result;
    args.push_back(Access::get(result));
    auto src = source::program(d.api_kind, p, inputs, shape);
    std::lock_guard lock(d.mutex);
    d.launch(src, args, element_count(shape), 0);
    return result;
}

namespace {

template<Real T, Real Partial>
void finish_sum(const Array& src, const ReductionPlan& plan, std::size_t groups,
                const std::vector<std::array<Partial,4>>& partials, std::span<std::byte> dst) {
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
            if (host.empty()) host = host_copy<T>(src);
            const auto index = plan.base(row/channels) + plan.offset(i);
            return std::pair{host[channels*index + row%channels], T{1}};
        });
        std::memcpy(dst.data()+row*sizeof(T), &result, sizeof(T));
    }
}

using source::Product;
using source::Pass;

void submit(Driver& d, const std::string& code, std::span<void* const> args,
            std::size_t count, unsigned block = 0) {
    std::lock_guard lock(d.mutex);
    d.launch(code, args, count, block);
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
            if (x.empty()) { x=host_copy<T>(left); y=host_copy<T>(right); }
            const auto part = term%channels;
            return std::pair{part && !ch ? -x[term] : x[term], y[term-part+(part^ch)]};
        };
        const T result = underflow ? numeric::exact<T>(k*channels,terms)
                                   : total.finish(k*channels,terms);
        std::memcpy(dst.data()+ch*sizeof(T),&result,sizeof(T));
    }
}

}  // namespace

void dot(const Array& a, const Array& b, std::span<std::byte> dst) {
    if (a.device()!=b.device() || a.dtype()!=b.dtype())
        throw std::invalid_argument("GPU dot requires one device and one dtype");
    if (a.shape().size()!=1 || a.shape()!=b.shape() || dst.size()!=width(a.dtype()))
        throw ShapeError("GPU dot requires equal vectors and a scalar output");
    const auto k=a.shape()[0];
    if (!k) { std::fill(dst.begin(),dst.end(),std::byte{}); return; }
    auto& d=driver(a.device());
    const auto groups=std::min<std::size_t>(1024,1+(k-1)/1024);
    const Product plan{a.dtype(),1,k,1,d.desc.fp64};
    Array parts(a.device(),plan.fp64 ? DType::float64 : DType::float32,
                {groups,complex_type(plan.type) ? 8u : 4u});
    void* args[]{Access::get(a),Access::get(b),Access::get(parts)};
    submit(d,source::product(d.api_kind,plan,Pass::dot,groups),args,groups*plan.lanes,plan.lanes);
    if (!plan.fp64) finish_dot<float,float>(a,b,parts,dst);
    else if (wide_type(plan.type)) finish_dot<double,double>(a,b,parts,dst);
    else finish_dot<float,double>(a,b,parts,dst);
}

void sum(const Array& src, const std::optional<Axes>& axes, bool keepdims, std::span<std::byte> dst) {
    const ReductionPlan plan({src.shape(), contiguous_strides(src.shape())}, axes, keepdims);
    if (dst.size() != memory::checked_product(plan.rows(), width(src.dtype())))
        throw ShapeError("incorrect GPU reduction output size");
    if (!plan.rows()) return;
    if (!plan.length()) { std::fill(dst.begin(), dst.end(), std::byte{}); return; }
    auto& d = driver(src.device());
    const auto block = std::bit_ceil(static_cast<unsigned>(std::min<std::size_t>(128, plan.length())));
    const auto groups = std::min<std::size_t>(512, 1 + (plan.length()-1)/8192);
    const auto count = memory::checked_product(plan.rows(), groups*(complex_type(src.dtype()) ? 2 : 1));
    const auto n = memory::checked_product(count, block);
    Array temp(src.device(), d.desc.fp64 ? DType::float64 : DType::float32, {count,4});
    const auto code = source::reduction(d.api_kind, plan, src.dtype(), block, groups, d.desc.fp64);
    {
        std::lock_guard lock(d.mutex);
        void* args[]{Access::get(src), Access::get(temp)};
        d.launch(code, args, n, block);
    }
    if (!d.desc.fp64) {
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

Array component(const Array& a, bool phase) {
    if (!complex_type(a.dtype())) throw std::invalid_argument("expected a complex device array");
    Array result(a.device(), wide_type(a.dtype()) ? DType::float64 : DType::float32, a.shape());
    if (!a.bytes()) return result;
    auto& d = driver(a.device());
    const auto n = element_count(a.shape());
    const auto src = source::component(d.api_kind,a.dtype(),phase,n);
    void* args[]{Access::get(a),Access::get(result)};
    std::lock_guard lock(d.mutex);
    d.launch(src,args,n,0);
    return result;
}

Array cast(const Array& a, DType target) {
    if (target == a.dtype()) return a;
    if (!can_cast(a.dtype(), target)) throw std::invalid_argument("lossy GPU conversion");
    Array result(a.device(),target,a.shape());
    if (!a.bytes()) return result;
    auto& d = driver(a.device());
    const auto n = element_count(a.shape());
    const auto src = source::cast(d.api_kind,a.dtype(),target,n);
    void* args[]{Access::get(a),Access::get(result)};
    std::lock_guard lock(d.mutex);
    d.launch(src,args,n,0);
    return result;
}

Array matmul(const Array& a, const Array& b) {
    if (a.device() != b.device() || a.dtype() != b.dtype())
        throw std::invalid_argument("GPU matmul requires one device and one dtype");
    if (a.shape().size()!=2 || b.shape().size()!=2 || a.shape()[1]!=b.shape()[0])
        throw ShapeError("matmul requires (m,k) and (k,n)");
    const auto m = a.shape()[0], k = a.shape()[1], n = b.shape()[1];
    Array result(a.device(), a.dtype(), {m,n});
    if (!result.bytes()) return result;
    if (!k) {
        result.upload(std::vector<std::byte>(result.bytes()));
        return result;
    }
    if (m==1 && n==1) {
        std::array<std::byte,16> scalar;
        auto bytes=std::span{scalar}.first(result.bytes());
        dot(a.reshape({k}),b.reshape({k}),bytes);
        result.upload(bytes);
        return result;
    }
    const auto cells = m*n; // validated by the output allocation
    if (cells > std::numeric_limits<unsigned>::max())
        throw ShapeError("GPU product exceeds compact index range");
    auto& d = driver(a.device());
    const Product p{a.dtype(),m,k,n,d.desc.fp64};
    Array ids(a.device(),DType::float32,{cells});
    Array counter(a.device(),DType::float32,{1});
    auto run = [&](Pass pass, std::size_t blocks, const Array* previous = nullptr) {
        unsigned count = 0;
        counter.upload(std::as_bytes(std::span{&count,1}));
        void* args[]{Access::get(a),Access::get(b),Access::get(result),Access::get(ids),
                     Access::get(counter),previous ? Access::get(*previous) : nullptr};
        submit(d,source::product(d.api_kind,p,pass),std::span{args}.first(previous ? 6 : 5),
               memory::checked_product(blocks,p.lanes),p.lanes);
        counter.download(std::as_writable_bytes(std::span{&count,1}));
        if (count>blocks && pass!=Pass::tiled) throw std::runtime_error("invalid GPU replay count");
        if (count>cells) throw std::runtime_error("invalid GPU replay count");
        return count;
    };
    const bool rows = n==1 || (cells<=128 && k>=128);
    const auto tiles = ((m+p.rows()-1)/p.rows())*((n+p.cols()-1)/p.cols());
    auto count = rows ? run(Pass::row,cells) : run(Pass::tiled,tiles);
    if (count && !rows && p.screen()) {
        Array previous = std::move(ids);
        ids = Array(a.device(),DType::float32,{count});
        count = run(Pass::refine,count,&previous);
    }
    if (count) {
        if (wide_type(a.dtype())) repair<double>(a,b,result,ids,p,count);
        else repair<float>(a,b,result,ids,p,count);
    }
    return result;
}

}  // namespace radix::gpu
