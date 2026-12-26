#include "driver.hpp"
#include <radix/core/execution.hpp>
#include <limits>
#include "review.hpp"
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

struct Discovery {
    Drivers drivers;
    std::vector<BackendStatus> status;
};

const Discovery& discovery() {
    static const auto value=[] {
        Discovery result;
        auto probe=[&](const char* name, void (*discover)(Drivers&, std::string&)) {
            auto before=result.drivers.size();
            std::string reason;
            if (!discover) reason="backend not built";
            else {
                try { discover(result.drivers,reason); }
                catch (const std::runtime_error& e) { reason=e.what(); }
                if (result.drivers.size()==before && reason.empty())
                    reason="no usable device or runtime found";
            }
            result.status.push_back({name,discover!=nullptr,result.drivers.size()-before,reason});
        };
#ifdef RADIX_USE_OPENCL
        probe("opencl",discover_opencl);
#else
        probe("opencl",nullptr);
#endif
#ifdef RADIX_USE_CUDA
        probe("cuda",discover_cuda);
#else
        probe("cuda",nullptr);
#endif
#ifdef RADIX_USE_HIP
        probe("hip",discover_hip);
#else
        probe("hip",nullptr);
#endif
#ifdef RADIX_USE_METAL
        probe("metal",discover_metal);
#else
        probe("metal",nullptr);
#endif
        for (auto& d : result.drivers) d->pool = std::make_shared<Pool>(d->desc.bytes);
        return result;
    }();
    return value;
}

const Drivers& drivers() { return discovery().drivers; }

}  // namespace

Driver& driver(int device) {
    if (device < 0 || static_cast<std::size_t>(device) >= drivers().size())
        throw std::invalid_argument("GPU index unavailable");
    return *drivers()[device];
}

std::size_t width(DType type) {
    if (type==DType::boolean) return 1;
    if (type==DType::int32) return 4;
    return (wide_type(type) ? 8u : 4u) * (complex_type(type) ? 2u : 1u);
}

std::vector<Device> devices() {
    std::vector<Device> result;
    for (auto& d : drivers()) result.push_back(d->desc);
    return result;
}

std::vector<BackendStatus> backend_status() { return discovery().status; }

void synchronize(int device) {
    auto& d = driver(device);
    std::lock_guard lock(d.mutex);
    d.synchronize();
    ++d.stats.synchronizations;
}

PoolInfo pool_info(int device) { return driver(device).pool->info(); }

void clear_cache(int device) { driver(device).pool->trim(); }

void set_cache_limit(int device, std::size_t bytes) { driver(device).pool->trim(bytes); }

Array::Array(int device, DType type, Shape shape)
    : device_(device), type_(type), shape_(std::move(shape)) {
    auto& d = driver(device);
    if ((type < DType::float32 && type!=DType::boolean && type!=DType::int32) ||
        type > DType::complex128 || (wide_type(type) && !d.desc.fp64))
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
    d.stats.written_bytes += data.size();
}

void Array::download(std::span<std::byte> data) const {
    if (data.size() != bytes_) throw ShapeError("incorrect GPU download length");
    if (!bytes_) return;
    auto& d = driver(device_);
    std::lock_guard lock(d.mutex);
    d.read(memory_.get(), data);
    d.stats.read_bytes += data.size();
}

using source::Product;
using source::Pass;

void submit(Driver& d, const KernelCode& code, std::span<void* const> args,
            std::size_t count, unsigned block) {
    std::lock_guard lock(d.mutex);
    // Keep the write and launch ordered together on this driver's queue.
    // The pool may reuse the parameter block only after submission.
    const auto bytes = std::as_bytes(std::span{code.words});
    auto params = d.pool->acquire(d, bytes.size());
    d.write(params.get(),bytes);
    d.stats.written_bytes += bytes.size();
    std::vector<void*> bound{params.get()};
    bound.insert(bound.end(),args.begin(),args.end());
    d.launch(code.text, bound, count, block);
}

namespace {
void check_destination(const View& a, const Shape& shape, const View* out) {
    if (out && (out->device()!=a.device() || !out->writable() || out->dtype()!=a.dtype() || out->shape()!=shape))
        throw ShapeError("invalid GPU destination");
}

bool needs_reduction_buffer(const View& src, Reduction op, const View& dst) {
    return dst.origin() || !is_contiguous(dst.shape(),dst.layout().strides) ||
           element_count(dst.storage().shape())!=element_count(dst.shape()) ||
           (op!=Reduction::sum && src.overlaps(dst));
}

std::size_t partial_bytes(int device, DType type, std::size_t groups) {
    return memory::checked_product(groups,(complex_type(type) ? 8u : 4u)*
        (driver(device).desc.fp64 ? sizeof(double) : sizeof(float)));
}
}  // namespace

WorkPlan plan_sum(const View& a, const ReductionPlan& plan, const View* out) {
    if (a.dtype()<DType::float32 || plan.input().shape!=a.shape() || plan.input().strides!=a.layout().strides)
        throw ShapeError("invalid sum layout or dtype");
    check_destination(a,plan.shape(),out);
    return sum_work(a.device(),a.dtype(),plan,out && needs_reduction_buffer(a,Reduction::sum,*out));
}

WorkPlan sum_work(int device, DType type, const ReductionPlan& plan, bool stage) {
    WorkPlan w{plan.shape()};
    if (!plan.rows()) return w;
    if (stage) {
        w.staged = true;
        w.temporary_bytes = memory::checked_product(plan.rows(),width(type));
    }
    if (!plan.length()) return w;
    w.groups = std::min<std::size_t>(512,1+(plan.length()-1)/8192);
    w.read_bytes = partial_bytes(device,type,memory::checked_product(plan.rows(),w.groups));
    const auto bytes=partial_bytes(device,DType::float32,w.groups);
    w.temporary_bytes += std::min(w.read_bytes,review::page_budget/bytes*bytes);
    w.route = route(device,"sum",type,false);
    return w;
}

WorkPlan plan_dot(const View& a, const View& b, bool conjugate, std::optional<DType> compute) {
    if (a.dtype()<DType::float32 || a.device()!=b.device() || a.dtype()!=b.dtype())
        throw std::invalid_argument("GPU dot requires one device and one dtype");
    const auto type = compute.value_or(a.dtype());
    if (!can_cast(a.dtype(),type) || (wide_type(type) && !driver(a.device()).desc.fp64))
        throw std::invalid_argument("unsupported dot promotion");
    const auto k = element_count(a.shape());
    if ((!conjugate && (a.shape().size()!=1 || b.shape().size()!=1)) || k!=element_count(b.shape()))
        throw ShapeError("GPU dot requires equal lengths");
    if (type!=a.dtype()) {
        using tensor::Operation;
        // Ask the same planner that decides whether a cast can be shared
        // or stored compactly. Distinct slots may be rebound independently.
        tensor::TypedProgram graph({a.dtype(),b.dtype()});
        const auto x=graph.append({Operation::cast,0,0},type);
        const auto y=&a==&b ? x : graph.append({Operation::cast,1,0},type);
        graph.output(graph.append({conjugate ? Operation::vdot : Operation::dot,x,y},type));
        auto exe=compile(a.device(),graph,{a.shape(),b.shape()});
        const std::array<std::optional<View>,2> src{a,b};
        const std::array<std::optional<View>,1> dst{};
        auto binding=gpu::bind(exe,src,dst);
        auto work=binding.blocks.back().work;
        work.temporary_bytes=binding.temporary_bytes;
        return work;
    }
    const bool flat=!a.origin() && !b.origin() && is_contiguous(a.shape(),a.layout().strides) &&
                    is_contiguous(b.shape(),b.layout().strides);
    return dot_work(a.device(),type,k,flat);
}

WorkPlan dot_work(int device, DType type, std::size_t k, bool flat) {
    WorkPlan w{};
    if (!k) return w;
    w.route = route(device,"dot",type,flat);
    w.groups = std::min<std::size_t>(1024,1+(k-1)/1024);
    w.temporary_bytes = w.read_bytes = partial_bytes(device,type,w.groups);
    return w;
}

WorkPlan plan_matmul(const View& a, const View& b, const View* out) {
    if (a.dtype()<DType::float32 || a.device()!=b.device() || a.dtype()!=b.dtype())
        throw std::invalid_argument("GPU matmul requires one device and one dtype");
    if (a.shape().size()!=2 || b.shape().size()!=2 || a.shape()[1]!=b.shape()[0])
        throw ShapeError("matmul requires (m,k) and (k,n)");
    const auto m = a.shape()[0], k = a.shape()[1], n = b.shape()[1];
    check_destination(a,{m,n},out);
    return matrix_work(a.device(),a.dtype(),m,k,n,out && (out->overlaps(a) || out->overlaps(b)));
}

WorkPlan matrix_work(int device, DType type, std::size_t m, std::size_t k, std::size_t n, bool stage) {
    WorkPlan w{{m,n}};
    const auto cells = element_count(w.shape);
    if (!cells) return w;
    if (!k) { w.route = "zero"; w.temporary_bytes = width(type); return w; }
    if (cells>std::numeric_limits<unsigned>::max())
        throw ShapeError("GPU product exceeds compact index range");
    w.route = route(device,"matmul",type,false);
    w.staged = stage;
    w.rows = n==1 || (cells<=128 && k>=128);
    w.read_bytes = sizeof(unsigned);
    w.temporary_bytes = sizeof(unsigned)*(cells+1) + (w.staged ? cells*width(type) : 0);
    return w;
}

void dot(const Array& a, const Array& b, std::span<std::byte> dst) {
    dot(View(a),View(b),dst);
}

void dot(const View& a, const View& b, std::span<std::byte> dst, bool conjugate) {
    run_dot(plan_dot(a,b,conjugate),a,b,dst,conjugate);
}

void run_dot(const WorkPlan& work, const View& a, const View& b, std::span<std::byte> dst, bool conjugate) {
    const auto k = element_count(a.shape());
    if (dst.size()!=width(a.dtype())) throw ShapeError("invalid dot output size");
    if (!k) { std::fill(dst.begin(),dst.end(),std::byte{}); return; }
    auto& d=driver(a.device());
    const auto groups=work.groups;
    const Product plan{a.dtype(),1,k,1,d.desc.fp64,a,b,{},conjugate};
    Array parts(a.device(),plan.fp64 ? DType::float64 : DType::float32,
                {groups,complex_type(plan.type) ? 8u : 4u});
    void* args[]{Access::get(a.storage()),Access::get(b.storage()),Access::get(parts)};
    bool submitted = false;
    if (work.route=="cuda_static") {
        std::lock_guard lock(d.mutex);
        submitted = d.fixed(wide_type(plan.type) ? "dot_f64" : "dot_f32",args,groups*plan.lanes,k);
    }
    if (!submitted)
        submit(d,source::product(d.api_kind,plan,Pass::dot,groups),args,groups*plan.lanes,plan.lanes);
    review::dot(a,b,parts,dst,conjugate);
}

void sum(const Array& src, const std::optional<Axes>& axes, bool keepdims, std::span<std::byte> dst) {
    sum(View(src),axes,keepdims,dst);
}

void run_sum(const WorkPlan& work, const ReductionPlan& plan, const View& src, std::span<std::byte> dst) {
    if (dst.size() != memory::checked_product(plan.rows(), width(src.dtype())))
        throw ShapeError("incorrect GPU reduction output size");
    if (!plan.rows()) return;
    if (!plan.length()) { std::fill(dst.begin(), dst.end(), std::byte{}); return; }
    auto& d = driver(src.device());
    const auto block = std::bit_ceil(static_cast<unsigned>(std::min<std::size_t>(128, plan.length())));
    const auto groups = work.groups;
    const auto count=memory::checked_product(plan.rows(),complex_type(src.dtype()) ? 2 : 1);
    const auto budget=review::page_budget/partial_bytes(src.device(),DType::float32,groups);
    // A component's partials are never split, so the merging order is fixed.
    review::Pages pages;
    for (std::size_t first=0; first<count;) {
        const auto chunk=std::min(count-first,budget);
        Array temp(src.device(),d.desc.fp64 ? DType::float64 : DType::float32,{chunk*groups,4});
        auto code=source::reduction(d.api_kind,plan,src.dtype(),block,groups,d.desc.fp64,src.origin(),first);
        void* args[]{Access::get(src.storage()),Access::get(temp)};
        submit(d,code,args,chunk*groups*block,block);
        review::sum(src,plan,groups,temp,dst,first,pages);
        first+=chunk;
    }
}

void sum(const View& src, const std::optional<Axes>& axes, bool keepdims, std::span<std::byte> dst) {
    const ReductionPlan plan(src.layout(),axes,keepdims);
    run_sum(plan_sum(src,plan),plan,src,dst);
}

Array cast(const View& a, DType target) {
    if (!can_cast(a.dtype(), target)) throw std::invalid_argument("lossy GPU conversion");
    return convert(a,target);
}

Array convert(const View& a, DType target) {
    Array result(a.device(),target,a.shape());
    if (!result.bytes()) return result;
    if (a.dtype()==target) {
        copy_into(a,View(result));
        return result;
    }
    auto& d=driver(a.device());
    void* args[]{Access::get(a.storage()),Access::get(result)};
    submit(d,source::cast(d.api_kind,a,target),args,element_count(a.shape()));
    return result;
}

namespace {
DType reduction_type(DType t, Reduction op) {
    if (op<Reduction::sum || op>Reduction::norm) throw std::invalid_argument("invalid reduction");
    return tensor::collective_result(static_cast<tensor::Operation>(int(tensor::Operation::sum)+int(op)),t);
}
}  // namespace

void reduce_into(const View& a, Reduction op, const std::optional<Axes>& axes, bool keep, const View& dst) {
    const ReductionPlan plan(a.layout(),axes,keep);
    const auto type=reduction_type(a.dtype(),op);
    if (dst.dtype()!=type || a.device()!=dst.device() || !dst.writable() || dst.shape()!=plan.shape())
        throw ShapeError("invalid reduction destination");
    if (op==Reduction::minimum || op==Reduction::maximum) {
        if (!plan.length() && plan.rows()) throw ShapeError("empty extrema reduction");
    }
    WorkPlan work{plan.shape()};
    if (op==Reduction::sum) work=plan_sum(a,plan,&dst);
    else work.staged=needs_reduction_buffer(a,op,dst);
    run_reduction(work,plan,a,op,dst);
}

void run_reduction(const WorkPlan& work, const ReductionPlan& plan, const View& a, Reduction op, const View& dst) {
    if (!plan.rows()) return;
    if (work.staged) {
        View tmp(Array(a.device(),dst.dtype(),plan.shape()));
        auto direct=work;
        direct.staged=false;
        run_reduction(direct,plan,a,op,tmp);
        copy_into(tmp,dst);
        return;
    }
    if (op==Reduction::sum) {
        auto storage=dst.storage();
        std::vector<std::byte> data(storage.bytes());
        run_sum(work,plan,a,data);
        storage.upload(data);
        return;
    }
    auto& d=driver(a.device());
    // Empty groups need a valid dummy buffer on some drivers.
    void* args[]{Access::get(plan.length()?a.storage():dst.storage()),Access::get(dst.storage())};
    submit(d,source::reduce(d.api_kind,a.dtype(),plan,op,d.desc.fp64,a.origin()),args,plan.rows());
}

Array reduce(const View& a, Reduction op, const std::optional<Axes>& axes, bool keep) {
    const ReductionPlan plan(a.layout(),axes,keep);
    Array dst(a.device(),reduction_type(a.dtype(),op),plan.shape());
    reduce_into(a,op,axes,keep,View(dst));
    return dst;
}

Array reduce(const Array& a, Reduction op, const std::optional<Axes>& axes, bool keep) {
    return reduce(View(a),op,axes,keep);
}

Array matmul(const Array& a, const Array& b) {
    if (a.shape().size()!=2 || b.shape().size()!=2 || a.shape()[1]!=b.shape()[0])
        throw ShapeError("matmul requires (m,k) and (k,n)");
    Array result(a.device(),a.dtype(),{a.shape()[0],b.shape()[1]});
    matmul_into(View(a),View(b),View(result));
    return result;
}

void matmul_into(const View& a, const View& b, const View& result) {
    run_matrix(plan_matmul(a,b,&result),a,b,result);
}

void run_matrix(const WorkPlan& work, const View& a, const View& b, const View& result) {
    const auto m = a.shape()[0], k = a.shape()[1], n = b.shape()[1];
    if (!m || !n) return;
    if (work.staged) {
        const View tmp(Array(a.device(),a.dtype(),{m,n}));
        auto direct=work;
        direct.staged=false;
        run_matrix(direct,a,b,tmp);
        copy_into(tmp,result);
        return;
    }
    if (!k) {
        Array zero(a.device(),a.dtype(),{});
        zero.upload(std::vector<std::byte>(zero.bytes()));
        copy_into(View(zero,{{m,n},{0,0}},0,false),result);
        return;
    }
    const auto cells = m*n; // validated by the output allocation
    auto& d = driver(a.device());
    const Product p{a.dtype(),m,k,n,d.desc.fp64,a,b,result};
    Array ids(a.device(),DType::float32,{cells});
    Array counter(a.device(),DType::float32,{1});
    auto run = [&](Pass pass, std::size_t blocks, const Array* previous = nullptr) {
        unsigned count = 0;
        counter.upload(std::as_bytes(std::span{&count,1}));
        void* args[]{Access::get(a.storage()),Access::get(b.storage()),Access::get(result.storage()),Access::get(ids),
                     Access::get(counter),previous ? Access::get(*previous) : nullptr};
        submit(d,source::product(d.api_kind,p,pass),std::span{args}.first(previous ? 6 : 5),
               memory::checked_product(blocks,p.lanes),p.lanes);
        counter.download(std::as_writable_bytes(std::span{&count,1}));
        if (count>blocks && pass!=Pass::tiled) throw std::runtime_error("invalid GPU replay count");
        if (count>cells) throw std::runtime_error("invalid GPU replay count");
        return count;
    };
    const bool rows = work.rows;
    const auto tiles = ((m+p.rows()-1)/p.rows())*((n+p.cols()-1)/p.cols());
    auto count = rows ? run(Pass::row,cells) : run(Pass::tiled,tiles);
    if (count && !rows && p.screen()) {
        Array previous = std::move(ids);
        ids = Array(a.device(),DType::float32,{count});
        count = run(Pass::refine,count,&previous);
    }
    if (count) review::matrix(a,b,result,ids,p,count);
}

}  // namespace radix::gpu
