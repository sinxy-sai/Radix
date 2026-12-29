#include "launch.hpp"
#include <radix/core/execution.hpp>
#include <limits>
#include <algorithm>
#include <array>
#include <atomic>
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
    explicit Pool(std::size_t total) { stats_.limit_bytes = std::min<std::size_t>(total / 16, 256u << 20); }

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
            try {
                block.memory = driver.allocate(bytes);
            } catch (...) {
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

#ifdef _WIN32
// Neither importing the extension nor shutting it down should probe a GPU.
enum class CacheState { unused, active, stopping };
std::atomic<CacheState> cache_state{CacheState::unused};
#endif

struct Discovery {
    Drivers drivers;
    std::vector<BackendStatus> status;
};

const Discovery& discovery() {
    static const auto value = [] {
        Discovery result;
        auto probe = [&](const char* name, void (*discover)(Drivers&, std::string&)) {
            auto before = result.drivers.size();
            std::string reason;
            if (!discover)
                reason = "backend not built";
            else {
                try {
                    discover(result.drivers, reason);
                } catch (const std::runtime_error& e) {
                    reason = e.what();
                }
                if (result.drivers.size() == before && reason.empty())
                    reason = "no usable device or runtime found";
            }
            result.status.push_back({name, discover != nullptr, result.drivers.size() - before, reason});
        };
#ifdef RADIX_USE_OPENCL
        probe("opencl", discover_opencl);
#else
        probe("opencl", nullptr);
#endif
#ifdef RADIX_USE_CUDA
        probe("cuda", discover_cuda);
#else
        probe("cuda", nullptr);
#endif
#ifdef RADIX_USE_HIP
        probe("hip", discover_hip);
#else
        probe("hip", nullptr);
#endif
#ifdef RADIX_USE_METAL
        probe("metal", discover_metal);
#else
        probe("metal", nullptr);
#endif
        for (auto& d : result.drivers) d->pool = std::make_shared<Pool>(d->desc.bytes);
#ifdef _WIN32
        auto expected = CacheState::unused;
        if (!cache_state.compare_exchange_strong(expected, CacheState::active))
            for (auto& d : result.drivers) d->pool->trim(0);
#endif
        return result;
    }();
    return value;
}

const Drivers& drivers() {
    return discovery().drivers;
}

} // namespace

#ifdef _WIN32
void stop_buffer_cache() noexcept {
    // Releasing a large pool can start driver work. Do it before DLL
    // detach, and prevent arrays still alive at exit from refilling it.
    if (cache_state.exchange(CacheState::stopping) == CacheState::active)
        for (auto& d : drivers()) d->pool->trim(0);
}
#endif

Driver& driver(int device) {
    if (device < 0 || static_cast<std::size_t>(device) >= drivers().size())
        throw std::invalid_argument("GPU index unavailable");
    return *drivers()[device];
}

std::size_t width(DType type) {
    if (type == DType::boolean) return 1;
    if (type == DType::int32) return 4;
    return (wide_type(type) ? 8u : 4u) * (complex_type(type) ? 2u : 1u);
}

std::vector<Device> devices() {
    std::vector<Device> result;
    for (auto& d : drivers()) result.push_back(d->desc);
    return result;
}

std::vector<BackendStatus> backend_status() {
    return discovery().status;
}

void synchronize(int device) {
    auto& d = driver(device);
    std::lock_guard lock(d.mutex);
    d.synchronize();
    ++d.stats.synchronizations;
}

PoolInfo pool_info(int device) {
    return driver(device).pool->info();
}

void clear_cache(int device) {
    driver(device).pool->trim();
}

void set_cache_limit(int device, std::size_t bytes) {
    driver(device).pool->trim(bytes);
}

Array::Array(int device, DType type, Shape shape) : device_(device), type_(type), shape_(std::move(shape)) {
    auto& d = driver(device);
    if (!tensor::register_type(type) || (wide_type(type) && !d.desc.fp64))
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

namespace {
// The caller holds the driver's queue mutex. A prepared block owns an
// immutable allocation. One-shot work recycles it after submission.
Memory upload_parameters(Driver& d, const KernelCode& code) {
    const auto bytes = std::as_bytes(std::span{code.words});
    auto params = d.pool->acquire(d, bytes.size());
    d.write(params.get(), bytes);
    d.stats.written_bytes += bytes.size();
    d.stats.parameter_bytes += bytes.size();
    return params;
}

void launch(Driver& d, KernelKey& key, void* params, std::span<void* const> args, std::size_t count,
            unsigned block) {
    std::array<void*, max_kernel_buffers> bound;
    if (args.size() >= bound.size()) throw ShapeError("too many GPU kernel arguments");
    bound[0] = params;
    std::copy(args.begin(), args.end(), bound.begin() + 1);
    d.launch(key, std::span{bound}.first(1 + args.size()), count, block);
}
} // namespace

void submit(Driver& d, KernelCode code, std::span<void* const> args, std::size_t count,
            unsigned block) {
    std::lock_guard lock(d.mutex);
    auto params = upload_parameters(d, code);
    KernelKey key(std::move(code.text));
    launch(d, key, params.get(), args, count, block);
}

void detail::PreparedLaunch::initialize(Driver& d, KernelCode code) {
    std::lock_guard lock(d.mutex);
    params_ = upload_parameters(d, code);
    key_ = KernelKey(std::move(code.text));
}

void detail::PreparedLaunch::invoke(Driver& d, std::span<void* const> args, std::size_t count,
                                    unsigned block) {
    std::lock_guard lock(d.mutex);
    launch(d, key_, params_.get(), args, count, block);
}

} // namespace radix::gpu
