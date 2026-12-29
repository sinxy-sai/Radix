#pragma once
#include "kernel_cache.hpp"
#include <radix/gpu.hpp>
#include <mutex>
#include <cstdint>

namespace radix::gpu {

inline constexpr std::size_t max_kernel_buffers = 64;
enum class ApiKind { opencl, cuda, hip, metal };
using Memory = std::shared_ptr<void>;
class Pool;

// Drivers own contexts, queues and compiled modules. All submissions to one
// driver are ordered. Buffer deleters may run on any caller thread.
struct Driver {
    const ApiKind api_kind;
    Device desc{};
    Statistics stats{};  // Protected by mutex, including module-cache updates.
    std::mutex mutex;
    std::shared_ptr<Pool> pool;
    explicit Driver(ApiKind kind) : api_kind(kind) {}
    virtual ~Driver() = default;
    virtual Memory allocate(std::size_t bytes) = 0;
    virtual void write(void*, std::span<const std::byte>) = 0;
    virtual void read(void*, std::span<std::byte>) = 0;
    virtual void synchronize() = 0;
    // Return false only before submission. A launch failure is never retried.
    virtual bool fixed(std::string_view, std::span<void* const>, std::size_t, std::size_t) { return false; }
    virtual void launch(KernelKey& source, std::span<void* const> params,
                        std::size_t count, unsigned block) = 0;
};

struct Access {
    static void* get(const Array& a) { return a.memory_.get(); }
};
Driver& driver(int device);
#ifdef _WIN32
void stop_buffer_cache() noexcept;
#endif
std::size_t width(DType type);
// Dynamic parameters are data. Only text is used as the compiled-module key.
struct KernelCode {
    std::string text;
    std::vector<std::uint32_t> words;
};
void submit(Driver&, KernelCode, std::span<void* const>, std::size_t, unsigned block = 0);

WorkPlan sum_work(int, DType, const ReductionPlan&, bool stage, bool mean = false);
WorkPlan dot_work(int, DType, std::size_t length, bool flat);
WorkPlan matrix_work(int, DType, std::size_t m, std::size_t k, std::size_t n, bool stage);

void run_mask(const ReductionPlan&, const View&, bool every, const View&, detail::PreparedLaunch* = nullptr);
void run_sum(const WorkPlan&, const ReductionPlan&, const View&, std::span<std::byte>, bool mean = false,
               detail::PreparedLaunch* = nullptr);
void run_dot(const WorkPlan&, const View&, const View&, std::span<std::byte>, bool conjugate,
               detail::PreparedLaunch* = nullptr);
void run_matrix(const WorkPlan&, const View&, const View&, const View&,
               detail::PreparedLaunch* = nullptr);
void run_reduction(const WorkPlan&, const ReductionPlan&, const View&, Reduction, const View&,
               detail::PreparedLaunch* = nullptr);

using Drivers = std::vector<std::unique_ptr<Driver>>;
void discover_opencl(Drivers&, std::string&);
void discover_cuda(Drivers&, std::string&);
void discover_hip(Drivers&, std::string&);
void discover_metal(Drivers&, std::string&);

inline bool complex_type(DType type) { return type == DType::complex64 || type == DType::complex128; }
inline bool wide_type(DType type) { return type == DType::float64 || type == DType::complex128; }

namespace source {
// All product kernels use a one-dimensional grid, including on Metal.
// Tiled blocks compute 16x32 real or 8x16 complex outputs. A reduction
// block instead owns one output (or one slice of a long dot).
struct Operand {
    Layout layout;
    std::size_t origin{};
    Operand() = default;
    Operand(const View& v) : layout(v.layout()), origin(v.origin()) {}
};
struct Product {
    DType type;
    std::size_t m, k, n;
    bool fp64;
    Operand left{}, right{}, output{};
    bool conjugate{};
    static constexpr unsigned lanes = 128;
    unsigned rows() const { return complex_type(type) ? 8 : 16; }
    unsigned cols() const { return complex_type(type) ? 16 : 32; }
    bool screen() const { return !complex_type(type) && fp64 && k >= 32 && k <= (1ULL<<40); }
};
enum class Pass { tiled, row, refine, dot };
KernelCode product(ApiKind, const Product&, Pass, std::size_t groups = 1);
KernelCode gather(ApiKind, const Product&, std::size_t count);
KernelCode scatter(ApiKind, const Product&, std::size_t count);
KernelCode program(ApiKind, const tensor::TypedProgram&, std::span<const View>, std::span<const View>);
KernelCode mask(ApiKind, const ReductionPlan&, std::size_t origin, bool every);
KernelCode window(ApiKind, DType, const Layout&, std::size_t origin, std::size_t start,
                  std::size_t count, unsigned component, unsigned channels);
KernelCode gather_terms(ApiKind, const ReductionPlan&, const View&, std::size_t count);
KernelCode reduction(ApiKind, const ReductionPlan&, DType, unsigned block, std::size_t groups, bool fp64, std::size_t origin, std::size_t first=0);
KernelCode copy(ApiKind, DType, const Layout&, std::size_t, const Layout&, std::size_t);
KernelCode reduce(ApiKind, DType, const ReductionPlan&, Reduction, bool, std::size_t origin);
KernelCode cast(ApiKind, const View& src, DType to);
}  // namespace source
}  // namespace radix::gpu
