#pragma once
#include <radix/gpu.hpp>
#include <mutex>

namespace radix::gpu {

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
    virtual void launch(const std::string& source, std::span<void* const> params,
                        std::size_t count, unsigned block) = 0;
};

struct Access {
    static void* get(const Array& a) { return a.memory_.get(); }
};
Driver& driver(int device);
std::size_t width(DType type);
void submit(Driver&, const std::string&, std::span<void* const>, std::size_t, unsigned block = 0);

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
    bool flat = true;
    Operand() = default;
    Operand(const View& v) : layout(v.layout()), origin(v.origin()),
                             flat(is_contiguous(v.shape(),v.layout().strides)) {}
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
std::string product(ApiKind, const Product&, Pass, std::size_t groups = 1);
std::string gather(ApiKind, const Product&, std::size_t count);
std::string scatter(ApiKind, const Product&, std::size_t count);
std::string program(ApiKind, const tensor::TypedProgram&, std::span<const View>, std::span<const View>);
std::string mask(ApiKind, const ReductionPlan&, std::size_t origin, bool every);
std::string gather_terms(ApiKind, const ReductionPlan&, const View&, std::size_t count);
std::string reduction(ApiKind, const ReductionPlan&, DType, unsigned block, std::size_t groups, bool fp64, std::size_t origin);
std::string copy(ApiKind, DType, const Layout&, std::size_t, const Layout&, std::size_t);
std::string reduce(ApiKind, DType, const ReductionPlan&, Reduction, bool, std::size_t origin);
std::string cast(ApiKind, const View& src, DType to);
}  // namespace source
}  // namespace radix::gpu
