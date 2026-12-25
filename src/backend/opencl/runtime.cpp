#include <radix/gpu.hpp>
#include <stdexcept>

#ifdef RADIX_USE_OPENCL
#include "api.hpp"
#include "source.hpp"
#include "linalg/reduction.hpp"
#include <array>
#include <mutex>
#include <unordered_map>
#endif

namespace radix::gpu {
#ifdef RADIX_USE_OPENCL
namespace {

Api& api() {
    static Api instance;
    return instance;
}

void check(cl_int status, const char* call) {
    if (status != CL_SUCCESS)
        throw std::runtime_error(std::string("OpenCL ") + call + " failed (" + std::to_string(status) + ")");
}

template<class T>
T info(cl_device_id device, cl_device_info key) {
    T v{};
    check(api().GetDeviceInfo(device, key, sizeof(T), &v, nullptr), "device info");
    return v;
}

std::string text_info(cl_device_id id, cl_device_info key) {
    std::size_t n{};
    check(api().GetDeviceInfo(id, key, 0, nullptr, &n), "device name");
    std::string name(n, '\0');
    check(api().GetDeviceInfo(id, key, n, name.data(), nullptr), "device name");
    if (n && !name.back()) name.pop_back();
    return name;
}

struct Runtime {
    cl_device_id id{};
    Device desc;
    std::mutex mutex;
    cl_context context{};
    cl_command_queue queue{};
    std::unordered_map<std::string, cl_kernel> kernels;

    explicit Runtime(cl_device_id device) : id(device) {
        auto flags = info<cl_device_fp_config>(id, CL_DEVICE_SINGLE_FP_CONFIG);
        constexpr auto required = CL_FP_ROUND_TO_NEAREST | CL_FP_DENORM | CL_FP_INF_NAN;
        if ((flags & required) != required || info<std::size_t>(id, CL_DEVICE_MAX_WORK_GROUP_SIZE) < 128)
            throw std::runtime_error("GPU lacks required floating point capabilities");
        cl_device_fp_config fp64{};
        if (api().GetDeviceInfo(id, CL_DEVICE_DOUBLE_FP_CONFIG, sizeof(fp64), &fp64, nullptr) != CL_SUCCESS)
            fp64 = 0;
        desc = {text_info(id, CL_DEVICE_NAME), text_info(id, CL_DEVICE_VENDOR),
                static_cast<std::size_t>(info<cl_ulong>(id, CL_DEVICE_GLOBAL_MEM_SIZE)),
                info<cl_uint>(id, CL_DEVICE_MAX_COMPUTE_UNITS), (fp64 & required) == required,
                (flags & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT) != 0};
    }

    void start() {
        if (queue) return;
        cl_int status{};
        if (!context) {
            context = api().CreateContext(nullptr, 1, &id, nullptr, nullptr, &status);
            check(status, "create context");
        }
        queue = api().CreateCommandQueue(context, id, 0, &status);
        check(status, "create queue");
    }

    cl_kernel compile(const std::string& src) {
        if (auto it = kernels.find(src); it != kernels.end()) return it->second;
        const char* string = src.c_str();
        cl_int status{};
        auto prog = api().CreateProgramWithSource(context, 1, &string, nullptr, &status);
        check(status, "create program");
        struct Guard {
            cl_program p;
            ~Guard() { api().ReleaseProgram(p); }
        } guard{prog};
        const char* flags = desc.accurate_divide ?
            "-cl-std=CL1.2 -cl-fp32-correctly-rounded-divide-sqrt" : "-cl-std=CL1.2";
        status = api().BuildProgram(prog, 1, &id, flags, nullptr, nullptr);
        if (status != CL_SUCCESS) {
            std::size_t n{};
            api().GetProgramBuildInfo(prog, id, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
            std::string reason(n, '\0');
            if (n) api().GetProgramBuildInfo(prog, id, CL_PROGRAM_BUILD_LOG, n, reason.data(), nullptr);
            throw std::runtime_error("OpenCL compilation failed: " + reason);
        }
        if (kernels.size() >= 64) {
            auto it = kernels.begin();
            api().ReleaseKernel(it->second);
            kernels.erase(it);
        }
        auto k = api().CreateKernel(prog, "run", &status);
        check(status, "create kernel");
        try { kernels.emplace(src, k); }
        catch (...) { api().ReleaseKernel(k); throw; }
        return k;
    }

    ~Runtime() {
        for (auto& entry : kernels) api().ReleaseKernel(entry.second);
        if (queue) api().ReleaseCommandQueue(queue);
        if (context) api().ReleaseContext(context);
    }
};

auto discover() {
    std::vector<std::unique_ptr<Runtime>> result;
    if (!api().available) return result;
    cl_uint n{};
    auto status = api().GetPlatformIDs(0,nullptr,&n);
    if (status == -1001) return result; // CL_PLATFORM_NOT_FOUND_KHR
    check(status,"platform count");
    if (!n) return result;
    std::vector<cl_platform_id> platforms(n);
    check(api().GetPlatformIDs(n, platforms.data(), nullptr), "platforms");
    for (auto platform : platforms) {
        if (api().GetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &n) != CL_SUCCESS || !n) continue;
        std::vector<cl_device_id> ids(n);
        check(api().GetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, n, ids.data(), nullptr), "devices");
        for (auto id : ids) {
            try {
                if (info<cl_bool>(id, CL_DEVICE_AVAILABLE) && info<cl_bool>(id, CL_DEVICE_COMPILER_AVAILABLE))
                    result.push_back(std::make_unique<Runtime>(id));
            } catch (const std::runtime_error&) {
                // A nonconforming device must not disable another vendor's ICD.
            }
        }
    }
    return result;
}

const auto& runtimes() {
    static const auto list = discover();
    return list;
}

Runtime& runtime(int device) {
    if (device < 0 || static_cast<std::size_t>(device) >= runtimes().size())
        throw std::invalid_argument("OpenCL GPU index unavailable");
    return *runtimes()[device];
}

void argument(cl_kernel kernel, cl_uint index, cl_mem buffer) {
    check(api().SetKernelArg(kernel, index, sizeof(buffer), &buffer), "set buffer argument");
}

}  // namespace

struct Allocation {
    cl_mem handle{};
    ~Allocation() { if (handle) api().ReleaseMemObject(handle); }
};

struct Access {
    static cl_mem get(const Array& a) { return a.memory_->handle; }
};

std::vector<Device> devices() {
    std::vector<Device> result;
    for (const auto& r : runtimes()) result.push_back(r->desc);
    return result;
}

void synchronize(int device) {
    auto& r = runtime(device);
    std::lock_guard lock(r.mutex);
    if (r.queue) check(api().Finish(r.queue), "finish");
}

Array::Array(int device, DType type, Shape shape)
    : device_(device), type_(type), shape_(std::move(shape)), memory_(std::make_shared<Allocation>()) {
    auto& r = runtime(device);
    if (type != DType::float32 && (type != DType::float64 || !r.desc.fp64))
        throw std::invalid_argument("unsupported device dtype");
    bytes_ = memory::checked_product(element_count(shape_), type == DType::float32 ? 4 : 8);
    if (!bytes_) return;
    std::lock_guard lock(r.mutex);
    r.start();
    cl_int status{};
    memory_->handle = api().CreateBuffer(r.context, CL_MEM_READ_WRITE, bytes_, nullptr, &status);
    check(status, "allocate");
}

void Array::upload(std::span<const std::byte> data) {
    if (data.size() != bytes_) throw ShapeError("incorrect GPU upload length");
    if (!bytes_) return;
    auto& r = runtime(device_);
    std::lock_guard lock(r.mutex);
    check(api().EnqueueWriteBuffer(r.queue, memory_->handle, CL_TRUE, 0, bytes_, data.data(), 0, nullptr, nullptr),
          "upload");
}

void Array::download(std::span<std::byte> data) const {
    if (data.size() != bytes_) throw ShapeError("incorrect GPU download length");
    if (!bytes_) return;
    auto& r = runtime(device_);
    std::lock_guard lock(r.mutex);
    check(api().EnqueueReadBuffer(r.queue, memory_->handle, CL_TRUE, 0, bytes_, data.data(), 0, nullptr, nullptr),
          "download");
}

Array evaluate(const tensor::Program& p, std::span<const Array> inputs) {
    if (inputs.size() != p.inputs()) throw ShapeError("incorrect GPU input count");
    const auto device = inputs.front().device();
    const auto type = inputs.front().dtype();
    auto& r = runtime(device);
    Shape shape;
    for (const auto& a : inputs) {
        if (a.device() != device || a.dtype() != type) throw std::invalid_argument("GPU inputs must match");
        shape = broadcast_shape(shape, a.shape());
    }
    for (auto op : p.code())
        if (op.op == tensor::Operation::divide && type == DType::float32 && !r.desc.accurate_divide)
            throw std::invalid_argument("device cannot guarantee correctly rounded FP32 division");
    const auto src = source::program(p, inputs, shape);
    const auto n = element_count(shape);
    Array result(device, type, shape);
    if (!n) return result;
    std::lock_guard lock(r.mutex);
    auto kernel = r.compile(src);
    cl_uint i = 0;
    for (const auto& a : inputs) argument(kernel, i++, Access::get(a));
    argument(kernel, i, Access::get(result));
    check(api().EnqueueNDRangeKernel(r.queue,kernel,1,nullptr,&n,nullptr,0,nullptr,nullptr),"evaluate");
    return result;
}

namespace {
template<Real T>
void finish_sum(const Array& src, const ReductionPlan& plan, std::size_t groups,
                const std::vector<std::array<double,4>>& partials, std::span<std::byte> dst) {
    // Read back the source only when the residuals straddle a rounding
    // boundary (or a non-finite operand requires exact replay).
    std::vector<T> host;
    for (std::size_t row = 0; row < plan.rows(); ++row) {
        using Acc = linalg::detail::Accumulator<T>;
        Acc value;
        for (auto i = row*groups; i < (row+1)*groups; ++i) {
            const auto& v = partials[i];
            value.merge(Acc::bounded(v[0], v[1], v[2]));
        }
        const auto result = value.finish(plan.length(), [&](std::size_t i) {
            if (host.empty()) {
                host.resize(src.bytes()/sizeof(T));
                src.download(std::as_writable_bytes(std::span{host}));
            }
            return std::pair{host[plan.base(row)+plan.offset(i)], T{1}};
        });
        std::memcpy(dst.data()+row*sizeof(T), &result, sizeof(T));
    }
}
}  // namespace

void sum(const Array& src, const std::optional<Axes>& axes, bool keepdims, std::span<std::byte> dst) {
    const ReductionPlan plan({src.shape(), contiguous_strides(src.shape())}, axes, keepdims);
    if (dst.size() != memory::checked_product(plan.rows(), src.dtype()==DType::float32 ? 4 : 8))
        throw ShapeError("incorrect GPU reduction output size");
    if (!plan.rows()) return;
    if (!plan.length()) { std::fill(dst.begin(), dst.end(), std::byte{}); return; }
    auto& r = runtime(src.device());
    if (!r.desc.fp64) throw std::invalid_argument("GPU sum needs FP64 with subnormals");
    const auto local = std::bit_ceil(std::min<std::size_t>(128, plan.length()));
    const auto groups = std::min<std::size_t>(512, 1 + (plan.length()-1)/8192);
    const auto count = memory::checked_product(plan.rows(), groups);
    const auto n = memory::checked_product(count, local);
    Array temp(src.device(), DType::float64, {count,4});
    const auto code = source::reduction(plan, src.dtype(), local, groups);
    {
        std::lock_guard lock(r.mutex);
        auto kernel = r.compile(code);
        argument(kernel, 0, Access::get(src));
        argument(kernel, 1, Access::get(temp));
        check(api().EnqueueNDRangeKernel(r.queue,kernel,1,nullptr,&n,&local,0,nullptr,nullptr), "sum");
    }
    std::vector<std::array<double,4>> partials(count);
    temp.download(std::as_writable_bytes(std::span{partials}));
    if (src.dtype() == DType::float32) finish_sum<float>(src, plan, groups, partials, dst);
    else finish_sum<double>(src, plan, groups, partials, dst);
}
#else
namespace {
[[noreturn]] void unavailable() { throw std::runtime_error("Radix built without OpenCL support"); }
}
std::vector<Device> devices() { return {}; }
void synchronize(int) { unavailable(); }
Array::Array(int, DType, Shape) { unavailable(); }
void Array::upload(std::span<const std::byte>) { unavailable(); }
void Array::download(std::span<std::byte>) const { unavailable(); }
Array evaluate(const tensor::Program&, std::span<const Array>) { unavailable(); }
void sum(const Array&, const std::optional<Axes>&, bool, std::span<std::byte>) { unavailable(); }
#endif
}  // namespace radix::gpu
