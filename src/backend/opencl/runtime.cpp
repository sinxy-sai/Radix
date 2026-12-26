#include "api.hpp"
#include "backend/driver.hpp"
#include <unordered_map>

namespace radix::gpu {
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

struct Runtime final : Driver {
    cl_device_id id{};
    cl_context context{};
    cl_command_queue queue{};
    std::unordered_map<std::string, cl_kernel> kernels;

    explicit Runtime(cl_device_id device) : Driver(ApiKind::opencl), id(device) {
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
                (flags & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT) != 0, "opencl"};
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
        ++stats.compilations;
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

    Memory allocate(std::size_t bytes) override {
        start();
        cl_int status{};
        auto handle = api().CreateBuffer(context, CL_MEM_READ_WRITE, bytes, nullptr, &status);
        check(status, "allocate");
        return {handle, [](void* p) { api().ReleaseMemObject(static_cast<cl_mem>(p)); }};
    }

    void write(void* p, std::span<const std::byte> data) override {
        check(api().EnqueueWriteBuffer(queue, static_cast<cl_mem>(p), CL_TRUE, 0, data.size(), data.data(),
                                      0, nullptr, nullptr), "upload");
    }

    void read(void* p, std::span<std::byte> data) override {
        check(api().EnqueueReadBuffer(queue, static_cast<cl_mem>(p), CL_TRUE, 0, data.size(), data.data(),
                                     0, nullptr, nullptr), "download");
    }

    void synchronize() override {
        if (queue) check(api().Finish(queue), "finish");
    }

    void launch(const std::string& source, std::span<void* const> args, std::size_t count,
                unsigned block) override {
        auto kernel = compile(source);
        ++stats.launches;
        for (cl_uint i = 0; i < args.size(); ++i) {
            auto arg = static_cast<cl_mem>(args[i]);
            check(api().SetKernelArg(kernel, i, sizeof(arg), &arg), "set buffer argument");
        }
        const std::size_t local = block;
        check(api().EnqueueNDRangeKernel(queue, kernel, 1, nullptr, &count, block ? &local : nullptr,
                                         0, nullptr, nullptr), "launch");
    }

    ~Runtime() override {
        for (auto& entry : kernels) api().ReleaseKernel(entry.second);
        if (queue) api().ReleaseCommandQueue(queue);
        if (context) api().ReleaseContext(context);
    }
};

}  // namespace

void discover_opencl(Drivers& result, std::string& reason) {
    if (!api().available) return;
    cl_uint n{};
    auto status = api().GetPlatformIDs(0,nullptr,&n);
    if (status == -1001) return; // CL_PLATFORM_NOT_FOUND_KHR
    check(status,"platform count");
    if (!n) return;
    std::vector<cl_platform_id> platforms(n);
    check(api().GetPlatformIDs(n, platforms.data(), nullptr), "platforms");
    int i = -1;
    for (auto platform : platforms) {
        if (api().GetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &n) != CL_SUCCESS || !n) continue;
        std::vector<cl_device_id> ids(n);
        check(api().GetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, n, ids.data(), nullptr), "devices");
        for (auto id : ids) {
            ++i;
            try {
                if (info<cl_bool>(id, CL_DEVICE_AVAILABLE) && info<cl_bool>(id, CL_DEVICE_COMPILER_AVAILABLE))
                    result.push_back(std::make_unique<Runtime>(id));
            } catch (const std::runtime_error& e) { reason += "device "+std::to_string(i)+": "+e.what()+"\n"; }
        }
    }
}

}  // namespace radix::gpu
