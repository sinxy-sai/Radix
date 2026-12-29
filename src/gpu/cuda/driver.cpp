#include "gpu/native.hpp"
#include <algorithm>
#include <map>
#ifdef RADIX_CUDA_STATIC
#include "cuda_static.hpp"
#endif

namespace radix::gpu {
namespace {

struct Cuda {
    Library driver, rtc;
    explicit Cuda() {
#ifdef _WIN32
        if (!driver.open(L"nvcuda.dll")) throw std::runtime_error("CUDA driver unavailable");
        std::wstring path(32768,L'\0');
        auto size = GetEnvironmentVariableW(L"CUDA_PATH",path.data(),static_cast<DWORD>(path.size()));
        if (!size || size >= path.size()) throw std::runtime_error("CUDA_PATH unavailable");
        path.resize(size);
        for (auto file : {L"\\bin\\x64\\nvrtc64_130_0.dll",L"\\bin\\nvrtc64_130_0.dll",
                          L"\\bin\\nvrtc64_120_0.dll",L"\\bin\\nvrtc64_112_0.dll"})
            if (rtc.open((path+file).c_str(),true)) return;
#else
        if (!driver.open("libcuda.so.1")) throw std::runtime_error("CUDA driver unavailable");
        for (auto name : {"libnvrtc.so","libnvrtc.so.13","libnvrtc.so.12","libnvrtc.so.11.2"})
            if (rtc.open(name)) return;
#endif
        throw std::runtime_error("NVRTC unavailable");
    }
};

struct Functions : ModuleApi {
    const Library& rtc;
#define CUDA_FN(name, args) int (*name) args
    CUDA_FN(init,(unsigned));
    CUDA_FN(count,(int*));
    CUDA_FN(name,(char*,int,int));
    CUDA_FN(memory,(std::size_t*,int));
    CUDA_FN(attr,(int*,int,int));
    CUDA_FN(retain,(void**,int));
    CUDA_FN(drop,(int));
    CUDA_FN(push,(void*));
    CUDA_FN(pop,(void**));
    CUDA_FN(alloc,(void**,std::size_t));
    CUDA_FN(h2d,(void*,const void*,std::size_t));
    CUDA_FN(d2h,(void*,const void*,std::size_t));
    CUDA_FN(create,(void**,const char*,const char*,int,const char* const*,const char* const*));
    CUDA_FN(destroy,(void**));
    CUDA_FN(compile,(void*,int,const char* const*));
    CUDA_FN(log_size,(void*,std::size_t*));
    CUDA_FN(log,(void*,char*));
    CUDA_FN(ptx_size,(void*,std::size_t*));
    CUDA_FN(ptx,(void*,char*));
#undef CUDA_FN

    explicit Functions(const Cuda& libs) : ModuleApi(libs.driver,true), rtc(libs.rtc) {
#define BIND(name, sym) name = libs.driver.symbol<decltype(name)>(#sym)
        BIND(init,cuInit);
        BIND(count,cuDeviceGetCount);
        BIND(name,cuDeviceGetName);
        BIND(memory,cuDeviceTotalMem_v2);
        BIND(attr,cuDeviceGetAttribute);
        BIND(retain,cuDevicePrimaryCtxRetain);
        BIND(drop,cuDevicePrimaryCtxRelease_v2);
        BIND(push,cuCtxPushCurrent_v2);
        BIND(pop,cuCtxPopCurrent_v2);
        BIND(alloc,cuMemAlloc_v2);
        BIND(h2d,cuMemcpyHtoD_v2);
        BIND(d2h,cuMemcpyDtoH_v2);
#undef BIND
#define BIND(name, sym) name = rtc.symbol<decltype(name)>(#sym)
        BIND(create,nvrtcCreateProgram);
        BIND(destroy,nvrtcDestroyProgram);
        BIND(compile,nvrtcCompileProgram);
        BIND(log_size,nvrtcGetProgramLogSize);
        BIND(log,nvrtcGetProgramLog);
        BIND(ptx_size,nvrtcGetPTXSize);
        BIND(ptx,nvrtcGetPTX);
#undef BIND
    }
};

struct CudaContext {
    const Functions& f;
    std::shared_ptr<void> handle;
    CudaContext(const Functions& api, int ordinal) : f(api) {
        void* ctx{};
        check_native(f.retain(&ctx,ordinal),"CUDA retain primary context");
        handle = {ctx,[drop=f.drop,ordinal](void*) { drop(ordinal); }};
    }
    bool enter() { return !f.push(handle.get()); }
    void leave() { void* previous{}; f.pop(&previous); }
};

struct CudaDriver final : Native<CudaContext> {
    const Functions& f;
    std::string target;
    CudaDriver(const Functions& functions, int ordinal) :
        Native(ApiKind::cuda,functions,CudaContext(functions,ordinal)), f(functions) {
        char name[256]{};
        check_native(f.name(name,sizeof(name),ordinal),"CUDA device name");
        auto attr = [&](int id) {
            int value{};
            check_native(f.attr(&value,id,ordinal),"CUDA device attribute");
            return value;
        };
        std::size_t bytes{};
        check_native(f.memory(&bytes,ordinal),"CUDA device memory");
        const auto capability = attr(75)*10+attr(76); // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_{MAJOR,MINOR}
        int count{};
        check_native(f.rtc.symbol<int(*)(int*)>("nvrtcGetNumSupportedArchs")(&count),"NVRTC arch count");
        std::vector<int> arch(count);
        check_native(f.rtc.symbol<int(*)(int*)>("nvrtcGetSupportedArchs")(arch.data()),"NVRTC architectures");
        auto best = std::upper_bound(arch.begin(),arch.end(),capability);
        if (best == arch.begin()) throw std::runtime_error("CUDA architecture unsupported by NVRTC");
#ifdef RADIX_CUDA_STATIC
        stats.cuda_static = sizeof(cuda_ptx)>1 && capability>=75;
#endif
        target = "--gpu-architecture=compute_"+std::to_string(*--best);
        desc = {name,"NVIDIA",bytes,static_cast<unsigned>(attr(16)),true,true,"cuda"};
    }

#ifdef RADIX_CUDA_STATIC
    void* fixed_module{};
    std::map<std::string, void*, std::less<>> fixed_functions;
    ~CudaDriver() override {
        if (fixed_module && context.enter()) {
            api.unload(fixed_module);
            context.leave();
        }
    }

    bool fixed(std::string_view name, std::span<void* const> params, std::size_t count,
               std::size_t length) override {
        if (!stats.cuda_static) return false;
        Scope scope(context);
        if (!fixed_module) {
            void* module{};
            const int status = api.load(&module,cuda_ptx);
            // No compatible binary or PTX revision for this driver.
            if (status==209 || status==222) {
                stats.cuda_static = false;
                return false;
            }
            check_native(status,"CUDA static PTX load");
            fixed_module = module;
        }
        auto it = fixed_functions.find(name);
        if (it == fixed_functions.end()) {
            void* fn{};
            std::string symbol(name);
            check_native(api.lookup(&fn, fixed_module, symbol.c_str()), "CUDA static kernel lookup");
            it = fixed_functions.emplace(std::move(symbol), fn).first;
        }
        // Up to three inputs, one output and the element count.
        LaunchArguments<4> args(params);
        args.addresses[params.size()] = &length;
        const auto grid = 1+(count-1)/128;
        if (grid > 0x7fffffffu) throw ShapeError("CUDA static grid exceeds driver limit");
        check_native(api.launch(it->second,static_cast<unsigned>(grid),1,1,128,1,1,0,nullptr,
                                args.addresses.data(),nullptr),
                     "CUDA static launch");
        ++stats.launches;
        ++stats.static_launches;
        return true;
    }
#endif

    Memory allocate(std::size_t bytes) override {
        Scope scope(context);
        void* ptr{};
        check_native(f.alloc(&ptr,bytes),"CUDA allocation");
        return buffer(ptr);
    }
    void write(void* p, std::span<const std::byte> data) override {
        Scope scope(context);
        check_native(f.h2d(p,data.data(),data.size()),"CUDA upload");
    }
    void read(void* p, std::span<std::byte> data) override {
        Scope scope(context);
        check_native(f.d2h(data.data(),p,data.size()),"CUDA download");
    }
    std::vector<char> compile(const std::string& source) override {
        struct Program {
            const Functions& f;
            void* handle{};
            ~Program() { if (handle) f.destroy(&handle); }
        } program{f};
        check_native(f.create(&program.handle,source.c_str(),"radix.cu",0,nullptr,nullptr),"NVRTC create");
        auto p = program.handle;
        const char* options[]{target.c_str(),"--std=c++17","--fmad=false","--ftz=false",
                              "--prec-div=true","--prec-sqrt=true"};
        std::size_t size{};
        if (f.compile(p,static_cast<int>(std::size(options)),options)) {
            f.log_size(p,&size);
            std::string log(size,'\0');
            if (size) f.log(p,log.data());
            throw std::runtime_error("NVRTC compilation failed: "+log);
        }
        check_native(f.ptx_size(p,&size),"NVRTC PTX size");
        std::vector<char> ptx(size);
        check_native(f.ptx(p,ptx.data()),"NVRTC PTX");
        return ptx;
    }
};
}  // namespace

void discover_cuda(Drivers& result, std::string& reason) {
    static const Cuda libs;
    static const Functions api(libs);
    int count{};
    check_native(api.init(0),"CUDA initialization");
    check_native(api.count(&count),"CUDA device count");
    for (int i=0; i<count; ++i) {
        try { result.push_back(std::make_unique<CudaDriver>(api,i)); }
        catch (const std::runtime_error& e) { reason += "device "+std::to_string(i)+": "+e.what()+"\n"; }
    }
}
}  // namespace radix::gpu
