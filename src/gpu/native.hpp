#pragma once
#include "driver.hpp"
#include "library.hpp"
#include <limits>
#include <array>

namespace radix::gpu {

// CUDA Driver and HIP Module share this launch ABI on 64-bit platforms.
// The compiler and context management remain vendor-specific.
struct ModuleApi {
    int (*load)(void**,const void*);
    int (*unload)(void*);
    int (*lookup)(void**,void*,const char*);
    int (*launch)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**);
    int (*sync)();
    int (*release)(void*);

    ModuleApi(const Library& lib, bool cuda) :
        load(lib.symbol<decltype(load)>(cuda ? "cuModuleLoadData" : "hipModuleLoadData")),
        unload(lib.symbol<decltype(unload)>(cuda ? "cuModuleUnload" : "hipModuleUnload")),
        lookup(lib.symbol<decltype(lookup)>(cuda ? "cuModuleGetFunction" : "hipModuleGetFunction")),
        launch(lib.symbol<decltype(launch)>(cuda ? "cuLaunchKernel" : "hipModuleLaunchKernel")),
        sync(lib.symbol<decltype(sync)>(cuda ? "cuCtxSynchronize" : "hipDeviceSynchronize")),
        release(lib.symbol<decltype(release)>(cuda ? "cuMemFree_v2" : "hipFree")) {}
};

inline void check_native(int status, const char* action) {
    if (status) throw std::runtime_error(std::string(action)+" failed ("+std::to_string(status)+")");
}

// Both drivers take the address of each argument on the host. Keep
// those addresses stable until launch without allocating per buffer.
template<std::size_t N>
struct LaunchArguments {
    std::array<void*, N> values;
    std::array<void*, N + 1> addresses;
    explicit LaunchArguments(std::span<void* const> params) {
        if (params.size() > N) throw ShapeError("too many GPU kernel arguments");
        for (std::size_t i = 0; i < params.size(); ++i) {
            values[i] = params[i];
            addresses[i] = &values[i];
        }
    }
    LaunchArguments(const LaunchArguments&) = delete;
    LaunchArguments& operator=(const LaunchArguments&) = delete;
};

template<class Context>
struct Native : Driver {
    struct Module { void *handle{}, *function{}; };
    KernelCache<Module> modules;
    const ModuleApi& api;
    Context context;

    Native(ApiKind kind, const ModuleApi& functions, Context ctx)
        : Driver(kind), api(functions), context(std::move(ctx)) {}

    ~Native() override {
        if (!context.enter()) return;
        modules.clear([&](Module m) { api.unload(m.handle); });
        context.leave();
    }

    struct Scope {
        Context& ctx;
        explicit Scope(Context& c) : ctx(c) {
            if (!ctx.enter()) throw std::runtime_error("cannot activate GPU context");
        }
        ~Scope() { ctx.leave(); }
    };

    Memory buffer(void* p) {
        return {p, [ctx=context, free=api.release](void* ptr) mutable {
            if (!ctx.enter()) return;
            free(ptr);
            ctx.leave();
        }};
    }

    void synchronize() override {
        Scope scope(context);
        check_native(api.sync(),"GPU synchronize");
    }

    virtual std::vector<char> compile(const std::string&) = 0;

    void launch(KernelKey& key, std::span<void* const> params,
                std::size_t count, unsigned block) override {
        Scope scope(context);
        if (!block) block = 128;
        const auto grid = 1 + (count-1)/block;
        if (grid > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw ShapeError("GPU grid exceeds driver limit");
        auto* hit = modules.find(key);
        if (!hit) {
            ++stats.compilations;
            auto binary = compile(*key.text);
            Module module;
            check_native(api.load(&module.handle, binary.data()),"GPU module load");
            try {
                check_native(api.lookup(&module.function,module.handle,"run"),"GPU kernel lookup");
                hit = &modules.insert(key, module, [&](Module old) {
                    check_native(api.sync(),"GPU module eviction");
                    ++stats.synchronizations;
                    api.unload(old.handle);
                });
            } catch (...) {
                api.unload(module.handle);
                throw;
            }
        }
        LaunchArguments<max_kernel_buffers> args(params);
        check_native(api.launch(hit->function,static_cast<unsigned>(grid),1,1,block,1,1,
                                0,nullptr,args.addresses.data(),nullptr),"GPU kernel launch");
        ++stats.launches;
    }
};

}  // namespace radix::gpu
