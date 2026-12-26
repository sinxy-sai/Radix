#pragma once
#include "driver.hpp"
#include "library.hpp"
#include <limits>
#include <unordered_map>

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

template<class Context>
struct Native : Driver {
    struct Module { void *handle{}, *function{}; };
    std::unordered_map<std::string, Module> modules;
    const ModuleApi& api;
    Context context;

    Native(ApiKind kind, const ModuleApi& functions, Context ctx)
        : Driver(kind), api(functions), context(std::move(ctx)) {}

    ~Native() override {
        if (!context.enter()) return;
        for (auto& item : modules) api.unload(item.second.handle);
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

    void launch(const std::string& src, std::span<void* const> params,
                std::size_t count, unsigned block) override {
        Scope scope(context);
        if (!block) block = 128;
        const auto grid = 1 + (count-1)/block;
        if (grid > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw ShapeError("GPU grid exceeds driver limit");
        auto it = modules.find(src);
        if (it == modules.end()) {
            ++stats.compilations;
            auto binary = compile(src);
            Module module;
            check_native(api.load(&module.handle, binary.data()),"GPU module load");
            try {
                check_native(api.lookup(&module.function,module.handle,"run"),"GPU kernel lookup");
                if (modules.size() >= 64) {
                    auto old = modules.begin();
                    check_native(api.sync(),"GPU module eviction");
                    ++stats.synchronizations;
                    api.unload(old->second.handle);
                    modules.erase(old);
                }
                it = modules.emplace(src,module).first;
            } catch (...) {
                api.unload(module.handle);
                throw;
            }
        }
        std::vector<void*> values(params.begin(),params.end()), args;
        for (auto& ptr : values) args.push_back(&ptr);
        check_native(api.launch(it->second.function,static_cast<unsigned>(grid),1,1,block,1,1,
                                0,nullptr,args.data(),nullptr),"GPU kernel launch");
        ++stats.launches;
    }
};

}  // namespace radix::gpu
