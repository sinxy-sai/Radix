#include "backend/native.hpp"
#include "compiler.hpp"
#include <algorithm>
#include <cstddef>

namespace radix::gpu {
namespace {

struct Hip : Library {
    Hip() {
#ifdef _WIN32
        if (open(L"amdhip64_7.dll") || open(L"amdhip64_6.dll") || open(L"amdhip64.dll")) return;
#else
        if (open("libamdhip64.so.7") || open("libamdhip64.so.6") || open("libamdhip64.so")) return;
#endif
        throw std::runtime_error("HIP runtime unavailable");
    }
};

// Versioned hipDeviceProp_tR0600 ABI on 64-bit HIP. Keep reserved fields
// opaque and call only the versioned symbol, never hipGetDeviceProperties.
struct Properties {
    char name[256];
    std::byte ids[32];
    std::size_t bytes;
    std::byte limits[92];
    int units;
    std::byte capabilities[768];
    char arch[256];
    std::byte tail[1024];
};
static_assert(offsetof(Properties,units)==388 && offsetof(Properties,arch)==1160);

struct Functions : ModuleApi {
    int (*count)(int*);
    int (*properties)(Properties*,int);
    int (*current)(int*);
    int (*select)(int);
    int (*alloc)(void**,std::size_t);
    int (*copy)(void*,const void*,std::size_t,int);

    explicit Functions(const Hip& lib) : ModuleApi(lib,false),
        count(lib.symbol<decltype(count)>("hipGetDeviceCount")),
        properties(lib.symbol<decltype(properties)>("hipGetDevicePropertiesR0600")),
        current(lib.symbol<decltype(current)>("hipGetDevice")),
        select(lib.symbol<decltype(select)>("hipSetDevice")),
        alloc(lib.symbol<decltype(alloc)>("hipMalloc")),
        copy(lib.symbol<decltype(copy)>("hipMemcpy")) {}
};

struct HipContext {
    const Functions& f;
    int ordinal, previous{};
    bool enter() { return !f.current(&previous) && (ordinal==previous || !f.select(ordinal)); }
    void leave() { if (previous!=ordinal) f.select(previous); }
};

struct HipDriver final : Native<HipContext> {
    const HipCompiler& compiler;
    std::string arch;
    HipDriver(const Functions& f, int i, const HipCompiler& c) :
        Native(ApiKind::hip,f,HipContext{f,i}), compiler(c) {
        Properties props{};
        check_native(f.properties(&props,i),"HIP device properties");
        arch.assign(props.arch,std::find(props.arch,props.arch+sizeof(props.arch),'\0'));
        if (!arch.starts_with("gfx") || !props.bytes || props.units<=0)
            throw std::runtime_error("invalid HIP device properties");
        props.name[sizeof(props.name)-1]=0;
        desc = {props.name,"AMD",props.bytes,static_cast<unsigned>(props.units),true,true,"hip"};
    }

    Memory allocate(std::size_t bytes) override {
        Scope scope(context);
        void* ptr{};
        check_native(context.f.alloc(&ptr,bytes),"HIP allocation");
        return buffer(ptr);
    }
    void write(void* p, std::span<const std::byte> data) override {
        Scope scope(context);
        check_native(context.f.copy(p,data.data(),data.size(),1),"HIP upload");
    }
    void read(void* p, std::span<std::byte> data) override {
        Scope scope(context);
        check_native(context.f.copy(data.data(),p,data.size(),2),"HIP download");
    }
    std::vector<char> compile(const std::string& source) override {
        return compiler.compile(arch,source);
    }
};
}  // namespace

void discover_hip(Drivers& result, std::string& reason) {
    static const Hip lib;
    static const Functions api(lib);
    int count{};
    check_native(api.count(&count),"HIP device count");
    if (count<=0) return;
    static const HipCompiler compiler;
    for (int i=0; i<count; ++i) {
        try { result.push_back(std::make_unique<HipDriver>(api,i,compiler)); }
        catch (const std::runtime_error& e) { reason += "device "+std::to_string(i)+": "+e.what()+"\n"; }
    }
}
}  // namespace radix::gpu
