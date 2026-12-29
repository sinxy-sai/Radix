#include "compiler.hpp"
#include <cstdint>
#include <mutex>
#include <span>

namespace radix::gpu {
namespace {

// AMD COMGR 2.9+ C ABI. Handles are opaque, including those returned
// by action_data_get_data (the caller owns a reference).
struct Handle { std::uint64_t value{}; };
struct Resource {
    Handle handle;
    int (*release)(Handle);
    Resource(const Library& lib, const char* name) : release(lib.symbol<int(*)(Handle)>(name)) {}
    Resource(const Resource&) = delete;
    ~Resource() { if (handle.value) release(handle); }
};

enum Data { source_data=1, log_data=5, executable=8 };
enum Action { compile_with_libraries=12, codegen=4, link_executable=7 };
constexpr int hip_language = 3;

void check(int status, const char* name) {
    if (status) throw std::runtime_error(std::string("COMGR ")+name+" failed ("+std::to_string(status)+")");
}

}  // namespace

HipCompiler::HipCompiler() {
#ifdef _WIN32
    if (lib_.open(L"amd_comgr_3.dll") || lib_.open(L"amd_comgr_2.dll")) return;
#else
    if (lib_.open("libamd_comgr.so.3") || lib_.open("libamd_comgr.so.2")) return;
#endif
    throw std::runtime_error("HIP requires AMD COMGR");
}

std::vector<char> HipCompiler::compile(const std::string& arch, const std::string& source) const {
    static std::mutex compiler;
    std::lock_guard lock(compiler);
#define COMGR(fn, ...) lib_.symbol<int(*)(__VA_ARGS__)>("amd_comgr_" #fn)
    Resource input(lib_,"amd_comgr_release_data"), info(lib_,"amd_comgr_destroy_action_info");
    const auto src = &input.handle;
    check(COMGR(create_data,int,Handle*)(source_data,src),"create source");
    check(COMGR(set_data,Handle,std::size_t,const char*)(*src,source.size(),source.data()),"set source");
    check(COMGR(set_data_name,Handle,const char*)(*src,"radix.hip"),"set name");
    check(COMGR(create_action_info,Handle*)(&info.handle),"create action");
    auto ai = info.handle;
    auto isa = "amdgcn-amd-amdhsa--"+arch;
    check(COMGR(action_info_set_language,Handle,int)(ai,hip_language),"language");
    check(COMGR(action_info_set_isa_name,Handle,const char*)(ai,isa.c_str()),"ISA");
    check(COMGR(action_info_set_logging,Handle,bool)(ai,true),"logging");
    check(COMGR(action_info_set_device_lib_linking,Handle,bool)(ai,true),"device libraries");

    auto extract = [&](Handle set, int kind) {
        Resource data(lib_,"amd_comgr_release_data");
        std::size_t count{},size{};
        check(COMGR(action_data_count,Handle,int,std::size_t*)(set,kind,&count),"count");
        if (!count) return std::vector<char>{};
        check(COMGR(action_data_get_data,Handle,int,std::size_t,Handle*)(set,kind,0,&data.handle),"output");
        const auto get = COMGR(get_data,Handle,std::size_t*,char*);
        check(get(data.handle,&size,nullptr),"size");
        std::vector<char> bytes(size);
        check(get(data.handle,&size,bytes.data()),"data");
        return bytes;
    };

    Resource in(lib_,"amd_comgr_destroy_data_set"), out(lib_,"amd_comgr_destroy_data_set");
    auto create = COMGR(create_data_set,Handle*);
    check(create(&in.handle),"input");
    check(COMGR(data_set_add,Handle,Handle)(in.handle,*src),"add source");
    const char* flags[]{"-nogpuinc","-std=c++17","-O3","-ffp-contract=off","-Xclang","-fdenormal-fp-math-f32=ieee"};
    // COMGR takes a fresh option list per stage. Ask for optimized
    // code after linking the device bitcode as well as in the frontend.
    const char* backend_flags[]{"-O3"};
    for (auto action : {compile_with_libraries,codegen,link_executable}) {
        check(create(&out.handle),"output");
        std::span<const char* const> options;
        if (action == compile_with_libraries) options = flags;
        if (action == codegen) options = backend_flags;
        check(COMGR(action_info_set_option_list,Handle,const char* const*,std::size_t)(
                  ai,options.data(),options.size()),"flags");
        if (auto rc = COMGR(do_action,int,Handle,Handle,Handle)(action,ai,in.handle,out.handle)) {
            auto log = extract(out.handle,log_data);
            throw std::runtime_error("HIP COMGR stage "+std::to_string(action)+" failed ("+
                                     std::to_string(rc)+"): "+std::string(log.begin(),log.end()));
        }
        in.release(in.handle);
        in.handle = out.handle;
        out.handle = {};
    }
#undef COMGR
    auto bytes = extract(in.handle,executable);
    if (bytes.empty()) throw std::runtime_error("COMGR returned no code object");
    return bytes;
}

}  // namespace radix::gpu
