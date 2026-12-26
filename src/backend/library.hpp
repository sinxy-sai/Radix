#pragma once

#include <cstring>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace radix::gpu {

// Resolve the vendor ABI only during discovery. In particular, the Python
// extension must load without the vendor SDK, driver or runtime installed.
class Library {
#ifdef _WIN32
    HMODULE lib_{};
#else
    void* lib_{};
#endif
public:
    Library() = default;
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;
#ifdef _WIN32
    bool open(const wchar_t* path, bool absolute = false) {
        lib_ = LoadLibraryExW(path, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32 |
                              (absolute ? LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR : 0));
        return lib_ != nullptr;
    }
#else
    bool open(const char* name) {
        lib_ = dlopen(name, RTLD_LOCAL | RTLD_NOW);
        return lib_ != nullptr;
    }
#endif
    template<class F>
    F symbol(const char* name) const {
#ifdef _WIN32
        auto address = GetProcAddress(lib_, name);
#else
        auto address = dlsym(lib_, name);
#endif
        if (!address) throw std::runtime_error(std::string("missing driver entry ") + name);
        F fn{};
        static_assert(sizeof(fn)==sizeof(address));
        std::memcpy(&fn,&address,sizeof(fn));
        return fn;
    }
    ~Library() {
#ifdef _WIN32
        if (lib_) FreeLibrary(lib_);
#else
        if (lib_) dlclose(lib_);
#endif
    }
};

}  // namespace radix::gpu
