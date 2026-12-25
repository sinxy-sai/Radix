#pragma once

// Load the platform ICD lazily. Neither the SDK nor an OpenCL driver is
// required when importing Radix on a machine used only for CPU work.
#define CL_TARGET_OPENCL_VERSION 120
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <CL/cl.h>
#include <cstring>

namespace radix::gpu {

class Api {
#ifdef _WIN32
    HMODULE library_ = LoadLibraryExW(L"OpenCL.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
    void* library_ = dlopen("libOpenCL.so.1", RTLD_LOCAL | RTLD_LAZY);
#endif

    template<class Fn> Fn symbol(const char* name) {
        if (!library_) return nullptr;
#ifdef _WIN32
        auto ptr = GetProcAddress(library_, name);
#else
        auto ptr = dlsym(library_, name);
#endif
        if (!ptr) available = false;
        Fn fn{};
        static_assert(sizeof(fn) == sizeof(ptr));
        std::memcpy(&fn, &ptr, sizeof(fn));
        return fn;
    }
public:
    bool available = library_ != nullptr;
#define RADIX_CL(name) decltype(&cl##name) name = symbol<decltype(&cl##name)>("cl" #name)
    RADIX_CL(GetPlatformIDs);
    RADIX_CL(GetDeviceIDs);
    RADIX_CL(GetDeviceInfo);
    RADIX_CL(CreateContext);
    RADIX_CL(CreateCommandQueue);
    RADIX_CL(CreateBuffer);
    RADIX_CL(CreateProgramWithSource);
    RADIX_CL(BuildProgram);
    RADIX_CL(GetProgramBuildInfo);
    RADIX_CL(CreateKernel);
    RADIX_CL(SetKernelArg);
    RADIX_CL(EnqueueNDRangeKernel);
    RADIX_CL(EnqueueReadBuffer);
    RADIX_CL(EnqueueWriteBuffer);
    RADIX_CL(Finish);
    RADIX_CL(ReleaseProgram);
    RADIX_CL(ReleaseKernel);
    RADIX_CL(ReleaseMemObject);
    RADIX_CL(ReleaseCommandQueue);
    RADIX_CL(ReleaseContext);
#undef RADIX_CL
};

}  // namespace radix::gpu
