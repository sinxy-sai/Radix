#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <TargetConditionals.h>

#include "backend/driver.hpp"
#include <algorithm>
#include <cstring>

namespace radix::gpu {
namespace {

[[noreturn]] void fail(NSString* action, NSError* error) {
    NSString* reason = error ? error.localizedDescription : @"resource unavailable";
    throw std::runtime_error(std::string("Metal ") + action.UTF8String + ": " + reason.UTF8String);
}

struct MetalDriver final : Driver {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    NSMutableDictionary<NSString*,id<MTLComputePipelineState>>* pipelines;

    explicit MetalDriver(id<MTLDevice> gpu) : Driver(ApiKind::metal), device(gpu),
        queue([gpu newCommandQueue]), pipelines([NSMutableDictionary new]) {
        if (!queue) fail(@"command queue",nil);
        // MSL has no double. Never advertise FP64 via a float conversion.
        desc = {gpu.name.UTF8String,"Apple Metal",static_cast<std::size_t>(gpu.recommendedMaxWorkingSetSize),
                0,false,false,"metal"};
    }

    Memory allocate(std::size_t bytes) override {
        @autoreleasepool {
            if (bytes > device.maxBufferLength) throw ShapeError("array exceeds Metal buffer limit");
            id<MTLBuffer> buf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!buf) throw std::bad_alloc();
            return Memory((__bridge_retained void*)buf, [](void* p) { CFRelease(p); });
        }
    }

    void write(void* p, std::span<const std::byte> data) override {
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)p;
        std::memcpy(buffer.contents,data.data(),data.size());
    }
    void read(void* p, std::span<std::byte> data) override {
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)p;
        std::memcpy(data.data(),buffer.contents,data.size());
    }

    void synchronize() override {} // Every command completes before launch returns.

    id<MTLComputePipelineState> pipeline(const std::string& src) {
        NSString* key = [NSString stringWithUTF8String:src.c_str()];
        if (auto existing = pipelines[key]) return existing;
        ++stats.compilations;
        MTLCompileOptions* options = [MTLCompileOptions new];
        // Select equivalent settings at the deployment target. A build for
        // macOS 15 or later must not reference the deprecated setter.
#if __MAC_OS_X_VERSION_MIN_REQUIRED >= 150000 || __IPHONE_OS_VERSION_MIN_REQUIRED >= 180000
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
#else
        options.fastMathEnabled = NO;
#endif
        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:key options:options error:&error];
        if (!library) fail(@"compile",error);
        id<MTLFunction> fn = [library newFunctionWithName:@"run"];
        if (!fn) fail(@"kernel lookup",nil);
        auto state = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!state) fail(@"pipeline",error);
        if (pipelines.count >= 64) [pipelines removeObjectForKey:pipelines.allKeys.firstObject];
        pipelines[key] = state;
        return state;
    }

    void launch(const std::string& source, std::span<void* const> args, std::size_t count,
                unsigned block) override {
        @autoreleasepool {
            auto state = pipeline(source);
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
            if (!encoder) fail(@"encoder",nil);
            [encoder setComputePipelineState:state];
            for (NSUInteger i=0; i<args.size(); ++i)
                [encoder setBuffer:(__bridge id<MTLBuffer>)args[i] offset:0 atIndex:i];
            auto width = block ? block : std::min<NSUInteger>(128,state.maxTotalThreadsPerThreadgroup);
            if (width > state.maxTotalThreadsPerThreadgroup) throw ShapeError("Metal workgroup too large");
            [encoder dispatchThreadgroups:MTLSizeMake((count+width-1)/width,1,1)
                    threadsPerThreadgroup:MTLSizeMake(width,1,1)];
            [encoder endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            ++stats.launches;
            ++stats.synchronizations;
            if (cmd.status != MTLCommandBufferStatusCompleted) fail(@"execution",cmd.error);
        }
    }
};
}  // namespace

void discover_metal(Drivers& result, std::string& reason) {
    @autoreleasepool {
#if TARGET_OS_OSX
        int i = -1;
        for (id<MTLDevice> device in MTLCopyAllDevices()) {
            ++i;
            try { result.push_back(std::make_unique<MetalDriver>(device)); }
            catch (const std::runtime_error& e) { reason += "device "+std::to_string(i)+": "+e.what()+"\n"; }
        }
#else
        if (auto device = MTLCreateSystemDefaultDevice()) result.push_back(std::make_unique<MetalDriver>(device));
#endif
    }
}
}  // namespace radix::gpu
