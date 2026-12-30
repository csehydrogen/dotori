#include "dotori/gpu.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdexcept>
#include <unistd.h>
#include <unordered_map>

namespace dotori {
namespace {
std::runtime_error failure(const std::string& operation, NSError* error) {
    return std::runtime_error(operation + ": " +
                              (error ? error.localizedDescription.UTF8String : "Metal resource unavailable"));
}
} // namespace
Buffer Buffer::slice(size_t start, size_t length) const {
    if (start > bytes || length > bytes - start) throw std::out_of_range("buffer slice exceeds allocation");
    return {index, offset + start, length};
}

struct GPU::Impl {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLCommandBuffer> commands;
    id<MTLComputeCommandEncoder> encoder;
    NSMutableArray<id<MTLBuffer>>* buffers = [[NSMutableArray alloc] init];
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
    Buffer keep(id<MTLBuffer> b, size_t n) {
        if (!b) throw std::runtime_error("Metal allocation failed for " + std::to_string(n) + " bytes");
        [buffers addObject:b];
        return {buffers.count - 1, 0, n};
    }
    id<MTLComputePipelineState> pipeline(const char* op) {
        auto found = pipelines.find(op);
        if (found != pipelines.end()) return found->second;
        NSError* error = nil;
        id<MTLFunction> f = [library newFunctionWithName:[NSString stringWithUTF8String:op]];
        if (!f) throw std::runtime_error(std::string("unknown Metal kernel ") + op);
        auto p = [device newComputePipelineStateWithFunction:f error:&error];
        if (!p) throw failure(op, error);
        pipelines.emplace(op, p);
        return p;
    }
};

GPU::GPU(const std::string& source) : impl(std::make_unique<Impl>()) {
    @autoreleasepool {
        auto& g = *impl;
        if (!g.device || !(g.queue = [g.device newCommandQueue])) throw failure("create Metal device", nil);
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeSafe;
        NSError* err = nil;
        NSString* code = [[NSString alloc] initWithBytes:source.data()
                                                  length:source.size()
                                                encoding:NSUTF8StringEncoding];
        g.library = [g.device newLibraryWithSource:code options:opts error:&err];
        if (!g.library) throw failure("compile shaders", err);
    }
}
GPU::~GPU() {
    discard();
}
void GPU::discard() noexcept {
    if (impl->encoder) [impl->encoder endEncoding];
    impl->encoder = nil;
    impl->commands = nil;
}
std::string GPU::name() const {
    return impl->device.name.UTF8String;
}
Buffer GPU::allocate(size_t n) {
    return impl->keep([impl->device newBufferWithLength:n options:MTLResourceStorageModeShared], n);
}
Buffer GPU::bind(const void* address, size_t n) {
    size_t page = getpagesize();
    if (reinterpret_cast<uintptr_t>(address) % page || !n || n > SIZE_MAX - page)
        throw std::invalid_argument("invalid mapped region");
    size_t aligned = (n + page - 1) / page * page;
    if (aligned > impl->device.maxBufferLength) throw std::runtime_error("Metal buffer limit exceeded");
    auto buffer = [impl->device newBufferWithBytesNoCopy:const_cast<void*>(address)
                                                  length:aligned
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
    return impl->keep(buffer, n);
}
void* GPU::host(Buffer b) {
    return static_cast<std::byte*>([impl->buffers[b.index] contents]) + b.offset;
}
void GPU::launch(const char* op, Grid grid, uint32_t width, std::initializer_list<Arg> args) try {
    auto& g = *impl;
    if (!g.encoder) {
        @autoreleasepool {
            g.commands = [g.queue commandBuffer];
            g.encoder = [g.commands computeCommandEncoder];
            if (!g.encoder) throw failure("create compute encoder", nil);
        }
    }
    auto p = g.pipeline(op);
    if (width > p.maxTotalThreadsPerThreadgroup || !width || !grid.x || !grid.y || !grid.z)
        throw std::invalid_argument(std::string("invalid Metal grid for ") + op);
    [g.encoder setComputePipelineState:p];
    NSUInteger i = 0;
    for (const auto& a : args) {
        if (a.n)
            [g.encoder setBytes:a.data.data() length:a.n atIndex:i];
        else {
            auto b = a.buffer;
            if (!b.bytes || b.index >= g.buffers.count || b.offset + b.bytes > g.buffers[b.index].length)
                throw std::out_of_range(std::string("invalid buffer for ") + op);
            [g.encoder setBuffer:g.buffers[b.index] offset:b.offset atIndex:i];
        }
        ++i;
    }
    [g.encoder dispatchThreadgroups:MTLSizeMake(grid.x, grid.y, grid.z)
              threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
} catch (...) {
    discard();
    throw;
}
void GPU::finish() {
    @autoreleasepool {
        auto& g = *impl;
        if (!g.encoder) return;
        [g.encoder endEncoding];
        [g.commands commit];
        [g.commands waitUntilCompleted];
        NSError* error = g.commands.error;
        g.encoder = nil;
        g.commands = nil;
        if (error) throw failure("Metal dispatch", error);
    }
}
} // namespace dotori
