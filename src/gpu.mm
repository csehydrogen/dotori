#include "dotori/gpu.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <unistd.h>
#include <unordered_map>
#include <vector>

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
    // Index zero denotes a default-constructed Buffer. Vacant slots retain
    // their index across requests without retaining the old Metal allocation.
    std::vector<id<MTLBuffer>> buffers = {nil};
    std::vector<id<MTLResource>> segments;
    bool declared = false;
    struct Pipeline {
        id<MTLComputePipelineState> state;
        bool paged;
    };
    std::unordered_map<std::string, Pipeline> pipelines;
    const id<MTLBuffer>& checked(Buffer b) const {
        if (!b.bytes || b.index >= buffers.size() || b.offset > buffers[b.index].length ||
            b.bytes > buffers[b.index].length - b.offset)
            throw std::out_of_range("invalid Metal buffer view");
        return buffers[b.index];
    }
    Buffer keep(id<MTLBuffer> b, size_t n) {
        if (!b) throw std::runtime_error("Metal allocation failed for " + std::to_string(n) + " bytes");
        buffers.push_back(b);
        return {buffers.size() - 1, 0, n};
    }
    const Pipeline& pipeline(const char* op) {
        auto found = pipelines.find(op);
        if (found != pipelines.end()) return found->second;
        NSError* error = nil;
        id<MTLFunction> f = [library newFunctionWithName:[NSString stringWithUTF8String:op]];
        if (!f) throw std::runtime_error(std::string("unknown Metal kernel ") + op);
        auto p = [device newComputePipelineStateWithFunction:f error:&error];
        if (!p) throw failure(op, error);
        const std::string_view name(op);
        const bool paged = name == "store_kv" || name == "index_scores" || name == "decode_scores" ||
                           name == "decode_values" || name == "causal_mqa" || name == "prefill_mqa" ||
                           name == "batched_mqa" || name == "prefill_select_keys" ||
                           name == "prefill_mqa_tiled" || name == "index_tiles";
        return pipelines.emplace(op, Pipeline{p, paged}).first->second;
    }
};

GPU::GPU(const std::string& source) : impl(std::make_unique<Impl>()) {
    @autoreleasepool {
        auto& g = *impl;
        if (!g.device || !(g.queue = [g.device newCommandQueue])) throw failure("create Metal device", nil);
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeSafe;
        // Bump with the shader versions when bindings or dispatch layouts change.
        opts.preprocessorMacros = @{@"DOTORI_HOST_ABI" : @3};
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
void GPU::begin_encoder(bool concurrent) {
    @autoreleasepool {
        auto& g = *impl;
        if (!g.commands) g.commands = [g.queue commandBuffer];
        auto type = concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
        g.encoder = [g.commands computeCommandEncoderWithDispatchType:type];
        if (!g.encoder) throw failure("create compute encoder", nil);
        g.declared = false;
    }
}
void GPU::end_encoder() noexcept {
    if (impl->encoder) [impl->encoder endEncoding];
    impl->encoder = nil;
}
void GPU::discard() noexcept {
    end_encoder();
    impl->commands = nil;
}
std::string GPU::name() const {
    return impl->device.name.UTF8String;
}
size_t GPU::allocated_bytes() const {
    return impl->device.currentAllocatedSize;
}
size_t GPU::recommended_working_set() const {
    return impl->device.recommendedMaxWorkingSetSize;
}
size_t GPU::allocation_size(size_t bytes) {
    const size_t page = getpagesize();
    return (bytes + page - 1) / page * page;
}
size_t GPU::buffer_bytes() const {
    // Include the full mapped weights even if only part of the file is resident.
    size_t bytes = 0;
    for (auto buffer : impl->buffers)
        bytes += allocation_size(buffer.length);
    return bytes;
}
Buffer GPU::allocate(size_t n) {
    return impl->keep([impl->device newBufferWithLength:n options:MTLResourceStorageModeShared], n);
}
void GPU::resize(Buffer& b, size_t n, size_t preserve) {
    if (impl->commands) throw std::logic_error("cannot resize during Metal encoding");
    if (b.offset || b.index >= impl->buffers.size() || b.bytes != impl->buffers[b.index].length ||
        preserve > b.bytes || preserve > n)
        throw std::invalid_argument("invalid Metal buffer resize");
    if (n == b.bytes) return;
    const auto& bound = impl->segments;
    if (b.bytes && std::find(bound.begin(), bound.end(), impl->buffers[b.index]) != bound.end())
        throw std::logic_error("cannot resize a bound KV segment");
    // The inference worker has no run loop. Drain Metal's temporary references
    // per buffer so earlier allocations can be reclaimed during the same growth.
    @autoreleasepool {
        if (!b.index) {
            b = allocate(n);
            return;
        }
        auto& current = impl->buffers[b.index];
        id<MTLBuffer> next = nil;
        if (n) {
            next = [impl->device newBufferWithLength:n options:MTLResourceStorageModeShared];
            if (!next)
                throw std::runtime_error("Metal allocation failed for " + std::to_string(n) + " bytes");
            if (preserve) std::memcpy(next.contents, current.contents, preserve);
        }
        current = next;
        b.bytes = n;
    }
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
    // ARC extends the owner's lifetime for -contents. The buffer table
    // already keeps it alive until resize, including during prefix copies.
    @autoreleasepool {
        return static_cast<std::byte*>([impl->buffers[b.index] contents]) + b.offset;
    }
}
uint64_t GPU::address(Buffer b) const {
    return impl->checked(b).gpuAddress + b.offset;
}
void GPU::use_segments(std::span<const Buffer> buffers) {
    if (impl->commands) throw std::logic_error("cannot remap KV during Metal encoding");
    auto& segments = impl->segments;
    segments.clear();
    segments.reserve(buffers.size());
    for (auto b : buffers)
        segments.push_back(impl->checked(b));
}
void GPU::launch(const char* op, Grid grid, uint32_t width, std::initializer_list<Arg> args) try {
    auto& g = *impl;
    if (!g.encoder) begin_encoder(false);
    const auto& pipeline = g.pipeline(op);
    if (width > pipeline.state.maxTotalThreadsPerThreadgroup || !width || !grid.x || !grid.y || !grid.z)
        throw std::invalid_argument(std::string("invalid Metal grid for ") + op);
    [g.encoder setComputePipelineState:pipeline.state];
    // Metal sees the page table binding but cannot infer the resources
    // reached by following its addresses. Declare those once per encoder.
    if (pipeline.paged && !g.declared) {
        if (g.segments.empty()) throw std::logic_error("missing KV segments");
        [g.encoder useResources:g.segments.data()
                          count:g.segments.size()
                          usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        g.declared = true;
    }
    NSUInteger i = 0;
    for (const auto& a : args) {
        if (a.n)
            [g.encoder setBytes:a.data.data() length:a.n atIndex:i];
        else {
            auto b = a.buffer;
            if (!b.bytes || b.index >= g.buffers.size() || b.offset + b.bytes > g.buffers[b.index].length)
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
        if (!g.commands) return;
        end_encoder();
        [g.commands commit];
        [g.commands waitUntilCompleted];
        NSError* error = g.commands.error;
        g.commands = nil;
        if (error) throw failure("Metal dispatch", error);
    }
}
} // namespace dotori
