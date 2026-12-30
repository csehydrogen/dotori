#include "dotori/gguf.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace dotori {
namespace {
static_assert(std::endian::native == std::endian::little && sizeof(size_t) == 8);

[[noreturn]] void invalid(const std::string& detail) {
    throw std::runtime_error("GGUF: " + detail);
}

struct Reader {
    std::string_view rest;

    std::string_view take(size_t n) {
        if (n > rest.size()) invalid("truncated file");
        auto view = rest.substr(0, n);
        rest.remove_prefix(n);
        return view;
    }

    template <class T> T get() {
        T value;
        std::memcpy(&value, take(sizeof(T)).data(), sizeof(T));
        return value;
    }

    std::string_view str() { return take(get<uint64_t>()); }

    int64_t number(uint32_t type) {
        switch (type) {
        case 0:
        case 7:
            return get<uint8_t>();
        case 1:
            return get<int8_t>();
        case 2:
            return get<uint16_t>();
        case 3:
            return get<int16_t>();
        case 4:
            return get<uint32_t>();
        case 5:
            return get<int32_t>();
        case 10: {
            auto n = get<uint64_t>();
            if (n > INT64_MAX) invalid("integer outside int64 range");
            return static_cast<int64_t>(n);
        }
        case 11:
            return get<int64_t>();
        default:
            invalid("expected integer metadata");
        }
    }
};

size_t product(size_t a, size_t b) {
    if (b && a > SIZE_MAX / b) invalid("size overflow");
    return a * b;
}

// Block layouts used by NemoChonk GSQ-RCO. Unknown types must never be
// guessed from the gap to the next tensor, which can include padding.
struct Block {
    size_t elements, bytes;
};
Block layout(uint32_t type) {
    switch (type) {
    case 0:
        return {1, 4}; // F32
    case 1:
    case 30:
        return {1, 2}; // F16, BF16
    case 8:
        return {32, 34}; // Q8_0
    case 12:
        return {256, 144}; // Q4_K
    case 16:
        return {256, 66}; // IQ2_XXS
    case 18:
        return {256, 98}; // IQ3_XXS
    case 21:
        return {256, 110}; // IQ3_S
    case 22:
        return {256, 82}; // IQ2_S
    case 23:
        return {256, 136}; // IQ4_XS
    case 39:
        return {32, 17}; // MXFP4, separate MTP model
    default:
        invalid("unsupported tensor type " + std::to_string(type));
    }
}
} // namespace

GGUF::GGUF(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), path);
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        int e = errno;
        ::close(fd);
        throw std::system_error(e, std::generic_category(), path);
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 24) {
        ::close(fd);
        invalid("expected a regular file with a header");
    }
    size_ = static_cast<size_t>(st.st_size);
    void* data = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    int e = errno;
    ::close(fd);
    if (data == MAP_FAILED) throw std::system_error(e, std::generic_category(), path);
    mapping_ = std::shared_ptr<void>(data, [n = size_](void* p) { munmap(p, n); });

    const auto* bytes = static_cast<const char*>(data);
    Reader r{{bytes, size_}};
    if (r.take(4) != "GGUF" || r.get<uint32_t>() != 3) invalid("expected version 3");
    const size_t n_tensors = r.get<uint64_t>();
    const size_t n_fields = r.get<uint64_t>();
    if (n_fields > r.rest.size() / 13 || n_tensors > r.rest.size() / 32) invalid("impossible entry count");

    for (size_t i = 0; i < n_fields; ++i) {
        std::string key(r.str());
        uint32_t type = r.get<uint32_t>();
        const bool array = type == 9;
        size_t count = 1;
        if (array) {
            type = r.get<uint32_t>();
            count = r.get<uint64_t>();
        }
        const auto start = r.rest;
        if (type == 8) {
            if (count > r.rest.size() / 8) invalid("impossible string count");
            for (size_t j = 0; j < count; ++j)
                r.str();
        } else {
            constexpr size_t width[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
            if (type >= std::size(width) || !width[type]) invalid("unsupported metadata type for " + key);
            r.take(product(count, width[type]));
        }
        const auto payload = start.substr(0, start.size() - r.rest.size());
        if (!metadata_.emplace(key, Field{type, array, count, payload}).second)
            invalid("duplicate metadata key " + key);
    }
    const auto alignment = has_metadata("general.alignment") ? integer("general.alignment") : 32;
    if (alignment < 1 || !std::has_single_bit(static_cast<size_t>(alignment)))
        invalid("invalid data alignment");
    std::vector<std::pair<size_t, Tensor*>> offsets;
    for (size_t i = 0; i < n_tensors; ++i) {
        std::string name(r.str());
        auto dims = r.get<uint32_t>();
        if (!dims || dims > 4) invalid("bad tensor rank for " + name);
        Tensor t{};
        for (size_t d = 0; d < dims; ++d) {
            auto extent = r.get<uint64_t>();
            if (!extent) invalid("empty tensor " + name);
            t.shape.push_back(extent);
        }
        t.type = r.get<uint32_t>();
        const auto block = layout(t.type);
        if (t.shape[0] % block.elements) invalid("incomplete block in " + name);
        t.bytes = product(t.shape[0] / block.elements, block.bytes);
        for (size_t d = 1; d < dims; ++d)
            t.bytes = product(t.bytes, t.shape[d]);
        const auto offset = r.get<uint64_t>();
        if (offset % alignment) invalid("unaligned tensor " + name);
        auto [it, added] = tensors_.emplace(name, std::move(t));
        if (!added) invalid("duplicate tensor " + name);
        offsets.emplace_back(offset, &it->second);
    }
    if (offsets.empty()) return;
    const auto padding = (alignment - (size_ - r.rest.size()) % alignment) % alignment;
    r.take(padding);
    std::sort(offsets.begin(), offsets.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    size_t previous_end = 0;
    for (auto [offset, t] : offsets) {
        if (offset < previous_end) invalid("overlapping tensors");
        if (offset > r.rest.size() || t->bytes > r.rest.size() - offset)
            invalid("tensor outside the file, check download size");
        t->data = r.rest.data() + offset;
        previous_end = offset + t->bytes;
    }
}

const Tensor& GGUF::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) invalid("missing tensor " + name);
    return it->second;
}

const GGUF::Field& GGUF::field(const std::string& key, bool array) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) invalid("missing metadata " + key);
    if (it->second.array != array) invalid("wrong shape for " + key);
    return it->second;
}

int64_t GGUF::integer(const std::string& key) const {
    const Field& f = field(key, false);
    return Reader{f.payload}.number(f.type);
}

double GGUF::real(const std::string& key) const {
    const Field& f = field(key, false);
    if (f.type == 6) return Reader{f.payload}.get<float>();
    if (f.type == 12) return Reader{f.payload}.get<double>();
    return static_cast<double>(integer(key));
}

std::string_view GGUF::string(const std::string& key) const {
    const Field& f = field(key, false);
    if (f.type != 8) invalid("expected string for " + key);
    return Reader{f.payload}.str();
}

std::vector<int64_t> GGUF::integers(const std::string& key) const {
    const Field& f = field(key, true);
    Reader r{f.payload};
    std::vector<int64_t> out;
    out.reserve(f.count);
    for (size_t i = 0; i < f.count; ++i)
        out.push_back(r.number(f.type));
    return out;
}

std::vector<std::string_view> GGUF::strings(const std::string& key) const {
    const Field& f = field(key, true);
    if (f.type != 8) invalid("expected string array for " + key);
    Reader r{f.payload};
    std::vector<std::string_view> out;
    out.reserve(f.count);
    for (size_t i = 0; i < f.count; ++i)
        out.push_back(r.str());
    return out;
}
} // namespace dotori
