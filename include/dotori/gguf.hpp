#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace dotori {
struct Tensor {
    const void* data;
    std::vector<uint64_t> shape; // GGML order, contiguous dimension first.
    uint32_t type;
    size_t bytes; // Stored block bytes, excluding alignment padding.
};

// Little-endian GGUF v3. Tensor pointers and metadata views borrow the mapping.
class GGUF {
  public:
    explicit GGUF(const std::string& path);
    const Tensor& tensor(const std::string& name) const;
    bool has(const std::string& name) const { return tensors_.contains(name); }
    const auto& tensors() const { return tensors_; }
    const void* base() const { return mapping_.get(); }
    size_t size() const { return size_; }

    bool has_metadata(const std::string& key) const { return metadata_.contains(key); }
    int64_t integer(const std::string& key) const;
    double real(const std::string& key) const;
    std::string_view string(const std::string& key) const;
    std::vector<int64_t> integers(const std::string& key) const;
    std::vector<std::string_view> strings(const std::string& key) const;

  private:
    struct Field {
        uint32_t type;
        bool array;
        size_t count;
        std::string_view payload;
    };
    const Field& field(const std::string& key, bool array) const;
    std::shared_ptr<const void> mapping_;
    size_t size_;
    std::unordered_map<std::string, Field> metadata_;
    std::unordered_map<std::string, Tensor> tensors_;
};
} // namespace dotori
