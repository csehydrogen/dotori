#pragma once
#include "dotori/engine.hpp"
#include "dotori/gguf.hpp"

#include <cstddef>
#include <memory>
#include <optional>

namespace dotori {
// Half-open range of native catalog tokens, empty at the insertion point when omitted.
struct ToolSpan {
    std::size_t begin = 0, end = 0;
};

// NemoChonk chat using the Tekken v15 vocabulary embedded in the GGUF.
class Tokenizer {
  public:
    explicit Tokenizer(const GGUF& model);
    std::vector<int> chat(const Request& request, ToolSpan* tools = nullptr) const;
    std::vector<int> encode(std::string_view text) const;
    // Returns raw bytes. A single UTF-8 character can span multiple pieces.
    std::string piece(int token) const;
    bool is_stop(int token) const;
    std::optional<ToolMarker> tool_marker(int token) const;
    int tool_marker_id(ToolMarker marker) const;

  private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};
} // namespace dotori
