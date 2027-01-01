#pragma once
#include "dotori/engine.hpp"
#include "dotori/gguf.hpp"

#include <memory>
#include <optional>

namespace dotori {
// NemoChonk chat using the Tekken v15 vocabulary embedded in the GGUF.
class Tokenizer {
  public:
    explicit Tokenizer(const GGUF& model);
    std::vector<int> chat(const Request& request) const;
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
