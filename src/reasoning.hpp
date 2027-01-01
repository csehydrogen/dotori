#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace dotori {
// Only inner reasoning tokens cross this boundary. The tokenizer owns both delimiters.
std::string seal_reasoning(std::span<const int> token_ids);
std::vector<int> open_reasoning(std::string_view encrypted);
} // namespace dotori
