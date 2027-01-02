#pragma once
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace dotori {
inline std::string read_shader(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path + " (use --kernels DIR)");
    return std::string(std::istreambuf_iterator<char>(f), {}) + '\n';
}

// Older shaders have no ABI guards of their own. Check each file in the
// same compilation that produces the library, before any GPU dispatch.
inline std::string nano_shader(const std::string& path) {
    return read_shader(path) + R"(
#if DOTORI_NANO_ABI != DOTORI_HOST_ABI
#error Incompatible nano.metal ABI. Use the kernels shipped with this binary.
#endif
)";
}

inline std::string shaders(const std::string& dir) {
    auto source = read_shader(dir + "/iq_tables.metal");
    source += read_shader(dir + "/linear.metal");
    source += R"(
#if DOTORI_LINEAR_ABI != DOTORI_HOST_ABI
#error Incompatible linear.metal ABI. Use the kernels shipped with this binary.
#endif
)";
    source += nano_shader(dir + "/nano.metal");
    return source;
}
} // namespace dotori
