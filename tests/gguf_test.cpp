#include "dotori/gguf.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

using namespace dotori;

namespace {
void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

struct File {
    char name[32] = "/tmp/dotori-gguf-XXXXXX";
    File() {
        int fd = mkstemp(name);
        if (fd < 0) throw std::runtime_error("cannot create temporary GGUF");
        close(fd);
    }
    ~File() { std::remove(name); }
    void write(std::string_view data) const {
        std::ofstream file(name, std::ios::binary);
        file.write(data.data(), data.size());
        check(file.good(), "fixture write");
    }
};

struct Fixture {
    std::string bytes = "GGUF";

    template <class T> void put(T v) { bytes.append(reinterpret_cast<const char*>(&v), sizeof(v)); }
    void str(std::string_view v) {
        put<uint64_t>(v.size());
        bytes += v;
    }
    void field(std::string_view key, uint32_t type) {
        str(key);
        put(type);
    }
    void tensor(std::string_view name, uint64_t n, uint32_t type, uint64_t offset) {
        str(name);
        put<uint32_t>(1);
        put(n);
        put(type);
        put(offset);
    }
    Fixture(uint32_t alignment = 64, uint64_t offset = 128, uint64_t width = 256, uint32_t type = 21) {
        put<uint32_t>(3);
        put<uint64_t>(2);
        put<uint64_t>(5);
        field("general.alignment", 4);
        put(alignment);
        field("general.architecture", 8);
        str("nemochonk");
        field("epsilon", 6);
        put<float>(0.25f);
        field("tokens", 9);
        put<uint32_t>(8);
        put<uint64_t>(2);
        str("한글");
        str("b");
        field("layers", 9);
        put<uint32_t>(5);
        put<uint64_t>(2);
        put<int32_t>(-1);
        put<int32_t>(24);
        tensor("mtp", 32, 39, offset);
        tensor("experts", width, type, 0);
        bytes.resize((bytes.size() + 63) / 64 * 64, '\0');
        bytes.append(128, 'a');
        bytes.append(17, 'b');
    }
};
} // namespace

int main() try {
    File file;
    Fixture ok;
    file.write(ok.bytes);
    {
        GGUF g(file.name);
        check(g.size() == ok.bytes.size(), "file size");
        check(g.integer("general.alignment") == 64, "alignment");
        check(g.string("general.architecture") == "nemochonk", "string");
        check(g.real("epsilon") == .25, "float");
        check(g.integers("layers") == std::vector<int64_t>{-1, 24}, "int array");
        check(g.strings("tokens") == std::vector<std::string_view>{"한글", "b"}, "strings");
        check(g.has("mtp") && !g.has("missing"), "tensor lookup");
        auto& t = g.tensor("experts");
        check(t.type == 21 && t.shape == std::vector<uint64_t>{256} && t.bytes == 110, "IQ3_S geometry");
        check(g.tensor("mtp").bytes == 17 && *static_cast<const char*>(g.tensor("mtp").data) == 'b',
              "MXFP4 offset");
    }
    auto reject = [&](std::string_view bad) {
        file.write(bad);
        try {
            GGUF g(file.name);
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error("invalid GGUF accepted");
    };
    reject("short");
    reject(ok.bytes.substr(0, 25));
    reject(ok.bytes.substr(0, ok.bytes.size() - 1));
    reject(Fixture(7).bytes);            // invalid alignment
    reject(Fixture(64, 64).bytes);       // overlapping tensors
    reject(Fixture(64, 130).bytes);      // unaligned tensor
    reject(Fixture(64, 128, 255).bytes); // incomplete block
    reject(Fixture(64, 128, 256, 999).bytes);
    reject(Fixture(64, 128, UINT64_MAX, 0).bytes);
    std::cout << "GGUF fixtures passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
