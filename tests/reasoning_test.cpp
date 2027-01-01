#include "../src/reasoning.hpp"
#include "dotori/engine.hpp"
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace dotori;

namespace {
const std::vector<int> sample{0, 17, 255, 65536, 262143};

void check(bool condition) {
    if (!condition) throw std::runtime_error("reasoning codec test failed");
}

void invalid(auto test) {
    try {
        test();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid reasoning accepted");
}

// Run with a fresh process-local key cache.
void reopen(const char* binary, const std::string& packet, int expected) {
    pid_t pid = fork();
    check(pid >= 0);
    if (!pid) {
        execl(binary, binary, packet.c_str(), nullptr);
        _exit(127);
    }
    int status;
    check(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == expected);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2) {
        try {
            return open_reasoning(argv[1]) == sample ? 0 : 1;
        } catch (const std::invalid_argument&) {
            return 2;
        } catch (const std::runtime_error&) {
            return 3;
        }
    }
    char dir[] = "build/reasoning-test.XXXXXX";
    check(mkdtemp(dir));
    auto file = std::string(dir) + "/key";
    check(setenv("DOTORI_REASONING_KEY_FILE", file.c_str(), 1) == 0);
    const auto packet = seal_reasoning(sample);
    check(seal_reasoning(sample) != packet);
    check(open_reasoning(packet) == sample);
    check(open_reasoning(seal_reasoning({})).empty());
    std::vector<int> limit(max_output_tokens, 42);
    check(open_reasoning(seal_reasoning(limit)) == limit);
    limit.push_back(0);
    invalid([&] { seal_reasoning(limit); });
    for (int id : {-1, 262144})
        invalid([&] { seal_reasoning({&id, 1}); });
    for (auto i : {size_t(0), packet.size() / 2, packet.size() - 3}) {
        auto corrupted = packet;
        corrupted[i] = corrupted[i] == 'A' ? 'B' : 'A';
        invalid([&] { open_reasoning(corrupted); });
    }
    invalid([&] { open_reasoning(packet + "="); });
    invalid([&] { open_reasoning(packet.substr(0, packet.size() - 4)); });
    reopen(argv[0], packet, 0);
    check(chmod(file.c_str(), 0644) == 0);
    reopen(argv[0], packet, 3);
    check(unlink(file.c_str()) == 0);
    reopen(argv[0], packet, 2);
    std::filesystem::remove_all(dir);
    std::cout << "Reasoning codec checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
