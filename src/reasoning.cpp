#include "reasoning.hpp"
#include "dotori/engine.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <memory>
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace dotori {
namespace {
using Byte = unsigned char;
using Key = std::array<Byte, 32>;
constexpr std::string_view format = "dotori.nemochonk-nano.tekken15.v1.";
constexpr size_t nonce_size = 12, tag_size = 16, overhead = nonce_size + tag_size;
static_assert(sizeof(int) == 4 && std::endian::native == std::endian::little);

void check(bool ok) {
    if (!ok) throw std::runtime_error("Reasoning encryption unavailable.");
}

void validate(bool ok) {
    if (!ok) throw std::invalid_argument("Invalid encrypted reasoning item.");
}

void validate_tokens(std::span<const int> ids) {
    validate(ids.size() <= max_output_tokens &&
             std::all_of(ids.begin(), ids.end(), [](int id) { return id >= 0 && id < 262144; }));
}

std::filesystem::path key_path() {
    if (const char* path = std::getenv("DOTORI_REASONING_KEY_FILE")) return path;
    const char* home = std::getenv("HOME");
    check(home && *home);
    const auto dir = std::filesystem::path(home) / "Library/Application Support/Dotori";
    std::filesystem::create_directories(dir.parent_path());
    check(mkdir(dir.c_str(), 0700) == 0 || errno == EEXIST);
    struct stat st{};
    check(lstat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid == geteuid() &&
          !(st.st_mode & 0022));
    return dir / "reasoning.key";
}

// Publish a complete key atomically, even when two local servers start together.
void create_key(const std::filesystem::path& path) {
    Key key;
    check(RAND_priv_bytes(key.data(), key.size()) == 1);
    auto tmp = path.string() + ".XXXXXX";
    int fd = mkstemp(tmp.data());
    check(fd >= 0);
    bool written = write(fd, key.data(), key.size()) == ssize_t(key.size()) && fsync(fd) == 0;
    bool closed = close(fd) == 0;
    bool ready = written && closed && (link(tmp.c_str(), path.c_str()) == 0 || errno == EEXIST);
    check(unlink(tmp.c_str()) == 0 && ready);
}

Key load_key() {
    const auto path = key_path();
    constexpr int flags = O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK;
    int fd = open(path.c_str(), flags);
    if (fd < 0 && errno == ENOENT) {
        create_key(path);
        fd = open(path.c_str(), flags);
    }
    check(fd >= 0);
    Key key;
    struct stat st{};
    bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == geteuid() && !(st.st_mode & 0077) &&
              st.st_size == off_t(key.size()) && read(fd, key.data(), key.size()) == ssize_t(key.size());
    check(close(fd) == 0 && ok);
    return key;
}

constexpr size_t encoded_size(size_t n) {
    return 4 * ((n + 2) / 3);
}

std::string encode(std::span<const Byte> data) {
    std::string out(encoded_size(data.size()), '\0');
    check(EVP_EncodeBlock(reinterpret_cast<Byte*>(out.data()), data.data(), data.size()) == int(out.size()));
    return out;
}

// AES-256-GCM authenticates the model/format identifier along with the token bytes.
void crypt(bool seal, const Byte* nonce, Byte* tag, const Byte* input, Byte* output, int length) {
    static const Key key = load_key();
    std::unique_ptr<EVP_CIPHER_CTX, decltype(&EVP_CIPHER_CTX_free)> ctx(EVP_CIPHER_CTX_new(),
                                                                        EVP_CIPHER_CTX_free);
    auto* c = ctx.get();
    check(c && EVP_CipherInit_ex(c, EVP_aes_256_gcm(), nullptr, key.data(), nonce, seal) == 1);
    if (!seal) check(EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_AEAD_SET_TAG, tag_size, tag) == 1);
    int n;
    check(EVP_CipherUpdate(c, nullptr, &n, reinterpret_cast<const Byte*>(format.data()), format.size()) == 1);
    if (length) check(EVP_CipherUpdate(c, output, &n, input, length) == 1 && n == length);
    Byte final[EVP_MAX_BLOCK_LENGTH];
    const int result = EVP_CipherFinal_ex(c, final, &n);
    if (!seal) validate(result == 1);
    check(result == 1 && n == 0);
    if (seal) check(EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_AEAD_GET_TAG, tag_size, tag) == 1);
}
} // namespace

std::string seal_reasoning(std::span<const int> ids) {
    validate_tokens(ids);
    std::vector<Byte> packet(overhead + ids.size_bytes());
    check(RAND_bytes(packet.data(), nonce_size) == 1);
    auto* data = packet.data() + nonce_size;
    crypt(true, packet.data(), data + ids.size_bytes(), reinterpret_cast<const Byte*>(ids.data()), data,
          ids.size_bytes());
    return std::string(format) + encode(packet);
}

std::vector<int> open_reasoning(std::string_view encrypted) {
    validate(encrypted.starts_with(format));
    encrypted.remove_prefix(format.size());
    validate(encrypted.size() >= encoded_size(overhead) && encrypted.size() % 4 == 0 &&
             encrypted.size() <= encoded_size(overhead + max_output_tokens * sizeof(int)));
    std::vector<Byte> packet(encrypted.size() / 4 * 3);
    validate(EVP_DecodeBlock(packet.data(), reinterpret_cast<const Byte*>(encrypted.data()),
                             encrypted.size()) == int(packet.size()));
    packet.resize(packet.size() - (encrypted.ends_with("==") ? 2 : encrypted.ends_with("=") ? 1 : 0));
    // EVP_DecodeBlock accepts some noncanonical padding. Require an exact round trip.
    const size_t size = packet.size() - overhead;
    validate(size % sizeof(int) == 0 && size <= max_output_tokens * sizeof(int) &&
             encode(packet) == encrypted);
    std::vector<int> ids(size / sizeof(int));
    auto* data = packet.data() + nonce_size;
    crypt(false, packet.data(), data + size, data, reinterpret_cast<Byte*>(ids.data()), size);
    validate_tokens(ids);
    return ids;
}
} // namespace dotori
