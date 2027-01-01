#include "dotori/tokenizer.hpp"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <array>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace dotori {
namespace {
// Tekken v15 from the model's tekken.json. Capture a whole numeric run and
// group it from the right below, avoiding repeated lookahead over long numbers.
constexpr char pattern[] = R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+)"
                           R"(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*)"
                           R"(|(\p{N}+)| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

// Invert GGUF's GPT-2 byte-to-Unicode encoding. Printable bytes keep their
// Latin-1 code point and the others are assigned consecutive values from 256.
constexpr auto byte_decoder() {
    std::array<int, 324> table{};
    table.fill(-1);
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        bool direct = (33 <= b && b <= 126) || (161 <= b && b <= 172) || b >= 174;
        table[direct ? b : extra++] = b;
    }
    return table;
}

std::string to_bytes(std::string_view encoded) {
    static constexpr auto table = byte_decoder();
    std::string bytes;
    bytes.reserve(encoded.size());
    for (size_t i = 0; i < encoded.size(); ++i) {
        unsigned int c = static_cast<unsigned char>(encoded[i]);
        if (c >= 128) {
            if (c < 0xc2 || c > 0xc5 || ++i == encoded.size() || (encoded[i] & 0xc0) != 0x80)
                throw std::runtime_error("invalid Tekken vocabulary character");
            c = ((c & 0x1f) << 6) | (encoded[i] & 63);
        }
        if (c >= table.size() || table[c] < 0) throw std::runtime_error("invalid Tekken byte mapping");
        bytes.push_back(static_cast<char>(table[c]));
    }
    return bytes;
}
} // namespace

struct Tokenizer::Impl {
    std::vector<std::string> pieces;
    std::unordered_map<std::string_view, int> ranks;
    std::unordered_map<std::string_view, int> controls;
    std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> regex{nullptr, pcre2_code_free};
    int bos, eos, tool_call, arguments;

    explicit Impl(const GGUF& model) {
        if (model.string("tokenizer.ggml.model") != "gpt2" ||
            model.string("tokenizer.ggml.pre") != "tekken-num3")
            throw std::runtime_error("expected the NemoChonk tekken-num3 tokenizer");
        auto tokens = model.strings("tokenizer.ggml.tokens");
        auto types = model.integers("tokenizer.ggml.token_type");
        if (tokens.size() != types.size() || tokens.size() > INT32_MAX ||
            tokens.size() != static_cast<size_t>(model.integer("nemochonk.vocab_size")))
            throw std::runtime_error("invalid Tekken vocabulary length");
        pieces.reserve(tokens.size());
        ranks.reserve(tokens.size());
        for (size_t i = 0; i < tokens.size(); ++i) {
            const bool control = types[i] == 3;
            if (tokens[i].empty() || (!control && types[i] != 1))
                throw std::runtime_error("invalid Tekken vocabulary entry");
            pieces.push_back(control ? std::string(tokens[i]) : to_bytes(tokens[i]));
            auto& dict = control ? controls : ranks;
            if (!dict.emplace(pieces.back(), static_cast<int>(i)).second)
                throw std::runtime_error("duplicate Tekken vocabulary entry");
        }
        for (int b = 0; b < 256; ++b) {
            const char c = static_cast<char>(b);
            if (!ranks.contains(std::string_view(&c, 1)))
                throw std::runtime_error("missing Tekken byte token");
        }
        bos = controls.at("<s>");
        eos = controls.at("</s>");
        tool_call = controls.at("[TOOL_CALLS]");
        arguments = controls.at("[ARGS]");
        if (bos != model.integer("tokenizer.ggml.bos_token_id") ||
            eos != model.integer("tokenizer.ggml.eos_token_id"))
            throw std::runtime_error("inconsistent BOS or EOS metadata");
        int error;
        size_t offset;
        regex.reset(pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern), PCRE2_ZERO_TERMINATED,
                                  PCRE2_UTF | PCRE2_UCP, &error, &offset, nullptr));
        if (!regex) throw std::runtime_error("cannot compile Tekken pattern at " + std::to_string(offset));
    }

    // The Tekken token ID is the original BPE rank plus the control-token
    // count. Order merges by that rank and then by the leftmost byte offset.
    void bpe(std::string_view word, std::vector<int>& out) const {
        if (auto it = ranks.find(word); it != ranks.end()) {
            out.push_back(it->second);
            return;
        }
        using Pair = std::tuple<int, size_t, size_t, size_t>;
        std::priority_queue<Pair, std::vector<Pair>, std::greater<>> queue;
        const auto n = word.size();
        std::vector<size_t> next(n + 1), prev(n + 1);
        for (size_t i = 0; i < n; ++i) {
            next[i] = i + 1;
            prev[i + 1] = i;
        }
        auto consider = [&](size_t left) {
            const size_t split = next[left];
            if (split == n) return;
            const size_t end = next[split];
            auto it = ranks.find(word.substr(left, end - left));
            if (it != ranks.end()) queue.emplace(it->second, left, split, end);
        };
        for (size_t i = 0; i < n; ++i)
            consider(i);
        while (!queue.empty()) {
            const auto [rank, left, split, end] = queue.top();
            queue.pop();
            if (next[left] != split || next[split] != end) continue;
            next[left] = end;
            prev[end] = left;
            next[split] = 0;
            if (left) consider(prev[left]);
            consider(left);
        }
        for (size_t i = 0; i < n; i = next[i])
            out.push_back(ranks.at(word.substr(i, next[i] - i)));
    }

    void append(std::string_view text, std::vector<int>& out) const {
        if (text.empty()) return;
        std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> match(
            pcre2_match_data_create_from_pattern(regex.get(), nullptr), pcre2_match_data_free);
        if (!match) throw std::bad_alloc();
        size_t offset = 0;
        while (offset < text.size()) {
            // First match validates the entire UTF-8 subject.
            int count =
                pcre2_match(regex.get(), reinterpret_cast<PCRE2_SPTR>(text.data()), text.size(), offset,
                            PCRE2_ANCHORED | (offset ? PCRE2_NO_UTF_CHECK : 0), match.get(), nullptr);
            if (count <= 0) throw std::invalid_argument("invalid UTF-8 or unsupported tokenizer input");
            const auto end = pcre2_get_ovector_pointer(match.get())[1];
            auto word = text.substr(offset, end - offset);
            if (count == 2) {
                // Split numeric codepoints into groups of three from the right.
                size_t digits = 0;
                for (unsigned char c : word)
                    digits += (c & 0xc0) != 0x80;
                size_t start = 0;
                for (size_t i = 0; i < word.size(); ++i) {
                    if ((word[i] & 0xc0) == 0x80) continue;
                    if (i && digits % 3 == 0) {
                        bpe(word.substr(start, i - start), out);
                        start = i;
                    }
                    --digits;
                }
                word.remove_prefix(start);
            }
            bpe(word, out);
            offset = end;
        }
    }
};

Tokenizer::Tokenizer(const GGUF& model) : impl_(std::make_shared<Impl>(model)) {
}

std::vector<int> Tokenizer::encode(std::string_view text) const {
    std::vector<int> ids;
    impl_->append(text, ids);
    return ids;
}

std::vector<int> Tokenizer::chat(const Request& request, ToolSpan* tools) const {
    if (tools) *tools = {};
    const auto& messages = request.messages;
    const auto& effort = request.reasoning_effort;
    if (effort != "low" && effort != "high" && effort != "max")
        throw std::invalid_argument("reasoning_effort must be low, high or max");
    std::vector<int> ids{impl_->bos};
    auto control = [&](std::string_view name) { ids.push_back(impl_->controls.at(name)); };
    auto system_message = [&](std::string_view text) {
        control("[SYSTEM_PROMPT]");
        impl_->append(text, ids);
        control("[/SYSTEM_PROMPT]");
    };
    bool first_user = true;
    std::vector<std::string_view> call_ids;
    // Insert controls separately so literal strings like "[/INST]" stay plain text.
    for (size_t i = 0; i < messages.size();) {
        const auto& role = messages[i].role;
        if (role == "system") {
            system_message(messages[i++].content);
            continue;
        }
        if (role == "tool") {
            // Parallel calls may finish out of order. The template omits IDs
            // and pairs results with calls by their position in the prompt.
            std::unordered_map<std::string_view, std::string_view> results;
            do {
                const auto& msg = messages[i++];
                if (!results.emplace(msg.tool_call_id, msg.content).second)
                    throw std::invalid_argument("duplicate tool result");
            } while (i < messages.size() && messages[i].role == role);
            if (results.size() != call_ids.size())
                throw std::invalid_argument("expected one result per tool call");
            for (auto id : call_ids) {
                auto result = results.find(id);
                if (result == results.end()) throw std::invalid_argument("missing tool result");
                control("[TOOL_RESULTS]");
                impl_->append(result->second, ids);
                control("[/TOOL_RESULTS]");
            }
            call_ids.clear();
            continue;
        }
        if (role != "user" && role != "assistant")
            throw std::invalid_argument("unsupported message role: " + role);
        if (role == "user" && first_user) {
            const auto start = ids.size();
            if (!request.tools_json.empty()) {
                // Recover the single-call limit with the catalog. A cache miss
                // must leave the original tool-free prompt unchanged.
                if (!request.parallel_tool_calls)
                    system_message("Make at most one function call on this turn.");
                control("[AVAILABLE_TOOLS]");
                impl_->append(request.tools_json, ids);
                control("[/AVAILABLE_TOOLS]");
            }
            if (tools) *tools = {start, ids.size()};
            control("[MODEL_SETTINGS]");
            impl_->append("{\"reasoning_effort\": \"" + effort + "\"}", ids);
            control("[/MODEL_SETTINGS]");
            first_user = false;
        }
        if (role == "user") control("[INST]");
        if (role == "assistant" && !messages[i].reasoning.empty()) {
            control("[THINK]");
            const auto& reasoning = messages[i].reasoning;
            ids.insert(ids.end(), reasoning.begin(), reasoning.end());
            control("[/THINK]");
        }
        const auto start = i;
        std::string content;
        do {
            const auto& part = messages[i++].content;
            if (part.empty()) continue;
            if (!content.empty()) content += "\n\n";
            content += part;
        } while (i < messages.size() && messages[i].role == role && messages[i].reasoning.empty());
        impl_->append(content, ids);
        if (role == "user") {
            control("[/INST]");
        } else {
            // Assistant text precedes all calls in the turn and a single EOS.
            call_ids.clear();
            for (auto j = start; j < i; ++j) {
                for (const auto& call : messages[j].tool_calls) {
                    call_ids.push_back(call.id);
                    control("[TOOL_CALLS]");
                    impl_->append(call.name, ids);
                    control("[ARGS]");
                    impl_->append(call.arguments, ids);
                }
            }
            ids.push_back(impl_->eos);
        }
    }
    return ids;
}

std::string Tokenizer::piece(int token) const {
    return impl_->pieces.at(static_cast<size_t>(token));
}

bool Tokenizer::is_stop(int token) const {
    return token == impl_->eos;
}

std::optional<ToolMarker> Tokenizer::tool_marker(int token) const {
    if (token == impl_->tool_call) return ToolMarker::call;
    if (token == impl_->arguments) return ToolMarker::arguments;
    return std::nullopt;
}

int Tokenizer::tool_marker_id(ToolMarker marker) const {
    return marker == ToolMarker::call ? impl_->tool_call : impl_->arguments;
}
} // namespace dotori
