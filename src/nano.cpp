#include "dotori/nano.hpp"
#include "dotori/gguf.hpp"
#include "dotori/gpu.hpp"
#include "dotori/linear.hpp"
#include "dotori/tokenizer.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <list>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>

namespace dotori {
namespace {
using U = uint32_t;
constexpr U D = 3072, vocab = 262144, layers = 40, routes = 10, banks = 512;
constexpr U group_size = 256, state_size = 24 * 64 * 128, conv_size = 3 * 16896;
constexpr U div_up(U a, U b) {
    return (a + b - 1) / b;
}
constexpr U tile_cap(U n) {
    return std::min(routes * n, banks + div_up(routes * n, 16));
}
constexpr bool mqa(U l) {
    return l == 3 || l == 7 || l == 12 || l == 17 || l == 22 || l == 27 || l == 32 || l == 36 || l == 40;
}
// The exceptions in the published hybrid pattern are easier to review as a list.
constexpr bool mixer_only(U l) {
    return l == 2 || l == 6 || l == 11 || l == 16 || l == 21 || l == 26 || l == 31 || l == 35;
}
std::string shaders(const std::string& dir) {
    std::ostringstream s;
    for (auto name : {"iq_tables.metal", "linear.metal", "nano.metal"}) {
        auto path = dir + "/" + name;
        std::ifstream f(path);
        if (!f) throw std::runtime_error("cannot open " + path + " (use --kernels DIR)");
        s << f.rdbuf() << '\n';
    }
    return s.str();
}
struct Matrix {
    Buffer data;
    U cols, rows, type, n_experts;
};
struct Weights {
    const GGUF& gguf;
    Buffer mapping;
    std::string prefix;
    Weights layer(U l) const { return {gguf, mapping, "blk." + std::to_string(l) + "."}; }
    const Tensor& checked(const std::string& name, std::vector<uint64_t> shape) const {
        const Tensor& x = gguf.tensor(prefix + name);
        if (x.shape != shape) throw std::runtime_error("unexpected dimensions for " + prefix + name);
        return x;
    }
    Buffer view(const Tensor& x) const {
        return mapping.slice(
            static_cast<const std::byte*>(x.data) - static_cast<const std::byte*>(gguf.base()), x.bytes);
    }
    Buffer floats(const std::string& name, U cols, U rows = 1) const {
        std::vector<uint64_t> shape{cols};
        if (rows > 1) shape.push_back(rows);
        auto& x = checked(name, std::move(shape));
        if (x.type != 0) throw std::runtime_error("expected float32 for " + prefix + name);
        return view(x);
    }
    Matrix matrix(const std::string& name, U cols, U rows, U n_experts = 0) const {
        std::vector<uint64_t> shape{cols, rows};
        if (n_experts) shape.push_back(n_experts);
        auto& x = checked(name + ".weight", std::move(shape));
        return {view(x), cols, rows, x.type, n_experts};
    }
};
struct LayerState {
    Buffer k, v, index_k;
    Buffer memory, history, saved_memory, saved_history;
};
struct Prefix {
    U pos;
    bool speculate;
    std::vector<int> key;
    std::unique_ptr<std::byte[]> state;
    size_t bytes;
};
void check_metadata(const GGUF& file, bool draft) {
    if (file.string("general.architecture") != "nemochonk" ||
        file.integer("nemochonk.block_count") != (draft ? 41 : 40) ||
        file.integer("nemochonk.embedding_length") != D || file.integer("nemochonk.vocab_size") != vocab ||
        file.integer("nemochonk.expert_count") != banks ||
        file.integer("nemochonk.expert_used_count") != routes ||
        file.integer("nemochonk.attention.indexer.top_k") != 2048 ||
        file.integer("nemochonk.attention.head_count") != 16 ||
        file.integer("nemochonk.ssm.group_count") != 24 || file.integer("nemochonk.ssm.state_size") != 128 ||
        file.integer("nemochonk.hyper_connection.count") != 3 ||
        std::abs(file.real("nemochonk.expert_weights_scale") - 3.16) > 1e-4)
        throw std::runtime_error(draft ? "incorrect NemoChonk Nano MTP file"
                                       : "unsupported NemoChonk Nano configuration");
}
} // namespace

struct Nano::Impl {
    Options opt;
    GGUF file;
    std::unique_ptr<GGUF> draft;
    Tokenizer tokenizer;
    GPU gpu;
    Weights target;
    std::unique_ptr<Weights> auxiliary;
    LayerState cache[layers + 1];
    std::list<Prefix> prefixes;
    size_t prefix_bytes = 0;
    Buffer tokens, streams, normed, shortcut, update, q, k, v, gate, alpha, beta, conv, attn, hidden;
    Buffer shared, wide, latent, router, id, probs, up, down, merged, grouped;
    Buffer index_q, index_gate, index_norm, index_scores, selected;
    Buffer logits, blocks, winners, draft_hidden;
    std::mt19937 rng{std::random_device{}()};

    explicit Impl(const Options& o)
        : opt(o), file(o.model), tokenizer(file), gpu(shaders(o.kernels)), target{file, {}, {}} {
        if (!opt.batch || opt.batch > 256 || opt.context < 2 || opt.context > 32768)
            throw std::invalid_argument("context must be 2..32768 and batch 1..256");
        check_metadata(file, false);
        target.mapping = gpu.bind(file.base(), file.size());
        if (!o.mtp.empty()) {
            draft = std::make_unique<GGUF>(o.mtp);
            check_metadata(*draft, true);
            auxiliary =
                std::make_unique<Weights>(Weights{*draft, gpu.bind(draft->base(), draft->size()), {}});
        }
        for (U i = 0; i < layers + unsigned(bool(draft)); i++) {
            auto& s = cache[i];
            if (mqa(i)) {
                s.k = floats(o.context * 256);
                s.v = floats(o.context * 256);
                s.index_k = floats(o.context * 128);
            } else {
                s.memory = floats(state_size);
                s.history = floats(conv_size);
                // Unused checkpoint arguments still need a valid binding.
                s.saved_memory = draft ? floats(state_size) : s.memory;
                s.saved_history = draft ? floats(conv_size) : s.history;
            }
        }
        const U b = std::max(o.batch, 2u);
        tokens = floats(b);
        streams = floats(3 * b * D);
        normed = floats(b * D);
        shortcut = floats(b * D);
        update = floats(b * D);
        q = floats(b * 4096);
        k = floats(b * 9216);
        v = floats(b * 4608);
        gate = floats(b * 1536);
        alpha = floats(b * 24);
        beta = floats(b * 72);
        conv = floats(b * 16896);
        attn = floats(b * 4096);
        hidden = floats(b * D);
        draft_hidden = floats(b * D);
        shared = floats(b * D);
        wide = floats(b * 12288);
        latent = floats(b * 768);
        router = floats(b * banks);
        id = floats(b * routes);
        probs = floats(b * routes);
        up = floats(b * routes * 4096);
        down = floats(b * routes * 768);
        merged = floats(b * 768);
        grouped = floats(1 + 18 * tile_cap(b));
        index_q = floats(b * 512);
        index_gate = floats(b * 4);
        index_norm = floats(b * D);
        index_scores = floats(b * o.context);
        selected = floats(b * 2048);
        logits = floats(vocab * 2);
        blocks = floats(2048);
        winners = floats(2);
        std::cerr << "Metal: " << gpu.name() << " | " << file.tensors().size() << " tensors | context "
                  << o.context << " | batch " << o.batch << " | MTP " << (draft ? "greedy" : "off") << "\n";
    }
    Buffer floats(size_t n) { return gpu.allocate(n * sizeof(float)); }
    static Buffer rows(Buffer b, U start, U count, U width = D) {
        return b.slice(4ull * start * width, 4ull * count * width);
    }
    void map(const char* op, U count, std::initializer_list<Arg> args) {
        if (count % group_size) throw std::logic_error("unaligned element count");
        gpu.launch(op, {count / group_size}, group_size, args);
    }
    void embed(const Weights& weights, std::span<const int> input, Buffer dest) {
        U n = U(input.size());
        auto m = weights.matrix("token_embd", D, vocab);
        std::memcpy(gpu.host(tokens), input.data(), input.size_bytes());
        gpu.launch("dotori_embed", {div_up(D, 1024), n}, 128,
                   {m.data, tokens, dest, Arg(D, vocab, n, m.type)});
    }
    void linear(Matrix w, Buffer x, Buffer y, U n, bool per_expert = false) {
        U r = w.n_experts ? routes : 0;
        if (x.bytes < 4ull * w.cols * n * (per_expert ? routes : 1) ||
            y.bytes < 4ull * w.rows * n * std::max(1u, r))
            throw std::logic_error("projection scratch buffer too small");
        Arg p(w.cols, w.rows, n, w.type), e(r, per_expert);
        if (n < (r ? 32u : 8u)) {
            auto dispatch = vector_projection(w.cols, w.rows, n, w.type, r);
            gpu.launch(dispatch.kernel, dispatch.groups, 128, {w.data, x, y, p, id, e});
        } else if (r) {
            if (!per_expert) gpu.launch("dotori_group_routes", {1}, 128, {id, id, id, p, id, e, grouped});
            gpu.launch("dotori_gemm_routed", {div_up(w.rows, 32), tile_cap(n)}, 128,
                       {w.data, x, y, p, id, e, grouped});
        } else {
            gpu.launch("dotori_gemm", {div_up(w.rows, 32), div_up(n, 16)}, 128, {w.data, x, y, p, id, e});
        }
    }
    void norm(Buffer x, Buffer scale, Buffer dest, U n, U dim = D, Buffer bias = {}) {
        gpu.launch("norm_rows", {n}, 256,
                   {x, scale, bias.bytes ? bias : scale, dest, Arg(dim, bias.bytes != 0)});
    }
    void read(const Weights& w, const std::string& name, const std::string& scale, Buffer dest, U n) {
        gpu.launch(
            "hc_read", {n}, 256,
            {streams, w.floats("hc_" + name + "_read.weight", 3), w.floats(scale + ".weight", D), dest});
    }
    void write(const Weights& w, const std::string& name, U n) {
        map("hc_write", n * D,
            {streams, w.floats("hc_" + name + "_mix.weight", 3, 3),
             w.floats("hc_" + name + "_write.weight", 3), update});
    }
    void gdp(const Weights& w, LayerState& s, U n, U pos, bool checkpoint) {
        linear(w.matrix("attn_q", D, 3072), normed, q, n);
        linear(w.matrix("attn_k", D, 9216), normed, k, n);
        linear(w.matrix("attn_v", D, 4608), normed, v, n);
        linear(w.matrix("attn_gate", D, 1536), normed, gate, n);
        linear(w.matrix("ssm_alpha", D, 24), normed, alpha, n);
        linear(w.matrix("ssm_beta", D, 72), normed, beta, n);
        Arg cfg(n, pos, checkpoint, 0);
        map("causal_conv", 16896,
            {q, k, v, w.floats("ssm_conv1d.weight", 4, 16896), s.history, conv, cfg, s.saved_history});
        map("head_l2", n * 96 * 32, {conv});
        map("delta_product", 24 * 64 * 32,
            {conv, alpha, beta, w.floats("ssm_a.weight", 24), w.floats("ssm_dt.bias", 24), s.memory, gate,
             attn, cfg, s.saved_memory});
        map("gdp_rms", n * 24 * 32, {attn, w.floats("ssm_norm.weight", 1536)});
        linear(w.matrix("attn_output", 1536, D), attn, update, n);
    }

    void fill_kv(const Weights& w, LayerState& s, U n, U pos) {
        linear(w.matrix("attn_k", D, 256), normed, rows(s.k, pos, n, 256), n);
        linear(w.matrix("attn_v", D, 256), normed, rows(s.v, pos, n, 256), n);
        if (opt.context > 2048) {
            linear(w.matrix("indexer.attn_k", D, 128), normed, k, n);
            norm(k, w.floats("indexer.k_norm.weight", 128), rows(s.index_k, pos, n, 128), n, 128,
                 w.floats("indexer.k_norm.bias", 128));
        }
    }

    void attention(const Weights& w, LayerState& s, U n, U pos) {
        fill_kv(w, s, n, pos);
        linear(w.matrix("attn_q", D, 4096), normed, q, n);
        if (pos + n > 2048) {
            norm(normed, w.floats("indexer.q_norm.weight", D), index_norm, n, D,
                 w.floats("indexer.q_norm.bias", D));
            linear(w.matrix("indexer.attn_q_b", D, 512), index_norm, index_q, n);
            linear(w.matrix("indexer.proj", D, 4), normed, index_gate, n);
            Arg shape(pos, opt.context);
            gpu.launch("index_scores", {div_up(pos + n, 8), n}, 256,
                       {index_q, s.index_k, index_gate, index_scores, shape});
            gpu.launch("select_keys", {n}, 256, {index_scores, selected, shape});
        }
        gpu.launch("causal_mqa", {16, n}, 256, {q, s.k, s.v, selected, attn, pos});
        linear(w.matrix("attn_output", 4096, D), attn, update, n);
    }

    void moe(const Weights& w, U n) {
        linear(w.matrix("ffn_gate_inp", D, 512), shortcut, router, n);
        gpu.launch("route10", {n}, 256, {router, w.floats("exp_probs_b.bias", 512), id, probs});
        linear(w.matrix("ffn_latent_down", D, 768), shortcut, latent, n);
        linear(w.matrix("ffn_up_exps", 768, 4096, banks), latent, up, n);
        map("sqrelu", n * routes * 4096, {up});
        linear(w.matrix("ffn_down_exps", 4096, 768, banks), up, down, n, true);
        map("merge10", n * 768, {down, probs, merged});
        norm(merged, w.floats("ffn_routed_norm.weight", 768), merged, n, 768);
        linear(w.matrix("ffn_latent_up", 768, D), merged, update, n);
        linear(w.matrix("ffn_up_shexp", D, 4096), normed, wide, n);
        map("sqrelu", n * 4096, {wide});
        linear(w.matrix("ffn_down_shexp", 4096, D), wide, shared, n);
        map("sum_rows2", n * D, {shared, update, update});
    }
    void project(const Weights& w, Buffer h, U n, float temperature) {
        linear(w.matrix("output", D, vocab), h, logits, n);
        if (temperature > 0)
            map("sample_logits", vocab * n, {logits, Arg(rng(), std::bit_cast<U>(temperature))});
        gpu.launch("best_block", {n * 1024}, 256, {logits, blocks});
        gpu.launch("best_token", {n}, 256, {logits, blocks, winners});
    }
    int winner(U row = 0) {
        U token = static_cast<const U*>(gpu.host(winners))[row];
        if (token >= vocab) throw std::runtime_error("non-finite model logits");
        return int(token);
    }

    // A prompt and generated tokens both advance the same target state. Only
    // the last row normally needs logits. A speculative pair needs both rows.
    void advance(std::span<const int> ids, U pos, U outputs, float temperature) {
        const U n = U(ids.size());
        const bool verify = outputs == 2;
        if (n == 0 || n > std::max(opt.batch, 2u) || pos + n > opt.context || outputs > n)
            throw std::logic_error("invalid target batch");
        embed(target, ids, normed);
        map("hc_init", n * D, {normed, streams});
        for (U l = 0; l < layers; l++) {
            const auto w = target.layer(l);
            bool routed = l >= 3 && l < 38 && !mixer_only(l);
            read(w, "attn", "attn_norm", normed, n);
            if (routed) read(w, "moe", "ffn_pre_exp_norm", shortcut, n);
            if (mqa(l))
                attention(w, cache[l], n, pos);
            else
                gdp(w, cache[l], n, pos, verify);
            write(w, "attn", n);
            if (mixer_only(l)) continue;
            read(w, "ffn", "ffn_norm", normed, n);
            if (routed)
                moe(w, n);
            else {
                linear(w.matrix("ffn_up", D, 12288), normed, wide, n);
                map("sqrelu", n * 12288, {wide});
                linear(w.matrix("ffn_down", 12288, D), wide, update, n);
            }
            write(w, "ffn", n);
        }
        read(target, "head", "output_norm", hidden, n);
        if (outputs) project(target, rows(hidden, n - outputs, outputs), outputs, temperature);
        gpu.finish();
    }
    // Each draft row consumes (hidden[i], token[i+1]). Its attention cache
    // is independent from the target. Warm the prefix before predicting.
    void predict(std::span<const int> next, Buffer prev, U pos, bool need_logits) {
        const U n = U(next.size());
        if (!n || pos + n > opt.context || prev.bytes < 4ull * n * D)
            throw std::logic_error("invalid draft batch");
        const auto& aux = *auxiliary;
        auto w = aux.layer(layers);
        embed(aux, next, normed);
        norm(normed, w.floats("nextn.enorm.weight", D), normed, n);
        norm(prev, w.floats("nextn.hnorm.weight", D), draft_hidden, n);
        map("concat_pair", n * D, {normed, draft_hidden, wide});
        linear(w.matrix("nextn.eh_proj", D * 2, D), wide, draft_hidden, n);
        norm(draft_hidden, w.floats("attn_norm.weight", D), normed, n);
        if (!need_logits) {
            // The only draft block has no downstream layer. Prefill needs just its KV cache.
            fill_kv(w, cache[layers], n, pos);
            gpu.finish();
            return;
        }
        attention(w, cache[layers], n, pos);
        norm(draft_hidden, w.floats("ffn_pre_exp_norm.weight", D), shortcut, n);
        map("sum_rows2", n * D, {draft_hidden, update, draft_hidden});
        norm(draft_hidden, w.floats("ffn_norm.weight", D), normed, n);
        moe(w, n);
        map("sum_rows2", n * D, {draft_hidden, update, draft_hidden});
        norm(rows(draft_hidden, n - 1, 1), w.floats("nextn.shared_head_norm.weight", D), normed, 1);
        project(aux, normed, 1, 0);
        gpu.finish();
    }
    void reject() {
        for (U i = 0; i < layers; i++)
            if (!mqa(i)) {
                std::swap(cache[i].memory, cache[i].saved_memory);
                std::swap(cache[i].history, cache[i].saved_history);
            }
        // KV entries for the rejected position are overwritten on the next step.
    }

    // Only visit live state at a completed batch boundary, after gpu.finish().
    // The recurrent layers cannot rewind by merely shortening the attention KV.
    void prefix_buffers(U pos, bool speculate, auto visit) {
        for (U i = 0; i < layers + unsigned(speculate); ++i) {
            auto& s = cache[i];
            if (mqa(i)) {
                visit(rows(s.k, 0, pos, 256));
                visit(rows(s.v, 0, pos, 256));
                if (opt.context > 2048) visit(rows(s.index_k, 0, pos, 128));
            } else {
                visit(s.memory);
                visit(s.history);
            }
        }
    }

    U restore_prefix(std::span<const int> prompt, bool speculate) {
        auto best = prefixes.end();
        for (auto it = prefixes.begin(); it != prefixes.end(); ++it) {
            if (it->speculate != speculate || it->pos >= prompt.size()) continue;
            if (best != prefixes.end() && it->pos <= best->pos) continue;
            if (std::equal(it->key.begin(), it->key.end(), prompt.begin())) best = it;
        }
        if (best == prefixes.end()) return 0;
        prefixes.splice(prefixes.begin(), prefixes, best);
        auto* src = best->state.get();
        prefix_buffers(best->pos, speculate, [&](Buffer b) {
            std::memcpy(gpu.host(b), src, b.bytes);
            src += b.bytes;
        });
        return best->pos;
    }

    void save_prefix(std::span<const int> prompt, U pos, bool speculate) {
        // Draft row pos-1 already consumed token pos. Include it in the exact match.
        auto key = prompt.first(pos + unsigned(speculate));
        size_t bytes = 0;
        prefix_buffers(pos, speculate, [&](Buffer b) { bytes += b.bytes; });
        constexpr size_t budget = 1ull << 30;
        size_t total = bytes + key.size_bytes();
        if (total > budget) return;
        while (prefix_bytes + total > budget) {
            prefix_bytes -= prefixes.back().bytes;
            prefixes.pop_back();
        }
        auto state = std::make_unique_for_overwrite<std::byte[]>(bytes);
        auto* dst = state.get();
        prefix_buffers(pos, speculate, [&](Buffer b) {
            std::memcpy(dst, gpu.host(b), b.bytes);
            dst += b.bytes;
        });
        prefixes.push_front({pos, speculate, {key.begin(), key.end()}, std::move(state), total});
        prefix_bytes += total;
    }

    Stats generate(const Request& r, const Sink& sink) {
        using Clock = std::chrono::steady_clock;
        auto begin = Clock::now();
        auto prompt = tokenizer.chat(r);
        if (prompt.empty() || prompt.size() >= opt.context)
            throw std::invalid_argument("prompt exceeds context");
        if (r.max_tokens <= 0 || !(r.temperature >= 0 && r.temperature <= 2))
            throw std::invalid_argument("invalid sampling parameters");
        U length = U(prompt.size()), remaining = std::min(U(r.max_tokens), opt.context - length);
        const bool speculate = draft && r.temperature == 0 && remaining >= 3;
        U pos = restore_prefix(prompt, speculate), last = 0, accepted = 0, tested = 0;
        Stats stats{int(length)};
        stats.cached_tokens = int(pos);
        while (pos < length) {
            if (pos && !sink({})) {
                std::cerr << "cancelled prefill=" << pos << "/" << length << '\n';
                return {int(pos)};
            }
            U n = std::min(opt.batch, length - pos);
            bool final = pos + n == length;
            advance(std::span(prompt).subspan(pos, n), pos, final ? 1 : 0, r.temperature);
            if (speculate && n > unsigned(final))
                predict(std::span(prompt).subspan(pos + 1, n - unsigned(final)), hidden, pos, false);
            pos += n;
            last = n - 1;
            // Replay the final batch for fresh logits and the same batch shapes as a cold run.
            if (opt.cache && !final && length - pos <= opt.batch) save_prefix(prompt, pos, speculate);
        }
        auto first = Clock::now();
        bool thinking = false;
        auto emit = [&](int token) {
            --remaining;
            ++stats.completion_tokens;
            if (tokenizer.is_stop(token)) {
                stats.stopped = true;
                return false;
            }
            if (token == 34 || token == 35) {
                thinking = token == 34;
                return sink({});
            }
            if (thinking) {
                ++stats.reasoning_tokens;
                return sink({});
            }
            if (sink.marker) {
                if (auto marker = tokenizer.tool_marker(token)) return sink.marker(*marker);
            }
            return sink(tokenizer.piece(token));
        };
        int current = winner(), previous = -1;
        while (remaining) {
            if (!emit(current) || !remaining) break;
            if (!speculate || remaining < 2) {
                advance({&current, 1}, pos++, 1, r.temperature);
                current = winner();
                continue;
            }
            int pair[2] = {previous, current};
            U count = previous < 0 ? 1 : 2;
            predict({pair + 2 - count, count}, rows(hidden, last + 1 - count, count), pos - count, true);
            int proposed = winner();
            int verify[2] = {current, proposed};
            advance(verify, pos, 2, 0);
            ++tested;
            ++pos;
            if (proposed != winner(0)) {
                reject();
                current = winner(0);
                previous = -1;
                last = 0;
            } else {
                ++accepted;
                if (!emit(proposed)) break;
                ++pos;
                previous = proposed;
                current = winner(1);
                last = 1;
            }
        }
        const double prefill = std::chrono::duration<double>(first - begin).count();
        const double elapsed = std::chrono::duration<double>(Clock::now() - first).count();
        std::cerr << "prompt=" << length << " cached=" << stats.cached_tokens << " prefill_s=" << prefill
                  << " generated=" << stats.completion_tokens << " decode_s=" << elapsed;
        if (prefill > 0) std::cerr << " prefill_tps=" << (length - stats.cached_tokens) / prefill;
        // The last prompt row already produced the first completion token.
        if (stats.completion_tokens > 1 && elapsed > 0)
            std::cerr << " decode_tps=" << (stats.completion_tokens - 1) / elapsed;
        if (tested) std::cerr << " accepted=" << accepted << "/" << tested;
        std::cerr << '\n';
        return stats;
    }
};

Nano::Nano(const Options& o) : impl(std::make_unique<Impl>(o)) {
}
Nano::~Nano() = default;
Stats Nano::generate(const Request& r, const Sink& sink) {
    try {
        return impl->generate(r, sink);
    } catch (...) {
        // Tensor lookup and buffer slicing can also throw between Metal launches.
        impl->gpu.discard();
        throw;
    }
}
} // namespace dotori
