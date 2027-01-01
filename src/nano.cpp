#include "dotori/nano.hpp"
#include "dotori/gguf.hpp"
#include "dotori/gpu.hpp"
#include "dotori/linear.hpp"
#include "dotori/memory.hpp"
#include "dotori/tokenizer.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace dotori {
namespace {
using U = uint32_t;
using Clock = std::chrono::steady_clock;
constexpr U max_slots = 3;
constexpr size_t memory_budget = 56ull << 30;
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
constexpr bool routed_layer(U l) {
    return l >= 3 && l < 38 && !mixer_only(l);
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
    MixerProjection mixer(Buffer output) const {
        if (cols != D || n_experts) throw std::logic_error("invalid mixer weights");
        return {data, output, rows, type};
    }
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
struct Prefix {
    U pos;
    bool speculate;
    std::vector<int> key;
    std::unique_ptr<std::byte[]> state;
    size_t bytes;
    std::optional<ToolScope> scope;
    ToolSpan tools;

    bool matches(std::span<const int> prompt, bool draft) const {
        // A scoped key also retains the final prompt batch for catalog validation.
        return speculate == draft && pos < prompt.size() &&
               std::equal(key.begin(), key.begin() + pos + unsigned(draft), prompt.begin());
    }

    bool extends_history(std::span<const int> prompt, size_t insertion) const {
        // Compare the entire preceding request, including the tail beyond the KV
        // checkpoint. The only missing tokens may be its native tool catalog.
        return tools.begin == insertion && tools.end > insertion &&
               prompt.size() >= key.size() - (tools.end - insertion) &&
               std::equal(key.begin(), key.begin() + insertion, prompt.begin()) &&
               std::equal(key.begin() + tools.end, key.end(), prompt.begin() + insertion);
    }
};
struct LayerState {
    Buffer k, v, index_k;
    Buffer memory, history, saved_memory, saved_history;
};
struct State {
    LayerState cache[layers + 1];
    Buffer hidden;
    U capacity = 0;
    KvClaim claim;
    // For an oversized prefix, KV stays in this slot. Only recurrent state is copied.
    std::optional<Prefix> resident;
};

// The Metal worker owns the live state. Queue usage with each token or prefill
// heartbeat so cancellation reports exactly what the caller has received.
struct Sequence {
    Clock::time_point begin = Clock::now(), first;
    std::vector<int> prompt;
    std::optional<ToolScope> scope;
    ToolSpan tools;
    bool compaction = false;
    bool default_compaction_limit = false;
    State* state = nullptr;
    float temperature, min_p_offset;
    U pos = 0, remaining, last = 0, accepted = 0, tested = 0;
    U batched_steps = 0, peak_batch = 1;
    int current = -1, previous = -1;
    bool speculate;
    bool tools_enabled;
    Stats stats;

    bool has_catalog() const { return scope && tools.end > tools.begin; }

    std::mutex mutex;
    std::condition_variable changed;
    struct Output {
        int token;
        Stats stats;
    };
    std::deque<Output> output;
    std::atomic<bool> cancelled = false;
    bool done = false;
    std::exception_ptr error;

    void send(int token) {
        std::lock_guard lock(mutex);
        output.push_back({token, stats});
        changed.notify_one();
    }
    void finish(std::exception_ptr failure = {}) {
        std::lock_guard lock(mutex);
        error = failure;
        done = true;
        changed.notify_one();
    }
};
using Batch = std::span<Sequence* const>;
void check_metadata(const GGUF& file, bool draft, U context) {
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
    if (context > file.integer("nemochonk.context_length"))
        throw std::invalid_argument("context exceeds model metadata");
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
    std::array<Matrix, layers> decode_routers{};
    std::array<State, max_slots> states;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::shared_ptr<Sequence>> pending;
    bool shutdown = false;
    std::thread worker;
    std::list<Prefix> prefixes;
    size_t prefix_bytes = 0;
    Buffer tokens, streams, normed, shortcut, update, q, k, v, gate, alpha, beta, conv, attn;
    Buffer shared, wide, latent, router, id, probs, up, down, merged, grouped;
    Buffer index_q, index_gate, index_norm, index_scores, selected, decode_scores;
    U index_stride = 0;
    U kv_limit = 0;
    Buffer logits, blocks, winners, draft_hidden;
    std::mt19937 rng{std::random_device{}()};

    explicit Impl(const Options& o)
        : opt(o), file(o.model), tokenizer(file), gpu(shaders(o.kernels)), target{file, {}, {}} {
        if (!opt.batch || opt.batch > 256 || opt.context < 2 || opt.context > max_context_tokens)
            throw std::invalid_argument("context must be 2..1048576 and batch 1..256");
        if (!o.slots || o.slots > max_slots) throw std::invalid_argument("slots must be 1..3");
        check_metadata(file, false, o.context);
        if (file.size() >= memory_budget) throw std::invalid_argument("model exceeds 56 GiB budget");
        target.mapping = gpu.bind(file.base(), file.size());
        for (U l = 0; l < layers; ++l) {
            if (!routed_layer(l)) continue;
            auto& m = decode_routers[l];
            m = target.layer(l).matrix("ffn_gate_inp", D, banks);
            if (m.type == 0) {
                auto packed = exact_bf16(gpu, m.data);
                if (packed.bytes) m = {packed, D, banks, 30, 0};
            }
        }
        if (!o.mtp.empty()) {
            draft = std::make_unique<GGUF>(o.mtp);
            check_metadata(*draft, true, o.context);
            if (draft->size() >= memory_budget - file.size())
                throw std::invalid_argument("model and draft exceed 56 GiB budget");
            auxiliary =
                std::make_unique<Weights>(Weights{*draft, gpu.bind(draft->base(), draft->size()), {}});
        }
        const U outputs = std::max(o.slots, 2u);
        const U b = std::max(o.batch, outputs);
        for (auto& state : std::span(states).first(o.slots)) {
            state.hidden = floats(b * D);
            for (U i = 0; i < layers; i++) {
                if (mqa(i)) continue;
                auto& s = state.cache[i];
                s.memory = floats(state_size);
                s.history = floats(conv_size);
                // Unused checkpoint arguments still need a valid binding.
                s.saved_memory = draft ? floats(state_size) : s.memory;
                s.saved_history = draft ? floats(conv_size) : s.history;
            }
        }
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
        selected = floats(b * 2048);
        decode_scores = floats(16 * 2048);
        logits = floats(vocab * outputs);
        blocks = floats(1024 * outputs);
        winners = floats(outputs);
        configure_memory();
        std::cerr << "Metal: " << gpu.name() << " | " << file.tensors().size() << " tensors | context "
                  << opt.context << " | batch " << opt.batch << " | slots " << opt.slots << " | MTP "
                  << (draft ? "greedy" : "off") << "\n";
        worker = std::thread([this] { schedule(); });
    }
    ~Impl() {
        {
            std::lock_guard lock(mutex);
            shutdown = true;
        }
        changed.notify_one();
        worker.join();
    }
    Buffer floats(size_t n) { return gpu.allocate(n * sizeof(float)); }
    void kv_layer(LayerState& s, auto visit) const {
        visit(s.k, 256 * sizeof(float));
        visit(s.v, 256 * sizeof(float));
        if (opt.context > 2048) visit(s.index_k, 128 * sizeof(float));
    }
    void kv_buffers(State& state, bool speculate, auto visit) const {
        for (U i = 0; i < layers + unsigned(speculate); ++i)
            if (mqa(i)) kv_layer(state.cache[i], visit);
    }
    void configure_memory() {
        // Account for weights once, plus fixed Metal buffers, the shared LRU,
        // and resident recurrent snapshots (including one replacement in flight).
        const auto fixed = std::max(gpu.buffer_bytes(), gpu.allocated_bytes());
        const auto snapshot = state_bytes(states[0], 0, bool(draft)) + opt.context * sizeof(int);
        const auto resident = opt.cache ? (opt.slots + 1) * snapshot : 0;
        constexpr size_t host_reserve = 1ull << 30; // Tokenizer, requests, runtime and allocation rounding.
        const auto base = fixed + resident + host_reserve;
        const auto shared = opt.cache ? opt.prefix_budget : 0;
        if (base >= memory_budget || shared >= memory_budget - base)
            throw std::invalid_argument("fixed allocations exceed 56 GiB budget");

        // Growth replaces one layer buffer at a time. Reserve the largest
        // overlap, and both copies of the shared index scratch during resize.
        size_t row = 0, largest = 0;
        kv_buffers(states[0], bool(draft), [&](Buffer, size_t width) {
            row += width;
            largest = std::max(largest, width);
        });
        const size_t scratch = opt.context > 2048 ? 2 * sizeof(float) * std::max(opt.batch, 2u) : 0;
        kv_limit = (memory_budget - base - shared) / (row + largest + scratch) / 256 * 256;
        if (!kv_limit) throw std::invalid_argument("no KV space in 56 GiB budget");
        std::cerr << "Memory: budget=" << memory_budget << " fixed=" << fixed
                  << " shared=" << shared << " snapshots=" << resident
                  << " host_reserve=" << host_reserve << " replacement=" << kv_limit * largest
                  << " index_scratch=" << kv_limit * scratch << " kv_bytes=" << kv_limit * row
                  << " kv_positions=" << kv_limit << '\n';
    }
    // The catalog reports the configured model window. Admission and growth
    // must also respect how much KV one generation can actually hold.
    U generation_limit() const { return std::min(opt.context, kv_limit); }
    U rounded(U rows) const { return std::min(generation_limit(), div_up(rows, 256) * 256); }

    // A reservation covers a complete prompt. Output grows only while some
    // order can finish every active request, even at their output limits.
    bool claim(State& slot, U rows, U limit) {
        KvClaim next{std::max({slot.claim.held, slot.capacity, rounded(rows)}), rounded(limit)};
        if (next.held == slot.claim.held && next.limit == slot.claim.limit) return true;
        std::array<KvClaim, max_slots> claims;
        for (U i = 0; i < max_slots; ++i)
            claims[i] = &states[i] == &slot ? next : states[i].claim;
        if (!can_finish(claims, kv_limit)) return false;
        slot.claim = next;
        return true;
    }
    // Grow only between completed dispatches. Keep each layer contiguous and
    // replace one buffer at a time, so growth never duplicates the whole slot.
    bool reserve_kv(Sequence& seq, U needed) {
        auto& state = *seq.state;
        if (needed > state.capacity) {
            if (needed > generation_limit()) throw std::logic_error("invalid KV position");
            const U growth = std::clamp(state.capacity / 2, 256u, 65536u);
            const U target = std::max(needed, state.capacity + growth);
            U capacity = rounded(target);
            if (capacity > state.claim.held && !claim(state, capacity, state.claim.limit)) {
                if (!claim(state, needed, state.claim.limit)) return false;
                capacity = state.claim.held;
            }
            kv_buffers(state, seq.speculate,
                       [&](Buffer& b, size_t width) { gpu.resize(b, capacity * width, seq.pos * width); });
            state.capacity = capacity;
        }
        // Shared scratch is released at idle, even if a slot keeps its KV.
        if (state.capacity > 2048 && state.capacity > index_stride) {
            gpu.resize(index_scores, sizeof(float) * state.capacity * std::max(opt.batch, 2u));
            index_stride = state.capacity;
        }
        return true;
    }
    void release_kv(State& state) {
        state.resident.reset();
        // Include any partially grown buffers after an allocation failure.
        kv_buffers(state, bool(draft), [&](Buffer& b, size_t) { gpu.resize(b, 0); });
        state.capacity = 0;
    }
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
            gpu.launch("dotori_gemm", {div_up(w.rows, 32), div_up(n, 32)}, 128, {w.data, x, y, p, id, e});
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
    // The linear layers see one packed tensor. A stateful kernel sees either
    // one contiguous prompt/verification span or a single row per sequence.
    static void segments(Batch batch, U layer, U n, auto visit) {
        const U count = n / U(batch.size());
        U row = 0;
        for (auto* seq : batch) {
            visit(seq->state->cache[layer], seq->pos, row, count);
            row += count;
        }
    }
    void mixer(const Weights& w, U layer, Buffer input, U n, std::array<MixerProjection, 8> jobs) {
        // Without a query we are filling KV for a draft prefix or one
        // sequence in a batch. The batch projects its queries together.
        if (n != 1 || !jobs[0].rows) {
            return gpu.parallel(n >= 8, [&] {
                for (const auto& j : jobs)
                    if (j.rows) linear({j.weights, D, j.rows, j.type, 0}, input, j.output, n);
            });
        }
        // Both projections read the pre-mixer shortcut. The shared expert
        // needs the updated residual stream and stays in moe().
        if (routed_layer(layer)) {
            jobs[6] = decode_routers[layer].mixer(router);
            jobs[7] = w.matrix("ffn_latent_down", D, 768).mixer(latent);
        }
        mixer_projections(gpu, input, shortcut, jobs);
    }
    void gdp(const Weights& w, Batch batch, U layer, U n, bool checkpoint) {
        mixer(w, layer, normed, n,
              {w.matrix("attn_q", D, 3072).mixer(q), w.matrix("attn_k", D, 9216).mixer(k),
               w.matrix("attn_v", D, 4608).mixer(v), w.matrix("attn_gate", D, 1536).mixer(gate),
               w.matrix("ssm_alpha", D, 24).mixer(alpha), w.matrix("ssm_beta", D, 72).mixer(beta)});
        auto filter = w.floats("ssm_conv1d.weight", 4, 16896);
        segments(batch, layer, n, [&](LayerState& s, U pos, U row, U count) {
            map("causal_conv", 16896,
                {rows(q, row, count, 3072), rows(k, row, count, 9216), rows(v, row, count, 4608), filter,
                 s.history, rows(conv, row, count, 16896), Arg(count, pos, checkpoint, 0), s.saved_history});
        });
        map("head_l2", n * 96 * 32, {conv});
        auto a = w.floats("ssm_a.weight", 24), dt = w.floats("ssm_dt.bias", 24);
        segments(batch, layer, n, [&](LayerState& s, U pos, U row, U count) {
            map("delta_product", 24 * 64 * 32,
                {rows(conv, row, count, 16896), rows(alpha, row, count, 24), rows(beta, row, count, 72), a,
                 dt, s.memory, rows(gate, row, count, 1536), rows(attn, row, count, 1536),
                 Arg(count, pos, checkpoint, 0), s.saved_memory});
        });
        map("gdp_rms", n * 24 * 32, {attn, w.floats("ssm_norm.weight", 1536)});
        linear(w.matrix("attn_output", 1536, D), attn, update, n);
    }

    void fill_kv(const Weights& w, U layer, LayerState& s, U n, U pos, Buffer input, Buffer query = {}) {
        mixer(w, layer, input, n,
              {query.bytes ? w.matrix("attn_q", D, 4096).mixer(query) : MixerProjection{},
               w.matrix("attn_k", D, 256).mixer(rows(s.k, pos, n, 256)),
               w.matrix("attn_v", D, 256).mixer(rows(s.v, pos, n, 256)),
               opt.context > 2048 ? w.matrix("indexer.attn_k", D, 128).mixer(k) : MixerProjection{}});
        if (opt.context > 2048) {
            norm(k, w.floats("indexer.k_norm.weight", 128), rows(s.index_k, pos, n, 128), n, 128,
                 w.floats("indexer.k_norm.bias", 128));
        }
    }

    void prepare_attention(const Weights& w, U layer, LayerState& s, U pos, U row, U n, Buffer query = {}) {
        auto input = rows(normed, row, n);
        fill_kv(w, layer, s, n, pos, input, query);
        if (pos + n > 2048) {
            norm(input, w.floats("indexer.q_norm.weight", D), index_norm, n, D,
                 w.floats("indexer.q_norm.bias", D));
            gpu.parallel(n >= 8, [&] {
                linear(w.matrix("indexer.attn_q_b", D, 512), index_norm, index_q, n);
                linear(w.matrix("indexer.proj", D, 4), input, index_gate, n);
            });
            Arg shape(pos, index_stride);
            gpu.launch("index_scores", {div_up(pos + n, 8), n}, 256,
                       {index_q, s.index_k, index_gate, index_scores, shape});
            gpu.launch("select_keys", {n}, 256, {index_scores, rows(selected, row, n, 2048), shape});
        }
    }
    void attention(const Weights& w, Batch batch, U layer, U n) {
        auto& first = batch.front()->state->cache[layer];
        if (batch.size() == 1) {
            // Draft prediction uses hidden rows immediately preceding the target position.
            const U pos = batch.front()->pos - (layer == layers ? n : 0);
            prepare_attention(w, layer, first, pos, 0, n, q);
            if (n == 1) {
                gpu.launch("decode_scores", {div_up(std::min(pos + 1, 2048u), 8)}, 256,
                           {q, first.k, selected, decode_scores, pos});
                gpu.launch("decode_values", {16}, 256, {decode_scores, first.v, selected, attn, pos});
            } else {
                const bool paired = n >= 8;
                gpu.launch(paired ? "prefill_mqa" : "causal_mqa", {paired ? 8u : 16u, n}, 256,
                           {q, first.k, first.v, selected, attn, pos});
            }
        } else {
            // Decode queries share a projection, but each sequence has its own KV buffers.
            linear(w.matrix("attn_q", D, 4096), normed, q, n);
            for (U i = 0; i < n; ++i)
                prepare_attention(w, layer, batch[i]->state->cache[layer], batch[i]->pos, i, 1);
            // A two-row dispatch still needs valid bindings for the unused third slot.
            auto& second = batch[1]->state->cache[layer];
            auto& last = batch.back()->state->cache[layer];
            Arg positions(batch[0]->pos, batch[1]->pos, batch.back()->pos, 0);
            gpu.launch("batched_mqa", {16, n}, 256,
                       {q, selected, attn, positions, first.k, first.v, second.k, second.v, last.k, last.v});
        }
        linear(w.matrix("attn_output", 4096, D), attn, update, n);
    }

    void moe(const Weights& w, U n, bool prepared = false) {
        gpu.parallel(n >= 8, [&] {
            if (!prepared) {
                linear(w.matrix("ffn_gate_inp", D, banks), shortcut, router, n);
                linear(w.matrix("ffn_latent_down", D, 768), shortcut, latent, n);
            }
            linear(w.matrix("ffn_up_shexp", D, 4096), normed, wide, n);
        });
        gpu.launch("route10", {n}, 256, {router, w.floats("exp_probs_b.bias", 512), id, probs});
        linear(w.matrix("ffn_up_exps", 768, 4096, banks), latent, up, n);
        map("sqrelu", n * routes * 4096, {up});
        map("sqrelu", n * 4096, {wide});
        // The routed up projection has already built the map for the down projection.
        gpu.parallel(n >= 8, [&] {
            linear(w.matrix("ffn_down_shexp", 4096, D), wide, shared, n);
            linear(w.matrix("ffn_down_exps", 4096, 768, banks), up, down, n, true);
        });
        map("merge10", n * 768, {down, probs, merged});
        norm(merged, w.floats("ffn_routed_norm.weight", 768), merged, n, 768);
        linear(w.matrix("ffn_latent_up", 768, D), merged, update, n);
        map("sum_rows2", n * D, {shared, update, update});
    }
    void project(const Weights& w, Buffer h, U n, Batch batch) {
        linear(w.matrix("output", D, vocab), h, logits, n);
        for (U i = 0; i < n; ++i) {
            // Both verification rows belong to one sequence. Ordinary decode
            // batches may mix tool-enabled requests and text-only summaries.
            const auto& seq = *batch[batch.size() == 1 ? 0 : i];
            auto row = rows(logits, i, 1, vocab);
            if (!seq.tools_enabled)
                gpu.launch("mask_tool_tokens", {1}, 1,
                           {row, Arg(tokenizer.tool_marker_id(ToolMarker::call),
                                     tokenizer.tool_marker_id(ToolMarker::arguments))});
            if (seq.temperature > 0) {
                // Reuse the argmax scratch space until selection begins.
                if (std::isfinite(seq.min_p_offset)) gpu.launch("sample_peaks", {256}, 256, {row, blocks});
                map("sample_logits", vocab,
                    {row, Arg(rng(), std::bit_cast<U>(seq.temperature)), blocks,
                     Arg(std::bit_cast<U>(seq.min_p_offset))});
            }
        }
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
    void advance(Batch batch, std::span<const int> ids, U outputs) {
        const U n = U(ids.size());
        const bool verify = batch.size() == 1 && outputs == 2;
        if (n == 0 || batch.empty() || n > std::max({opt.batch, 2u, opt.slots}) || outputs > n ||
            (batch.size() > 1 && (batch.size() != n || outputs != n)))
            throw std::logic_error("invalid target batch");
        for (auto* seq : batch)
            if (seq->pos + n / batch.size() > opt.context) throw std::logic_error("invalid target position");
        embed(target, ids, normed);
        map("hc_init", n * D, {normed, streams});
        for (U l = 0; l < layers; l++) {
            const auto w = target.layer(l);
            bool routed = routed_layer(l);
            read(w, "attn", "attn_norm", normed, n);
            if (routed) read(w, "moe", "ffn_pre_exp_norm", shortcut, n);
            if (mqa(l))
                attention(w, batch, l, n);
            else
                gdp(w, batch, l, n, verify);
            write(w, "attn", n);
            if (mixer_only(l)) continue;
            read(w, "ffn", "ffn_norm", normed, n);
            if (routed)
                moe(w, n, n == 1);
            else {
                linear(w.matrix("ffn_up", D, 12288), normed, wide, n);
                map("sqrelu", n * 12288, {wide});
                linear(w.matrix("ffn_down", 12288, D), wide, update, n);
            }
            write(w, "ffn", n);
        }
        auto hidden = batch.front()->state->hidden;
        read(target, "head", "output_norm", hidden, n);
        if (outputs) project(target, rows(hidden, n - outputs, outputs), outputs, batch);
        gpu.finish();
    }
    // Each draft row consumes (hidden[i], token[i+1]). Its attention cache
    // is independent from the target. Warm the prefix before predicting.
    void predict(Sequence& seq, std::span<const int> next, Buffer prev, bool need_logits) {
        const U n = U(next.size());
        const U pos = need_logits ? seq.pos - n : seq.pos;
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
            fill_kv(w, layers, seq.state->cache[layers], n, pos, normed);
            gpu.finish();
            return;
        }
        attention(w, std::array{&seq}, layers, n);
        norm(draft_hidden, w.floats("ffn_pre_exp_norm.weight", D), shortcut, n);
        map("sum_rows2", n * D, {draft_hidden, update, draft_hidden});
        norm(draft_hidden, w.floats("ffn_norm.weight", D), normed, n);
        moe(w, n);
        map("sum_rows2", n * D, {draft_hidden, update, draft_hidden});
        norm(rows(draft_hidden, n - 1, 1), w.floats("nextn.shared_head_norm.weight", D), normed, 1);
        project(aux, normed, 1, std::array{&seq});
        gpu.finish();
    }
    void reject(State& state) {
        auto& cache = state.cache;
        for (U i = 0; i < layers; i++)
            if (!mqa(i)) {
                std::swap(cache[i].memory, cache[i].saved_memory);
                std::swap(cache[i].history, cache[i].saved_history);
            }
        // KV entries for the rejected position are overwritten on the next step.
    }

    // Only visit live state at a completed batch boundary, after gpu.finish().
    // The recurrent layers cannot rewind by merely shortening the attention KV.
    void prefix_buffers(State& state, U kv_rows, bool speculate, auto visit) const {
        if (kv_rows) kv_buffers(state, speculate, [&](Buffer b, size_t width) { visit(b, kv_rows * width); });
        for (U i = 0; i < layers; ++i) {
            if (mqa(i)) continue;
            auto& s = state.cache[i];
            visit(s.memory, s.memory.bytes);
            visit(s.history, s.history.bytes);
        }
    }

    size_t state_bytes(State& state, U kv_rows, bool speculate) const {
        size_t bytes = 0;
        prefix_buffers(state, kv_rows, speculate, [&](Buffer, size_t size) { bytes += size; });
        return bytes;
    }

    U load_prefix(State& slot, const Prefix& prefix, U kv_rows) {
        auto* src = prefix.state.get();
        prefix_buffers(slot, kv_rows, prefix.speculate, [&](Buffer b, size_t bytes) {
            std::memcpy(gpu.host(b.slice(0, bytes)), src, bytes);
            src += bytes;
        });
        return prefix.pos;
    }

    // Only the Metal worker reads or changes bindings. The catalog lives in
    // the key itself, so evicting a checkpoint also evicts its definitions.
    void clear_catalog(const ToolScope& scope, const Sequence* replay = nullptr) {
        auto clear = [&](Prefix& p) {
            if (p.scope != scope) return;
            if (replay && p.speculate == replay->speculate && p.key == replay->prompt) return;
            p.scope.reset();
        };
        for (auto& slot : states)
            if (slot.resident) clear(*slot.resident);
        for (auto& p : prefixes) clear(p);
    }

    // Look up an optional catalog without changing a prompt that may have to wait.
    const Prefix* matching_catalog(const Sequence& seq) const {
        if (!seq.scope) return nullptr;
        const Prefix* source = nullptr;
        auto visit = [&](const Prefix& p) {
            if (p.scope != seq.scope || p.speculate != seq.speculate) return;
            if (seq.compaction ? p.extends_history(seq.prompt, seq.tools.begin) : p.key == seq.prompt)
                source = &p;
        };
        if (seq.state->resident) visit(*seq.state->resident);
        for (auto& p : prefixes) visit(p);
        if (source && seq.compaction) {
            auto [start, end] = source->tools;
            // Explicit output budgets take precedence. With the default limit
            // use the space left by the reconstructed prompt, as for explicit tools.
            const auto minimum = seq.default_compaction_limit ? (seq.speculate ? 3u : 1u) : seq.remaining;
            if (seq.prompt.size() + (end - start) + minimum > generation_limit()) return nullptr;
        }
        return source;
    }

    U restore_prefix(Sequence& seq) {
        auto& slot = *seq.state;
        if (slot.resident) {
            // For the same draft mode a resident prefix is longer than any shared one.
            if (slot.resident->matches(seq.prompt, seq.speculate))
                return load_prefix(slot, *slot.resident, 0);
            release_kv(slot);
            slot.claim.held = rounded(U(seq.prompt.size()));
        }
        auto best = prefixes.end();
        for (auto it = prefixes.begin(); it != prefixes.end(); ++it) {
            if (best != prefixes.end() && it->pos <= best->pos) continue;
            if (it->matches(seq.prompt, seq.speculate)) best = it;
        }
        if (best == prefixes.end()) return 0;
        // Leave room for the first uncached chunk before copying the checkpoint.
        if (!reserve_kv(seq, std::min(U(seq.prompt.size()), best->pos + opt.batch)))
            throw std::logic_error("missing KV reservation for checkpoint");
        prefixes.splice(prefixes.begin(), prefixes, best);
        return load_prefix(slot, *best, best->pos);
    }

    void save_prefix(const Sequence& seq) {
        auto& slot = *seq.state;
        const auto pos = seq.pos;
        const bool speculate = seq.speculate;
        const bool scoped = seq.has_catalog();
        const std::span<const int> prompt = seq.prompt;
        // Draft row pos-1 already consumed token pos. Include it in the exact match.
        auto key = scoped ? prompt : prompt.first(pos + unsigned(speculate));
        // Later prefill and decode only append KV rows. Leave large KV in place
        // and checkpoint the recurrent layers, which are overwritten every step.
        const size_t total = key.size_bytes() + state_bytes(slot, pos, speculate);
        const bool resident = total > opt.prefix_budget;
        const U kv_rows = resident ? 0 : pos;
        const size_t bytes = resident ? state_bytes(slot, 0, speculate) : total - key.size_bytes();
        while (!resident && prefix_bytes + total > opt.prefix_budget) {
            prefix_bytes -= prefixes.back().bytes;
            prefixes.pop_back();
        }
        auto state = std::make_unique_for_overwrite<std::byte[]>(bytes);
        auto* dst = state.get();
        prefix_buffers(slot, kv_rows, speculate, [&](Buffer b, size_t bytes) {
            std::memcpy(dst, gpu.host(b.slice(0, bytes)), bytes);
            dst += bytes;
        });
        Prefix prefix{pos, speculate, {key.begin(), key.end()}, std::move(state), bytes + key.size_bytes(),
                      scoped ? seq.scope : std::nullopt, seq.tools};
        // Keep one active association per window, without dropping reusable KV.
        if (scoped) clear_catalog(*seq.scope);
        if (resident) {
            slot.resident = std::move(prefix);
        } else {
            prefixes.push_front(std::move(prefix));
            prefix_bytes += total;
        }
    }

    void emit(Sequence& s, int token) {
        ++s.stats.completion_tokens;
        --s.remaining;
        if (tokenizer.is_stop(token)) {
            s.stats.stopped = true;
            s.remaining = 0;
            return;
        }
        s.current = token;
        s.send(token);
    }

    // Wait for an older prompt's imminent checkpoint instead of computing a
    // cold prefix twice. Only older requests can be dependencies.
    bool shares_prefill(const Sequence& older, const Sequence& next) const {
        if (!opt.cache || next.compaction || older.speculate != next.speculate) return false;
        const auto pos = (older.prompt.size() - 1) / opt.batch * opt.batch;
        if (!pos || older.pos >= pos || next.prompt.size() <= pos) return false;
        auto key = std::span(older.prompt).first(pos + unsigned(older.speculate));
        const auto key_bytes = older.has_catalog() ? older.prompt.size() * sizeof(int) : key.size_bytes();
        if (key_bytes + state_bytes(*older.state, U(pos), older.speculate) > opt.prefix_budget)
            return false;
        return std::equal(key.begin(), key.end(), next.prompt.begin());
    }

    void prefill(Sequence& s) {
        if (s.pos == 0) {
            const auto* source = matching_catalog(s);
            const bool restore = source && s.compaction;
            const auto [start, end] = restore ? source->tools : ToolSpan{};
            const U size = U(s.prompt.size() + end - start);
            const U remaining = std::min(s.remaining, generation_limit() - size);
            if (!claim(*s.state, size, size + remaining)) {
                s.send(-1);
                return;
            }
            if (restore) {
                s.prompt.insert(s.prompt.begin() + start, source->key.begin() + start,
                                source->key.begin() + end);
                s.tools = source->tools;
                s.remaining = remaining;
            }
            const bool bound = source != nullptr;
            s.pos = restore_prefix(s);
            s.stats.cached_tokens = int(s.pos);
            // An identical prompt can hit another thread's KV and go straight
            // to the final batch. Record this window's own association too.
            if (s.pos && !bound && s.has_catalog() && s.pos + opt.batch >= s.prompt.size())
                save_prefix(s);
        }
        const std::span<const int> prompt = s.prompt;
        const U n = std::min(opt.batch, U(prompt.size()) - s.pos);
        const bool final = s.pos + n == prompt.size();
        if (!reserve_kv(s, s.pos + n)) throw std::logic_error("missing KV reservation for prefill");
        advance(std::array{&s}, prompt.subspan(s.pos, n), unsigned(final));
        if (s.speculate && n > unsigned(final))
            predict(s, prompt.subspan(s.pos + 1, n - unsigned(final)), s.state->hidden, false);
        s.pos += n;
        s.stats.prompt_tokens = int(s.pos);
        if (final) {
            s.first = Clock::now();
            s.last = n - 1;
            emit(s, winner());
        } else {
            // Replay the final batch for fresh logits and the same batch shapes as a cold run.
            if (opt.cache && prompt.size() - s.pos <= opt.batch) save_prefix(s);
            s.send(-1);
        }
    }

    void speculate(Sequence& s) {
        int pair[2] = {s.previous, s.current};
        U count = s.previous < 0 ? 1 : 2;
        predict(s, {pair + 2 - count, count}, rows(s.state->hidden, s.last + 1 - count, count), true);
        int proposed = winner();
        int verify[2] = {s.current, proposed};
        advance(std::array{&s}, verify, 2);
        ++s.tested;
        ++s.pos;
        if (proposed != winner(0)) {
            reject(*s.state);
            s.previous = -1;
            s.last = 0;
            emit(s, winner(0));
        } else {
            ++s.accepted;
            ++s.pos;
            s.previous = proposed;
            s.last = 1;
            emit(s, proposed);
            if (s.remaining) emit(s, winner(1));
        }
    }

    void decode(Batch batch) {
        auto& first = *batch.front();
        if (batch.size() == 1 && first.speculate && first.remaining >= 2) {
            speculate(first);
            return;
        }
        const U n = U(batch.size());
        int ids[max_slots];
        for (U i = 0; i < n; ++i)
            ids[i] = batch[i]->current;
        advance(batch, {ids, n}, n);
        for (U i = 0; i < n; ++i) {
            auto& s = *batch[i];
            // A shared step advances only the target. Discard the draft before
            // any target-only growth. A final single step leaves its prefix valid.
            if (s.speculate && s.remaining > 1) {
                s.state->resident.reset();
                kv_layer(s.state->cache[layers], [&](Buffer& b, size_t) { gpu.resize(b, 0); });
            }
            s.speculate = false;
            s.batched_steps += n > 1;
            s.peak_batch = std::max(s.peak_batch, n);
            ++s.pos;
            try {
                emit(s, winner(i));
            } catch (...) {
                // A non-finite output row only invalidates its own generation.
                s.finish(std::current_exception());
            }
        }
    }

    void report(const Sequence& s) {
        const auto& stats = s.stats;
        if (s.pos < s.prompt.size()) {
            std::cerr << "cancelled prefill=" << s.pos << "/" << s.prompt.size() << '\n';
            return;
        }
        const double prefill = std::chrono::duration<double>(s.first - s.begin).count();
        const double elapsed = std::chrono::duration<double>(Clock::now() - s.first).count();
        std::cerr << "prompt=" << stats.prompt_tokens << " cached=" << stats.cached_tokens
                  << " prefill_s=" << prefill << " generated=" << stats.completion_tokens
                  << " decode_s=" << elapsed;
        if (prefill > 0)
            std::cerr << " prefill_tps=" << (stats.prompt_tokens - stats.cached_tokens) / prefill;
        // The last prompt row already produced the first completion token.
        if (stats.completion_tokens > 1 && elapsed > 0)
            std::cerr << " decode_tps=" << (stats.completion_tokens - 1) / elapsed;
        if (s.tested) std::cerr << " accepted=" << s.accepted << "/" << s.tested;
        std::cerr << " batched_steps=" << s.batched_steps << " peak_batch=" << s.peak_batch
                  << " kv_capacity=" << s.state->capacity << '\n';
    }

    void schedule() {
        std::vector<State*> free;
        for (auto& state : std::span(states).first(opt.slots))
            free.push_back(&state);
        std::vector<std::shared_ptr<Sequence>> active;
        active.reserve(opt.slots);
        while (true) {
            {
                std::unique_lock lock(mutex);
                changed.wait(lock, [&] { return shutdown || !active.empty() || !pending.empty(); });
                if (shutdown) return;
                while (!pending.empty() && !free.empty()) {
                    // Revoke old bindings before this turn can wait for shared
                    // prefill. A later compaction can bypass that wait.
                    const auto& next = *pending.front();
                    if (next.scope && !next.compaction) {
                        clear_catalog(*next.scope, &next);
                        // Older prefills may still save KV, but cannot rebind it.
                        for (auto& older : active)
                            if (older->scope == next.scope) older->scope.reset();
                    }
                    active.push_back(std::move(pending.front()));
                    pending.pop_front();
                    active.back()->state = free.back();
                    free.pop_back();
                }
            }

            // Admit new work every iteration. Bound prefill work per sequence
            // so an arriving long prompt cannot monopolize the Metal stream.
            Sequence* ready[max_slots];
            auto* end = ready;
            for (auto it = active.begin(); it != active.end(); ++it) {
                auto& s = **it;
                if (s.cancelled) continue;
                if (!s.pos && std::any_of(active.begin(), it,
                                          [&](const auto& prev) { return shares_prefill(*prev, s); })) {
                    s.send(-1);
                    continue;
                }
                try {
                    if (s.pos < s.prompt.size()) prefill(s);
                    if (s.remaining && s.current >= 0) {
                        if (!reserve_kv(s, s.pos + (s.speculate && s.remaining >= 2 ? 2 : 1))) {
                            // Wait with KV intact. Another sequence can finish and release its claim.
                            s.send(-1);
                            continue;
                        }
                        *end++ = &s;
                    }
                } catch (...) {
                    gpu.discard();
                    s.finish(std::current_exception());
                }
            }
            // A row can cancel while a peer prefills. Avoid a shared step that
            // would discard the surviving sequence's draft unnecessarily.
            end = std::remove_if(ready, end, [](Sequence* s) { return s->cancelled.load(); });
            Batch batch(ready, end);
            if (!batch.empty()) {
                try {
                    decode(batch);
                } catch (...) {
                    gpu.discard();
                    for (auto* s : batch)
                        s->finish(std::current_exception());
                }
            }
            std::erase_if(active, [&](const auto& job) {
                if (!job->done && job->remaining && !job->cancelled) return false;
                free.push_back(job->state);
                job->state->claim = {};
                if (!job->done) {
                    report(*job);
                    job->finish();
                }
                // Only the last slot returned to an idle worker can stay warm.
                // It is also the first slot assigned to the next request.
                if (!job->state->resident || free.size() != opt.slots || job->error || job->cancelled)
                    release_kv(*job->state);
                return true;
            });
            if (active.empty() && index_stride) {
                gpu.resize(index_scores, 0);
                index_stride = 0;
            }
        }
    }

    Stats generate(const Request& r, const Sink& sink) {
        auto s = std::make_shared<Sequence>();
        s->prompt = tokenizer.chat(r, &s->tools);
        if (opt.cache) s->scope = r.tool_scope;
        s->compaction = r.compaction && r.tools_json.empty();
        s->default_compaction_limit = r.default_compaction_limit;
        if (s->prompt.empty() || s->prompt.size() >= opt.context)
            throw ContextWindowExceeded("prompt exceeds context");
        if (s->prompt.size() >= kv_limit)
            throw ContextWindowExceeded("Prompt leaves no output space. KV capacity under the 56 GiB "
                                        "engine budget is " + std::to_string(kv_limit) +
                                        " total tokens. Shorten the history.");
        if (r.max_tokens <= 0 || U(r.max_tokens) > max_output_tokens ||
            !(r.temperature >= 0 && r.temperature <= 2) || !(r.min_p >= 0 && r.min_p <= 1))
            throw std::invalid_argument("invalid sampling parameters");
        s->temperature = r.temperature;
        // p(token) >= min_p * p(best) in logit space, without a softmax.
        s->min_p_offset = r.min_p > 0 ? float(r.temperature * std::log(r.min_p))
                                      : -std::numeric_limits<float>::infinity();
        s->tools_enabled = !r.tools_json.empty() && !r.disable_tools && !r.compaction;
        s->remaining = std::min(U(r.max_tokens), generation_limit() - U(s->prompt.size()));
        s->speculate = draft && r.temperature == 0 && s->remaining >= 3;
        {
            std::lock_guard lock(mutex);
            pending.push_back(s);
        }
        changed.notify_one();

        bool thinking = false, leading = true;
        std::string hidden;
        int reasoning = 0;
        auto deliver = [&](int token) {
            if (token < 0) return sink({});
            if (token == 34) {
                thinking = true;
                return sink({});
            }
            if (token == 35) {
                if (thinking && leading && sink.reasoning && !hidden.empty() && !sink.reasoning(hidden))
                    return false;
                leading = thinking = false;
                return sink({});
            }
            if (thinking) {
                ++reasoning;
                if (leading && sink.reasoning) hidden += tokenizer.piece(token);
                return sink({});
            }
            leading = false;
            if (sink.marker) {
                if (auto marker = tokenizer.tool_marker(token)) return sink.marker(*marker);
            }
            return sink(tokenizer.piece(token));
        };

        try {
            while (true) {
                std::unique_lock lock(s->mutex);
                s->changed.wait(lock, [&] { return s->done || !s->output.empty(); });
                if (s->output.empty()) {
                    if (s->error) std::rethrow_exception(s->error);
                    auto stats = s->stats;
                    stats.reasoning_tokens = reasoning;
                    return stats;
                }
                auto [token, stats] = s->output.front();
                s->output.pop_front();
                lock.unlock();
                if (!deliver(token)) {
                    s->cancelled = true;
                    stats.reasoning_tokens = reasoning;
                    return stats;
                }
            }
        } catch (...) {
            s->cancelled = true;
            throw;
        }
    }
};

Nano::Nano(const Options& o) : impl(std::make_unique<Impl>(o)) {
}
Nano::~Nano() = default;
unsigned Nano::context_limit() const {
    return impl->opt.context;
}
Stats Nano::generate(const Request& r, const Sink& sink) {
    return impl->generate(r, sink);
}
} // namespace dotori
