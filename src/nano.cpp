#include "dotori/nano.hpp"
#include "dotori/gguf.hpp"
#include "dotori/gpu.hpp"
#include "dotori/linear.hpp"
#include "dotori/tokenizer.hpp"
#include "kv_pool.hpp"
#include "shaders.hpp"
#include "verification.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iostream>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace dotori {
namespace {
using U = uint32_t;
using Clock = std::chrono::steady_clock;
constexpr U max_slots = 3;
constexpr U max_drafts = 3;
constexpr auto draft_filename = "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf";
constexpr U checkpoint_interval = 16384;
constexpr U checkpoint_step = 32;
constexpr size_t memory_budget = 56ull << 30;
constexpr size_t host_reserve = 1ull << 30;
constexpr U D = 3072, vocab = 262144, layers = 40, routes = 10, banks = 512;
constexpr U compact_min_rows = 128;
constexpr U group_size = 256, state_size = 24 * 64 * 128, conv_size = 3 * 16896;
constexpr U div_up(U a, U b) {
    return (a + b - 1) / b;
}
constexpr U tile_cap(U n, U width = 16) {
    return std::min(routes * n, banks + div_up(routes * n, width));
}
constexpr bool routed_iq(U type) {
    return type == 16 || type == 18 || type == 21 || type == 22;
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
    U pos = 0;
    bool speculate = false;
    // Full attention pages are shared. Checkpoint data starts with the
    // token key in the first snapshot page, followed by the recurrent state.
    std::vector<U> pages, snapshot;
    std::span<const int> key;
    std::optional<ToolScope> scope;
    ToolSpan tools;

    bool identical(std::span<const int> prompt) const { return std::ranges::equal(key, prompt); }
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
    Buffer table;
    uint64_t* addresses = nullptr;
    U page_layer = 0;
    Buffer memory, history;
};
struct Rollback {
    std::array<Buffer, max_drafts> memory, history;
};
struct State {
    LayerState cache[layers + 1];
    Buffer hidden, draft_ranks;
    std::vector<U> pages;
    U held = 0, limit = 0;
    // A partially filled last page will be copied before either child
    // appends. Charge it as private even while both tables still alias it.
    KvClaim claim(U pos) const {
        return {held, limit, std::span(pages).first(std::min(U(pages.size()), pos / KvPool::tokens))};
    }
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
    U pos = 0, remaining, accepted = 0, tested = 0, proposals = 0, verified_steps = 0, verified_tokens = 0;
    U batched_steps = 0;
    U bypasses = 0, copies = 0, branch = 0;
    bool blocked = false;
    double queue_s = 0;
    std::vector<int> decoded;
    int current = -1;
    // Rebuild the draft's speculative rows using the verified target hidden states.
    std::array<int, max_drafts + 1> feedback;
    U feedback_rows = 0, hidden_row = 0;
    bool speculate = false;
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
        // A queued heartbeat already allows the caller to detect a disconnect.
        // Preserve distinct prefill progress and every generated token.
        if (token < 0 && !output.empty() && output.back().token < 0 &&
            output.back().stats.prompt_tokens == stats.prompt_tokens)
            return;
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

// Check the entire draft graph before the server can report readiness.
// GGUF already checks every matrix's packed format and byte range. All
// normalization vectors and biases must additionally be stored as FP32.
void check_draft_weights(const Weights& aux) {
    aux.matrix("token_embd", D, vocab);
    aux.matrix("output", D, vocab);
    const auto w = aux.layer(layers);
    for (auto name : {"nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight",
                      "attn_norm.weight", "ffn_pre_exp_norm.weight", "ffn_norm.weight"})
        w.floats(name, D);
    w.matrix("nextn.eh_proj", 2 * D, D);
    w.matrix("attn_q", D, 4096);
    w.matrix("attn_k", D, 256);
    w.matrix("attn_v", D, 256);
    w.matrix("attn_output", 4096, D);
    w.matrix("indexer.attn_k", D, 128);
    w.floats("indexer.k_norm.weight", 128);
    w.floats("indexer.k_norm.bias", 128);
    w.floats("indexer.q_norm.weight", D);
    w.floats("indexer.q_norm.bias", D);
    w.matrix("indexer.attn_q_b", D, 512);
    w.matrix("indexer.proj", D, 4);
    w.matrix("ffn_gate_inp", D, banks);
    w.floats("exp_probs_b.bias", banks);
    w.matrix("ffn_latent_down", D, 768);
    w.matrix("ffn_up_exps", 768, 4096, banks);
    w.matrix("ffn_down_exps", 4096, 768, banks);
    w.floats("ffn_routed_norm.weight", 768);
    w.matrix("ffn_latent_up", 768, D);
    w.matrix("ffn_up_shexp", D, 4096);
    w.matrix("ffn_down_shexp", 4096, D);
}

struct AutoDraftError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
} // namespace

struct Nano::Impl {
    Options opt;
    GGUF file;
    std::unique_ptr<GGUF> draft;
    Tokenizer tokenizer;
    GPU gpu;
    bool compact_experts = false;
    KvPool pool{gpu};
    Weights target;
    std::unique_ptr<Weights> auxiliary;
    std::array<Matrix, layers> decode_routers{};
    std::array<State, max_slots> states;
    // Only one sequence verifies at a time. Swapping a saved buffer into
    // that sequence leaves its old buffer available for the next verification.
    std::array<Rollback, layers> rollback;
    // Keep submissions from one tool window ordered through tokenization.
    std::array<std::mutex, 32> scope_locks;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::shared_ptr<Sequence>> pending;
    std::vector<std::shared_ptr<Sequence>> active;
    bool shutdown = false;
    std::thread worker;
    std::list<Prefix> prefixes;
    U evictions = 0;
    Buffer tokens, streams, normed, shortcut, update, q, k, v, gate, alpha, beta, conv, attn;
    Buffer shared, wide, latent, router, id, probs, up, down, merged, grouped;
    Buffer index_q, index_gate, index_norm, index_scores, selected, decode_scores;
    U index_stride = 0;
    U kv_limit = 0;
    Buffer logits, blocks, winners, draft_hidden, draft_next, draft_ids;
    U verify_rows = 1;
    std::mt19937 rng{std::random_device{}()};

    explicit Impl(const Options& o)
        : opt(o), file(o.model), tokenizer(file), gpu(shaders(o.kernels)), target{file, {}, {}} {
        if (!opt.batch || opt.batch > 49152 || opt.context < 2 || opt.context > max_context_tokens)
            throw std::invalid_argument("context must be 2..1048576 and batch 1..49152");
        if (!o.slots || o.slots > max_slots) throw std::invalid_argument("slots must be 1..3");
        if (o.mtp_tokens > max_drafts || (!o.mtp_tokens && !o.mtp.empty()))
            throw std::invalid_argument("invalid MTP depth or conflicting draft options");
        if (o.seed) rng.seed(*o.seed);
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
        if (opt.mtp_tokens && opt.mtp.empty()) {
            auto path = std::filesystem::path(opt.model).parent_path() / draft_filename;
            std::error_code error;
            if (std::filesystem::is_regular_file(path, error)) opt.mtp = path.string();
            if (error && error != std::errc::no_such_file_or_directory)
                std::cerr << "Warning: cannot inspect " << path << ": " << error.message() << '\n';
        }
        try {
            initialize_buffers();
        } catch (const std::exception& e) {
            if (!o.mtp.empty() || opt.mtp.empty()) throw;
            throw AutoDraftError(opt.mtp + ": " + e.what());
        }
        std::cerr << "Metal: " << gpu.name() << " | " << file.tensors().size() << " tensors | context "
                  << opt.context << " | batch " << opt.batch << " | slots " << opt.slots << " | MTP "
                  << (draft ? "draft_tokens=" + std::to_string(opt.mtp_tokens) + " | " + opt.mtp : "off")
                  << "\n";
        worker = std::thread([this] { schedule(); });
    }
    void initialize_buffers() {
        if (!opt.mtp.empty()) {
            draft = std::make_unique<GGUF>(opt.mtp);
            check_metadata(*draft, true, opt.context);
            if (draft->size() >= memory_budget - file.size())
                throw std::invalid_argument("model and draft exceed 56 GiB budget");
            auxiliary =
                std::make_unique<Weights>(Weights{*draft, gpu.bind(draft->base(), draft->size()), {}});
            check_draft_weights(*auxiliary);
            verify_rows = opt.mtp_tokens + 1;
            draft_next = floats(D);
            draft_ids = gpu.allocate(verify_rows * sizeof(U));
        }
        const U outputs = std::max(opt.slots, verify_rows);
        const U b = std::max(opt.batch, outputs);
        for (U i = 0; i < layers; ++i) {
            if (mqa(i)) continue;
            for (U j = 0; j + 1 < verify_rows; ++j) {
                rollback[i].memory[j] = floats(state_size);
                rollback[i].history[j] = floats(conv_size);
            }
        }
        for (auto& state : std::span(states).first(opt.slots)) {
            if (draft) state.hidden = floats(b * D);
            if (draft && auxiliary->matrix("output", D, vocab).type == 8)
                state.draft_ranks = floats(verify_rows * vocab);
            U page_layer = 0;
            state.pages.reserve(div_up(opt.context, KvPool::tokens));
            for (U i = 0; i < layers + unsigned(bool(draft)); i++) {
                if (mqa(i)) {
                    auto& layer = state.cache[i];
                    layer.page_layer = page_layer++;
                    layer.table = gpu.allocate(div_up(opt.context, KvPool::tokens) * sizeof(uint64_t));
                    layer.addresses = static_cast<uint64_t*>(gpu.host(layer.table));
                    continue;
                }
                auto& s = state.cache[i];
                s.memory = floats(state_size);
                s.history = floats(conv_size);
            }
        }
        tokens = floats(b);
        streams = floats(3 * b * D);
        normed = floats(b * D);
        shortcut = floats(b * D);
        update = floats(b * D);
        // The mixer finishes before the routed up projection starts. Give
        // concurrent mixer outputs disjoint views of the same workspace.
        up = floats(size_t(b) * routes * 4096);
        auto take = [b](Buffer& space, U width) {
            const size_t bytes = sizeof(float) * b * width;
            auto view = space.slice(0, bytes);
            space = space.slice(bytes, space.bytes - bytes);
            return view;
        };
        auto mixer = up;
        q = take(mixer, 4096);
        k = take(mixer, 9216);
        v = take(mixer, 4608);
        gate = take(mixer, 1536);
        alpha = take(mixer, 24);
        beta = take(mixer, 72);
        conv = take(mixer, 16896);
        attn = take(mixer, 4096);
        // Attention and recurrent layers are mutually exclusive.
        auto index = conv;
        index_q = take(index, 512);
        index_gate = take(index, 4);
        index_norm = take(index, D);
        selected = take(index, 2048);
        if (draft) draft_hidden = floats(b * D);
        shared = floats(b * D);
        wide = floats(b * 12288);
        // Only dense FFNs use all 12288 columns. The shared expert uses
        // 4096, leaving a disjoint tail for the parallel routed projection.
        down = wide.slice(4ull * b * 4096, 4ull * b * routes * 768);
        latent = floats(b * 768);
        router = floats(b * banks);
        id = floats(b * routes);
        probs = floats(b * routes);
        merged = floats(b * 768);
        grouped = floats(1 + std::max(18 * tile_cap(b), 34 * tile_cap(b, 32)));
        compact_experts = opt.batch >= compact_min_rows && register_experts(gpu, grouped);
        decode_scores = floats(verify_rows * 16 * 2048);
        logits = floats(vocab * outputs);
        blocks = floats(1024 * outputs);
        winners = floats(outputs);
        configure_memory();
    }
    ~Impl() {
        {
            std::lock_guard lock(mutex);
            shutdown = true;
        }
        changed.notify_one();
        worker.join();
    }
    Buffer floats(size_t n) {
        const size_t bytes = n * sizeof(float);
        if (gpu.buffer_bytes() + GPU::allocation_size(bytes) + host_reserve > memory_budget)
            throw std::invalid_argument("fixed allocations exceed 56 GiB budget");
        return gpu.allocate(bytes);
    }
    static U snapshot_pages(U key_size, size_t page_bytes) {
        constexpr size_t recurrent_bytes = 32ull * (state_size + conv_size) * sizeof(float);
        return U((recurrent_bytes + key_size * sizeof(int) + page_bytes - 1) / page_bytes);
    }
    void configure_memory() {
        // The model, tables, chunk-sized activations and live recurrent buffers
        // are already allocated. Snapshots compete directly with KV for pages.
        const auto fixed = std::max(gpu.buffer_bytes(), gpu.allocated_bytes());
        const U attention_layers = draft ? 9 : 8;
        const size_t bytes = KvPool::layer_bytes * attention_layers;
        // Prefill selects on chip. Only one sequence's decode or verification
        // rows need global scores. Allow both allocations during a resize.
        auto scratch = [&](U pages) -> size_t {
            const U tokens = std::min(pages, pages_for(opt.context)) * KvPool::tokens;
            if (tokens <= 2048) return 0;
            return 2 * GPU::allocation_size(tokens * sizeof(float) * verify_rows);
        };
        if (fixed + host_reserve >= memory_budget)
            throw std::invalid_argument("fixed allocations exceed 56 GiB budget");
        const auto available = memory_budget - fixed - host_reserve;
        U pages = std::min<U>(max_kv_pages, available / bytes);
        if (opt.kv_pages) pages = std::min(opt.kv_pages, pages);
        while (pages && pages * bytes + scratch(pages) > available)
            --pages;
        if (!pages) throw std::invalid_argument("no KV space in 56 GiB budget");
        // Allocation can succeed even when Metal cannot submit the first
        // decode after a full chunk. Leave room for command submission:
        // 324 MiB free in the recommended working set stalled on M5 Max.
        constexpr size_t submission_reserve = 512ull << 20;
        const U rows = std::min(opt.batch, opt.context);
        const U chunk = pages_for(rows);
        const U checkpoint = opt.cache ? checkpoint_span(rows - 1) : 0;
        // A scoped checkpoint can key on the entire prompt. Only live KV
        // pages need index score scratch.
        const U resident = KvPool::prefill_resident(chunk, checkpoint, snapshot_pages(rows, bytes), pages);
        const size_t recommended = gpu.recommended_working_set();
        const size_t required = fixed + resident * bytes + scratch(std::min(chunk, pages));
        if (recommended && required + submission_reserve > recommended)
            throw std::invalid_argument("prefill chunk leaves too little space in Metal's recommended "
                                        "working set, lower --batch");
        pool.configure(pages, attention_layers);
        kv_limit = pages * KvPool::tokens;
        std::cerr << "Memory: budget=" << memory_budget << " fixed=" << fixed
                  << " host_reserve=" << host_reserve << " recommended_working_set=" << recommended
                  << " index_scratch=" << scratch(pages) << " kv_bytes=" << pages * bytes
                  << " kv_pages=" << pages << " kv_positions=" << kv_limit << '\n';
    }
    U generation_limit() const { return std::min(opt.context, kv_limit); }

    static U pages_for(U rows) { return div_up(rows, KvPool::tokens); }
    void map_page(State& state, U logical, U id) {
        for (U i = 0; i < layers + unsigned(bool(draft)); ++i) {
            if (!mqa(i)) continue;
            auto& layer = state.cache[i];
            layer.addresses[logical] = pool.address(id) + layer.page_layer * KvPool::layer_bytes;
        }
    }
    void release_kv(State& state) {
        for (U id : state.pages)
            pool.release(id, true);
        state.pages.clear();
        state.held = state.limit = 0;
    }
    void drop(Prefix& p) {
        for (U id : p.pages)
            pool.release(id, false);
        for (U id : p.snapshot)
            pool.release(id, false);
    }
    void evict() {
        drop(prefixes.back());
        prefixes.pop_back();
        ++evictions;
    }
    template <typename Allocate> auto allocate_live(Allocate allocate) {
        try {
            return allocate();
        } catch (const std::runtime_error&) {
            // A real allocation can fail below the process budget. Release
            // optional state, then retry once without dropping a live page.
            while (!prefixes.empty())
                evict();
            pool.trim();
            return allocate();
        }
    }
    U allocate_page() {
        while (!pool.free_pages() && !prefixes.empty())
            evict();
        if (!pool.free_pages()) throw std::logic_error("missing reserved KV page");
        return allocate_live([&] { return pool.take(true); });
    }
    bool fits(const Sequence* replace, KvClaim candidate, unsigned* extra = nullptr) const {
        std::array<KvClaim, max_slots> claims{};
        U i = 0;
        for (const auto& seq : active)
            if (seq.get() != replace) claims[i++] = seq->state->claim(seq->pos);
        claims.back() = candidate;
        return can_finish(claims, pool.capacity(), extra);
    }
    bool reserve_kv(Sequence& seq, U needed) {
        auto& slot = *seq.state;
        const U count = pages_for(needed);
        if (count > slot.held) {
            auto next = slot.claim(seq.pos);
            next.held = count;
            if (count > slot.limit) throw std::logic_error("invalid KV reservation");
            if (!fits(&seq, next)) return false;
            slot.held = count;
        }
        // No command buffer is in flight. Copy a shared tail before writing
        // through it, or recover exclusive ownership by evicting its snapshot.
        if (seq.pos % KvPool::tokens) {
            auto& id = slot.pages[seq.pos / KvPool::tokens];
            while (pool.shared(id) && !pool.free_pages() && !prefixes.empty())
                evict();
            if (pool.shared(id)) {
                const U copy = allocate_page();
                std::memcpy(pool.data(copy), pool.data(id), pool.page_bytes());
                pool.release(id, true);
                id = copy;
                map_page(slot, seq.pos / KvPool::tokens, id);
                ++seq.copies;
            }
        }
        while (slot.pages.size() < count) {
            U id = allocate_page();
            map_page(slot, U(slot.pages.size()), id);
            slot.pages.push_back(id);
        }
        pool.bind();
        const U capacity = U(slot.pages.size()) * KvPool::tokens;
        if (capacity > 2048 && capacity > index_stride) {
            allocate_live([&] { gpu.resize(index_scores, sizeof(float) * capacity * verify_rows); });
            index_stride = capacity;
        }
        return true;
    }
    static Buffer rows(Buffer b, U start, U count, U width = D) {
        return b.slice(4ull * start * width, 4ull * count * width);
    }
    void map(const char* op, U count, std::initializer_list<Arg> args) {
        if (count % group_size) throw std::logic_error("unaligned element count");
        gpu.launch(op, {count / group_size}, group_size, args);
    }
    Buffer upload(std::span<const int> input) {
        auto ids = tokens.slice(0, input.size_bytes());
        std::memcpy(gpu.host(ids), input.data(), input.size_bytes());
        return ids;
    }
    void embed(const Weights& weights, Buffer ids, Buffer dest) {
        U n = U(ids.bytes / sizeof(U));
        auto m = weights.matrix("token_embd", D, vocab);
        gpu.launch("dotori_embed", {div_up(D, 1024), n}, 128, {m.data, ids, dest, Arg(D, vocab, n, m.type)});
    }
    void linear(Matrix w, Buffer x, Buffer y, U n, bool per_expert = false, bool paired = false) {
        U r = w.n_experts ? routes : 0;
        if (x.bytes < 4ull * w.cols * n * (per_expert ? routes : 1) ||
            y.bytes < 4ull * w.rows * n * std::max(1u, r))
            throw std::logic_error("projection scratch buffer too small");
        Arg p(w.cols, w.rows, n, w.type), e(r, per_expert);
        if (n < (r ? 32u : 8u)) {
            auto dispatch = vector_projection(w.cols, w.rows, n, w.type, r);
            gpu.launch(dispatch.kernel, dispatch.groups, 128, {w.data, x, y, p, id, e});
        } else if (paired && compact_experts) {
            if (!per_expert) gpu.launch("dotori_group_compact", {1}, 128, {id, id, id, p, id, e, grouped});
            gpu.launch(per_expert ? "dotori_register_down" : "dotori_register_up",
                       {w.rows / 64, tile_cap(n, 32)}, 128, {w.data, x, y, p, id, e, grouped});
        } else if (r) {
            const U width = paired ? 32 : 16;
            if (!per_expert)
                gpu.launch(paired ? "dotori_group_routes32" : "dotori_group_routes", {1}, 128,
                           {id, id, id, p, id, e, grouped});
            gpu.launch(paired ? "dotori_expert_pair" : "dotori_gemm_routed",
                       {div_up(w.rows, width * 2), tile_cap(n, width)}, 128,
                       {w.data, x, y, p, id, e, grouped});
        } else {
            gpu.launch("dotori_gemm", {div_up(w.rows, 32), div_up(n, 32)}, 128, {w.data, x, y, p, id, e});
        }
    }
    // The unpack and matmul depend on each other. At packed_min_rows and
    // above, use a serial encoder and scratch that is idle for both operations.
    void dense(Matrix w, Buffer x, Buffer y, U n, Buffer scratch) {
        if (!packed_projection(gpu, w.data, x, y, scratch, w.cols, w.rows, n, w.type)) linear(w, x, y, n);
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
    // Carry a residual write directly into the next normalized input(s).
    // The optional MoE shortcut is a read before the next attention update.
    void transition(const Weights& w, const std::string& name, const Weights& next, const std::string& input,
                    const std::string& scale, Buffer dest, U n, bool dual = false) {
        auto mix = w.floats("hc_" + name + "_mix.weight", 3, 3);
        auto gain = w.floats("hc_" + name + "_write.weight", 3);
        if (n < 8) {
            map("hc_write", n * D, {streams, mix, gain, update});
            read(next, input, scale, dest, n);
            if (dual) read(next, "moe", "ffn_pre_exp_norm", shortcut, n);
            return;
        }
        auto weights = next.floats("hc_" + input + "_read.weight", 3);
        auto norm = next.floats(scale + ".weight", D);
        gpu.launch("hc_transition", {n}, 256,
                   {streams, mix, gain, update, weights, norm, dest,
                    dual ? next.floats("hc_moe_read.weight", 3) : weights,
                    dual ? next.floats("ffn_pre_exp_norm.weight", D) : norm, shortcut, U(dual)});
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
        if (n > max_drafts + 1 || !jobs[0].rows) {
            // At prefill sizes each large GEMM fills the GPU by itself.
            // Convolution and indexer scratch are idle until the mixer returns.
            return gpu.parallel(n >= 8 && n < packed_min_rows, [&] {
                for (const auto& j : jobs)
                    if (j.rows) dense({j.weights, D, j.rows, j.type, 0}, input, j.output, n, conv);
            });
        }
        // Both projections read the pre-mixer shortcut. The shared expert
        // needs the updated residual stream and stays in moe().
        if (routed_layer(layer)) {
            jobs[6] = decode_routers[layer].mixer(router);
            jobs[7] = w.matrix("ffn_latent_down", D, 768).mixer(latent);
        }
        mixer_projections(gpu, input, shortcut, jobs, n);
    }
    void gdp(const Weights& w, Batch batch, U layer, U n, bool checkpoint) {
        mixer(w, layer, normed, n,
              {w.matrix("attn_q", D, 3072).mixer(q), w.matrix("attn_k", D, 9216).mixer(k),
               w.matrix("attn_v", D, 4608).mixer(v), w.matrix("attn_gate", D, 1536).mixer(gate),
               w.matrix("ssm_alpha", D, 24).mixer(alpha), w.matrix("ssm_beta", D, 72).mixer(beta)});
        auto filter = w.floats("ssm_conv1d.weight", 4, 16896);
        // Metal requires a binding even for unused rollback depths.
        auto save = [](Buffer b, Buffer live) { return b.bytes ? b : live; };
        const auto& saved = rollback[layer];
        segments(batch, layer, n, [&](LayerState& s, U pos, U row, U count) {
            constexpr U tile = 128;
            gpu.launch("causal_conv", {16896 / group_size, div_up(count, tile)}, group_size,
                       {rows(q, row, count, 3072), rows(k, row, count, 9216), rows(v, row, count, 4608),
                        filter, s.history, rows(conv, row, count, 16896), Arg(count, pos, checkpoint, tile),
                        save(saved.history[0], s.history), save(saved.history[1], s.history),
                        save(saved.history[2], s.history)});
        });
        auto a = w.floats("ssm_a.weight", 24), dt = w.floats("ssm_dt.bias", 24);
        map("head_l2", n * 96 * 32, {conv, alpha, beta, a, dt});
        segments(batch, layer, n, [&](LayerState& s, U pos, U row, U count) {
            if (!checkpoint && count >= 32) {
                // Pipeline independent eight-token solves with the previous
                // run's scan. The transforms use 2328 of wide's 12288 floats
                // per token, dead until the output projection.
                constexpr U run = 128;
                const U full = count / 8 * 8;
                for (U first = 0; first < full + run; first += run) {
                    const U begin = first ? first - run : 0, end = std::min(first, full);
                    const U scans = first ? 8 : 0, solves = std::min(full - end, run) / 8;
                    gpu.launch("delta_block", {scans + solves, 24}, 128,
                               {rows(conv, row, full, 16896), rows(alpha, row, full, 24),
                                rows(beta, row, full, 72), wide, s.memory, rows(gate, row, full, 1536),
                                rows(attn, row, full, 1536), Arg(begin, end, pos + begin, scans)});
                }
                if (full == count) return;
                row += full;
                pos += full;
                count -= full;
            }
            map("delta_product", 24 * 64 * 32,
                {rows(conv, row, count, 16896), rows(alpha, row, count, 24), rows(beta, row, count, 72),
                 s.memory, rows(gate, row, count, 1536), rows(attn, row, count, 1536),
                 Arg(count, pos, checkpoint, 0), save(saved.memory[0], s.memory),
                 save(saved.memory[1], s.memory), save(saved.memory[2], s.memory)});
        });
        map("gdp_rms", n * 24 * 32, {attn, w.floats("ssm_norm.weight", 1536)});
        dense(w.matrix("attn_output", 1536, D), attn, update, n, wide);
    }

    void fill_kv(const Weights& w, U layer, State& slot, U n, U pos, Buffer input, Buffer query = {}) {
        auto& s = slot.cache[layer];
        // Most projections write straight into one page. Only a chunk or
        // speculative pair that straddles a page needs a scatter dispatch.
        U offset = pos % KvPool::tokens;
        bool split = offset + n > KvPool::tokens;
        auto page = pool.layer(slot.pages[pos / KvPool::tokens], s.page_layer);
        auto keys = split ? rows(v, 0, n, 256) : rows(page, offset, n, 256);
        auto values = split ? rows(v, n, n, 256) : rows(page, KvPool::tokens + offset, n, 256);
        mixer(w, layer, input, n,
              {query.bytes ? w.matrix("attn_q", D, 4096).mixer(query) : MixerProjection{},
               w.matrix("attn_k", D, 256).mixer(keys), w.matrix("attn_v", D, 256).mixer(values),
               opt.context > 2048 ? w.matrix("indexer.attn_k", D, 128).mixer(k) : MixerProjection{}});
        if (opt.context > 2048) {
            auto index = split ? index_norm : rows(page, 4 * KvPool::tokens + offset, n, 128);
            norm(k, w.floats("indexer.k_norm.weight", 128), index, n, 128,
                 w.floats("indexer.k_norm.bias", 128));
        }
        if (split) gpu.launch("store_kv", {n}, 256, {keys, values, index_norm, s.table, pos});
    }

    void prepare_attention(const Weights& w, U layer, State& slot, U pos, U row, U n, Buffer query = {}) {
        auto& s = slot.cache[layer];
        auto input = rows(normed, row, n);
        fill_kv(w, layer, slot, n, pos, input, query);
        if (pos + n > 2048) {
            norm(input, w.floats("indexer.q_norm.weight", D), index_norm, n, D,
                 w.floats("indexer.q_norm.bias", D));
            gpu.parallel(n >= 8, [&] {
                linear(w.matrix("indexer.attn_q_b", D, 512), index_norm, index_q, n);
                linear(w.matrix("indexer.proj", D, 4), input, index_gate, n);
            });
            auto out = rows(selected, row, n, 2048);
            // Reuse the entire FFN workspace, including the idle down view.
            // A stripe of 16 queries is the minimum for matrix scoring.
            U stride = div_up(pos + n, 32) * 32;
            U stripe = U(wide.bytes / sizeof(float) / stride) / 16 * 16;
            if (n >= 64 && stripe) {
                for (U start = 0; start < n; start += stripe) {
                    U count = std::min(n - start, stripe);
                    U base = pos + start;
                    if (base + count <= 2048) continue;
                    gpu.launch("index_tiles", {div_up(base + count, 128), div_up(count, 16)}, 128,
                               {rows(index_q, start, count, 512), s.table, rows(index_gate, start, count, 4),
                                wide, Arg(base, stride, count, 0)});
                    gpu.launch(base + count > 6144 ? "shortlist_keys" : "select_keys", {count}, 256,
                               {wide, rows(out, start, count, 2048), Arg(base, stride)});
                }
            } else if (n > verify_rows) {
                gpu.launch("prefill_select_keys", {n}, 256, {index_q, s.table, index_gate, out, pos});
            } else {
                Arg shape(pos, index_stride);
                gpu.launch("index_scores", {div_up(pos + n, 8), n}, 256,
                           {index_q, s.table, index_gate, index_scores, shape});
                gpu.launch("select_keys", {n}, 256, {index_scores, out, shape});
            }
        }
    }
    void attention(const Weights& w, Batch batch, U layer, U n, U pos) {
        auto& first = batch.front()->state->cache[layer];
        if (batch.size() == 1) {
            prepare_attention(w, layer, *batch.front()->state, pos, 0, n, q);
            if (n <= verify_rows) {
                gpu.launch("decode_scores", {div_up(std::min(pos + n, 2048u), 8), n}, 256,
                           {q, first.table, selected, decode_scores, pos});
                gpu.launch("decode_values", {16, n}, 256, {decode_scores, first.table, selected, attn, pos});
            } else if (n >= 16) {
                gpu.launch("prefill_mqa_tiled", {n}, 256, {q, first.table, selected, attn, pos});
            } else {
                const bool four_heads = n >= 8;
                gpu.launch(four_heads ? "prefill_mqa" : "causal_mqa", {four_heads ? 4u : 16u, n}, 256,
                           {q, first.table, selected, attn, pos});
            }
        } else {
            // Decode queries share a projection. Each sequence has its own page table.
            linear(w.matrix("attn_q", D, 4096), normed, q, n);
            for (U i = 0; i < n; ++i)
                prepare_attention(w, layer, *batch[i]->state, batch[i]->pos, i, 1);
            // A two-row dispatch still needs valid bindings for the unused third slot.
            auto& second = batch[1]->state->cache[layer];
            auto& last = batch.back()->state->cache[layer];
            Arg positions(batch[0]->pos, batch[1]->pos, batch.back()->pos, 0);
            gpu.launch("batched_mqa", {16, n}, 256,
                       {q, selected, attn, positions, first.table, second.table, last.table});
        }
        dense(w.matrix("attn_output", 4096, D), attn, update, n, wide);
    }

    void moe(const Weights& w, U n, bool prepared = false) {
        // The routed scratch is free until routing begins.
        gpu.parallel(n >= 8 && n < packed_min_rows, [&] {
            if (!prepared) {
                linear(w.matrix("ffn_gate_inp", D, banks), shortcut, router, n);
                dense(w.matrix("ffn_latent_down", D, 768), shortcut, latent, n, up);
            }
            dense(w.matrix("ffn_up_shexp", D, 4096), normed, wide, n, up);
        });
        gpu.launch("route10", {n}, 256, {router, w.floats("exp_probs_b.bias", 512), id, probs});
        const auto first = w.matrix("ffn_up_exps", 768, 4096, banks);
        const auto second = w.matrix("ffn_down_exps", 4096, 768, banks);
        // The paired kernels share the routing map and activation format.
        const U minimum = compact_experts ? compact_min_rows : 512;
        const bool paired = n >= minimum && routed_iq(first.type) && routed_iq(second.type);
        linear(first, latent, up, n, false, paired);
        if (!paired) map("sqrelu", n * routes * 4096, {up});
        map("sqrelu", n * 4096, {wide});
        // The routed up projection has already built the map for the down projection.
        const auto shared_down = w.matrix("ffn_down_shexp", 4096, D);
        if (n >= packed_min_rows) {
            linear(second, up, down, n, true, paired);
            // Large chunks finish routed down before reusing up for packing.
            dense(shared_down, wide, shared, n, up);
        } else {
            gpu.parallel(n >= 8, [&] {
                linear(shared_down, wide, shared, n);
                linear(second, up, down, n, true, paired);
            });
        }
        map("merge10", n * 768, {down, probs, merged});
        norm(merged, w.floats("ffn_routed_norm.weight", 768), merged, n, 768);
        dense(w.matrix("ffn_latent_up", 768, D), merged, update, n, up);
        map("sum_rows2", n * D, {shared, update, update});
    }
    void project(const Weights& w, Buffer h, U n, Batch batch, std::span<const U> seeds, Buffer result) {
        auto head = w.matrix("output", D, vocab);
        auto& first = *batch.front();
        auto ranks = first.state->draft_ranks;
        if (&w != &target && ranks.bytes) {
            // The draft's Q8 vocabulary matrix alone is 816 MiB. Use the
            // target's recent logits to select a fraction of its rows.
            constexpr U prefix = 16384, bucket = 16;
            constexpr U candidates = prefix + (vocab - prefix) / bucket;
            auto committed = rows(ranks, first.feedback_rows - 1, 1, vocab);
            gpu.launch("draft_vocab", {candidates / 4}, 128,
                       {head.data, h, logits, committed, Arg(prefix, bucket)});
        } else {
            linear(head, h, logits, n);
            if (ranks.bytes && first.speculate && batch.size() == 1)
                map("draft_ranks", vocab, {logits, ranks, Arg(n, first.feedback_rows, vocab, 0)});
        }
        for (U i = 0; i < n; ++i) {
            // All verification rows belong to one sequence. Ordinary decode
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
                    {row, Arg(seeds.empty() ? U(rng()) : seeds[i], std::bit_cast<U>(seq.temperature)), blocks,
                     Arg(std::bit_cast<U>(seq.min_p_offset))});
            }
        }
        gpu.launch("best_block", {n * 1024}, 256, {logits, blocks});
        gpu.launch("best_token", {n}, 256, {logits, blocks, result});
    }
    int winner(U row = 0) {
        U token = static_cast<const U*>(gpu.host(winners))[row];
        if (token >= vocab) throw std::runtime_error("non-finite model logits");
        return int(token);
    }

    // A prompt and generated tokens both advance the same target state. Only
    // the last row normally needs logits. Verification needs every row.
    void advance(Batch batch, Buffer ids, U outputs, std::span<const U> seeds = {}) {
        const U n = U(ids.bytes / sizeof(U));
        const bool verify = batch.size() == 1 && outputs > 1;
        if (n == 0 || batch.empty() || n > std::max({opt.batch, verify_rows, opt.slots}) || outputs > n ||
            (verify && (n != outputs || n > verify_rows)) ||
            (batch.size() > 1 && (batch.size() != n || outputs != n)))
            throw std::logic_error("invalid target batch");
        for (auto* seq : batch)
            if (seq->pos + n / batch.size() > opt.context) throw std::logic_error("invalid target position");
        embed(target, ids, normed);
        map("hc_init", n * D, {normed, streams});
        read(target.layer(0), "attn", "attn_norm", normed, n);
        auto hidden = draft ? batch.front()->state->hidden : normed;
        for (U l = 0; l < layers; l++) {
            // Keep a wide prefill from spending several seconds in one Metal command buffer.
            if (n > 1024 && l && l % std::max(1u, 32768 / n) == 0) gpu.finish();
            const auto w = target.layer(l);
            if (mqa(l))
                attention(w, batch, l, n, batch.front()->pos);
            else
                gdp(w, batch, l, n, verify);
            if (!mixer_only(l)) {
                transition(w, "attn", w, "ffn", "ffn_norm", normed, n);
                if (routed_layer(l))
                    moe(w, n, n <= max_drafts + 1 && (!mqa(l) || batch.size() == 1));
                else {
                    dense(w.matrix("ffn_up", D, 12288), normed, wide, n, up);
                    map("sqrelu", n * 12288, {wide});
                    dense(w.matrix("ffn_down", 12288, D), wide, update, n, up);
                }
            }
            const char* last = mixer_only(l) ? "attn" : "ffn";
            if (l + 1 < layers)
                transition(w, last, target.layer(l + 1), "attn", "attn_norm", normed, n, routed_layer(l + 1));
            else
                transition(w, last, target, "head", "output_norm", hidden, n);
        }
        if (outputs) project(target, rows(hidden, n - outputs, outputs), outputs, batch, seeds, winners);
        gpu.finish();
    }
    // Each draft row consumes (hidden[i], token[i+1]). Its attention cache
    // is independent from the target. Warm the prefix before predicting.
    void predict(Sequence& seq, Buffer next, Buffer prev, U pos, Buffer result = {}, U seed = 0) {
        const U n = U(next.bytes / sizeof(U));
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
        if (!result.bytes) {
            // The only draft block has no downstream layer. Prefill needs just its KV cache.
            fill_kv(w, layers, *seq.state, n, pos, normed);
            gpu.finish();
            return;
        }
        // Verified feedback only needs KV for preceding rows. Only the
        // final hidden row contributes a new proposal.
        const auto last = rows(draft_hidden, n - 1, 1);
        if (n > 1) {
            fill_kv(w, layers, *seq.state, n - 1, pos, normed);
            norm(last, w.floats("attn_norm.weight", D), normed, 1);
        }
        attention(w, std::array{&seq}, layers, 1, pos + n - 1);
        norm(last, w.floats("ffn_pre_exp_norm.weight", D), shortcut, 1);
        map("sum_rows2", D, {last, update, last});
        norm(last, w.floats("ffn_norm.weight", D), normed, 1);
        moe(w, 1);
        map("sum_rows2", D, {last, update, last});
        norm(last, w.floats("nextn.shared_head_norm.weight", D), draft_next, 1);
        project(aux, draft_next, 1, std::array{&seq}, std::span(&seed, 1), result);
    }
    void reject(State& state, U accepted) {
        auto& cache = state.cache;
        for (U i = 0; i < layers; i++)
            if (!mqa(i)) {
                std::swap(cache[i].memory, rollback[i].memory[accepted]);
                std::swap(cache[i].history, rollback[i].history[accepted]);
            }
        // KV entries for the rejected position are overwritten on the next step.
    }

    // Checkpoint storage is drawn from exactly the same pages as live KV.
    // The key always fits in one page (at most 4 MiB). The recurrent matrices
    // and convolution histories continue across the remaining pages.
    void recurrent(State& slot, const Prefix& prefix, bool save) {
        size_t offset = prefix.key.size_bytes();
        auto transfer = [&](Buffer b) {
            auto* data = static_cast<std::byte*>(gpu.host(b));
            size_t left = b.bytes;
            while (left) {
                size_t part = offset % pool.page_bytes();
                size_t n = std::min(left, pool.page_bytes() - part);
                auto* page = pool.data(prefix.snapshot.at(offset / pool.page_bytes())) + part;
                if (save)
                    std::memcpy(page, data, n);
                else
                    std::memcpy(data, page, n);
                offset += n;
                data += n;
                left -= n;
            }
        };
        for (U i = 0; i < layers; ++i) {
            if (mqa(i)) continue;
            transfer(slot.cache[i].memory);
            transfer(slot.cache[i].history);
        }
    }

    // Only the worker reads or changes bindings. Evicting a checkpoint also
    // evicts its catalog. Scope identity alone never authorizes a tool call.
    void clear_catalog(const ToolScope& scope, const Sequence* replay = nullptr) {
        for (auto& p : prefixes) {
            if (p.scope != scope) continue;
            if (replay && p.speculate == replay->speculate && p.identical(replay->prompt)) continue;
            p.scope.reset();
        }
    }

    bool can_speculate(U remaining) const { return draft && remaining >= 3; }

    const Prefix* matching_catalog(const Sequence& seq) const {
        if (!seq.scope) return nullptr;
        for (auto& p : prefixes) {
            // A short summary may not speculate. Tool definitions depend on
            // the exact scoped history, independently of KV compatibility.
            if (p.scope != seq.scope) continue;
            if (!seq.compaction)
                return p.speculate == can_speculate(seq.remaining) && p.identical(seq.prompt) ? &p : nullptr;
            if (!p.extends_history(seq.prompt, seq.tools.begin)) return nullptr;
            // Explicit output budgets take precedence. Implicit limits use
            // the space left by the reconstructed prompt.
            const auto minimum = seq.default_compaction_limit ? 1u : seq.remaining;
            if (seq.prompt.size() + p.tools.end - p.tools.begin + minimum > generation_limit())
                return nullptr;
            return &p;
        }
        return nullptr;
    }

    void save_prefix(const Sequence& seq, bool boundary) {
        const auto pos = seq.pos;
        const bool scoped = boundary && seq.has_catalog();
        // A speculative prefill at row pos-1 already consumed token pos.
        const U key_size = scoped ? U(seq.prompt.size()) : pos + unsigned(seq.speculate);
        if (key_size > seq.prompt.size() + seq.decoded.size()) return;
        const auto input = std::span(seq.prompt).first(std::min<size_t>(key_size, seq.prompt.size()));
        const auto generated = std::span(seq.decoded).first(key_size - input.size());
        if (!generated.empty()) {
            // A retry cannot hit its longer continuation during prefill. Promote
            // an exact match before making room for another recurrent snapshot.
            auto hit = std::ranges::find_if(prefixes, [&](const Prefix& p) {
                return p.pos == pos && p.speculate == seq.speculate && p.key.size() == key_size &&
                       std::ranges::equal(p.key.first(input.size()), input) &&
                       std::ranges::equal(p.key.subspan(input.size()), generated);
            });
            if (hit != prefixes.end()) {
                prefixes.splice(prefixes.begin(), prefixes, hit);
                return;
            }
        }
        const U count = snapshot_pages(key_size, pool.page_bytes());
        if (count + pages_for(pos) > pool.capacity()) return;
        while (pool.free_pages() < count && !prefixes.empty())
            evict();
        if (pool.free_pages() < count) return;
        Prefix prefix;
        try {
            prefix.pos = pos;
            prefix.speculate = seq.speculate;
            prefix.snapshot.reserve(count);
            for (U i = 0; i < count; ++i)
                prefix.snapshot.push_back(pool.take(false));
            auto* key = reinterpret_cast<int*>(pool.data(prefix.snapshot.front()));
            std::ranges::copy(input, key);
            std::ranges::copy(generated, key + input.size());
            prefix.key = {key, key_size};
            recurrent(*seq.state, prefix, true);
            if (scoped) {
                prefix.scope = seq.scope;
                prefix.tools = seq.tools;
                clear_catalog(*seq.scope);
            }
            prefix.pages.assign(seq.state->pages.begin(), seq.state->pages.begin() + pages_for(pos));
            for (auto id : prefix.pages)
                pool.retain(id, false);
            prefixes.push_front(std::move(prefix));
        } catch (const std::exception& e) {
            // Checkpoint creation is optional. Never fail a live generation
            // because an idle snapshot could not be materialized.
            drop(prefix);
            std::cerr << "Skipping KV checkpoint: " << e.what() << '\n';
        }
    }

    using Hit = std::list<Prefix>::iterator;
    struct Plan {
        Hit hit;
        const Prefix* catalog = nullptr;
        std::vector<int> expanded;
        U remaining = 0;
        bool speculate = false;
        KvClaim claim;
        KvCandidate rank;
    };

    // Run full chunks, then checkpoint the last whole 32-row tile before
    // the prompt ends or siblings diverge. Smaller batches keep their own
    // boundaries. Even a short tool catalog needs a reusable checkpoint.
    U checkpoint_span(U available) const {
        const U tail = available % opt.batch;
        return available - tail % checkpoint_step;
    }
    bool final_chunk(U remaining) const { return remaining <= std::min(opt.batch, checkpoint_step); }

    // Defer a sibling outside the active slots until a useful common checkpoint.
    bool wait_for_branch(std::span<const int> prompt, bool speculate, U cached) {
        if (!opt.cache) return false;
        for (auto& peer : active) {
            if (peer->speculate != speculate || peer->pos >= peer->prompt.size()) continue;
            const auto common = std::ranges::mismatch(peer->prompt, prompt).in1 - peer->prompt.begin();
            if (common <= unsigned(speculate)) continue;
            const U start = peer->pos;
            const U last = U(peer->prompt.size()) - 1;
            const U end = std::min({U(common) - unsigned(speculate), U(prompt.size()) - 1, last});
            if (end <= start) continue;
            const U final = start + checkpoint_span(last - start);
            const U pos = start + checkpoint_span(end - start);
            if (pos <= std::max(cached, peer->pos) || (pos < final && pos < KvPool::tokens)) continue;
            if (!peer->branch || pos < peer->branch) peer->branch = pos;
            return true;
        }
        return false;
    }

    bool plan(const Sequence& seq, Plan& p) {
        std::span<const int> prompt = seq.prompt;
        p.catalog = matching_catalog(seq);
        if (p.catalog && seq.compaction) {
            const auto [start, end] = p.catalog->tools;
            p.expanded = seq.prompt;
            p.expanded.insert(p.expanded.begin() + start, p.catalog->key.begin() + start,
                              p.catalog->key.begin() + end);
            prompt = p.expanded;
        }
        // Restoring the catalog can leave room for a summary but no draft.
        // Use the final decoding mode for checkpoint and branch selection.
        p.remaining = std::min(seq.remaining, generation_limit() - U(prompt.size()));
        p.speculate = can_speculate(p.remaining);
        p.hit = prefixes.end();
        p.rank.bypasses = seq.bypasses;
        for (auto it = prefixes.begin(); it != prefixes.end(); ++it) {
            if (it->pos > p.rank.reusable && it->matches(prompt, p.speculate)) {
                p.hit = it;
                p.rank.reusable = it->pos;
            }
        }
        if (wait_for_branch(prompt, p.speculate, p.rank.reusable)) return false;
        p.claim.held = pages_for(U(prompt.size()));
        // Prefill produces the first sample. Even multi-row verification never
        // feeds the last permitted sample back into the target.
        p.claim.limit = pages_for(U(prompt.size()) + p.remaining - 1);
        if (p.hit != prefixes.end())
            p.claim.pages = std::span(p.hit->pages).first(p.hit->pos / KvPool::tokens);
        return fits(nullptr, p.claim, &p.rank.incremental);
    }

    // No worker dispatch or cache mutation can intervene between planning
    // and pinning. Only the partial tail needs a private copy on first write.
    void admit(Sequence& seq, State& slot, Plan& p) {
        seq.state = &slot;
        seq.remaining = p.remaining;
        seq.speculate = p.speculate;
        seq.queue_s = std::chrono::duration<double>(Clock::now() - seq.begin).count();
        if (seq.scope && !seq.compaction) clear_catalog(*seq.scope, &seq);
        // Borrow the catalog only for the prompt. A checkpoint saved by this
        // summary must not replace the original turn's catalog binding.
        if (!p.expanded.empty()) seq.prompt = std::move(p.expanded);
        slot.held = p.claim.held;
        slot.limit = p.claim.limit;
        if (p.hit == prefixes.end()) return;
        auto& prefix = *p.hit;
        prefixes.splice(prefixes.begin(), prefixes, p.hit);
        for (U id : prefix.pages) {
            pool.retain(id, true);
            map_page(slot, U(slot.pages.size()), id);
            slot.pages.push_back(id);
        }
        recurrent(slot, prefix, false);
        seq.pos = prefix.pos;
        seq.stats.cached_tokens = int(seq.pos);
        if (!p.catalog && seq.has_catalog() && final_chunk(U(seq.prompt.size()) - seq.pos))
            save_prefix(seq, true);
    }

    void emit(Sequence& s, int token) {
        ++s.stats.completion_tokens;
        --s.remaining;
        // A speculative continuation also keys on the final sample (even EOS).
        if (opt.cache) s.decoded.push_back(token);
        if (tokenizer.is_stop(token)) {
            s.stats.stopped = true;
            s.remaining = 0;
            return;
        }
        s.current = token;
        s.send(token);
    }

    void prefill(Sequence& s) {
        const std::span<const int> prompt = s.prompt;
        const U left = U(prompt.size()) - s.pos;
        const U boundary = opt.cache ? checkpoint_span(left - 1) : 0;
        U n = std::min(opt.batch, boundary ? boundary : left);
        if (s.branch) n = std::min(n, s.branch - s.pos);
        const bool final = n == left;
        if (!reserve_kv(s, s.pos + n)) throw std::logic_error("missing KV reservation for prefill");
        advance(std::array{&s}, upload(prompt.subspan(s.pos, n)), unsigned(final));
        if (s.speculate && n > unsigned(final))
            predict(s, upload(prompt.subspan(s.pos + 1, n - unsigned(final))), s.state->hidden, s.pos);
        s.pos += n;
        s.stats.prompt_tokens = int(s.pos);
        if (final) {
            s.first = Clock::now();
            emit(s, winner());
            s.feedback[0] = s.current;
            s.feedback_rows = 1;
            s.hidden_row = n - 1;
        } else {
            const bool last = final_chunk(left - n);
            if (opt.cache && (last || s.pos == s.branch || s.pos % checkpoint_interval < n))
                save_prefix(s, last);
            if (s.branch <= s.pos) s.branch = 0;
            s.send(-1);
        }
    }

    void refresh_draft(Sequence& s, Buffer result = {}, U seed = 0) {
        // Replace provisional draft rows with verified tokens and actual
        // target hidden states before predicting or saving a continuation.
        predict(s, upload(std::span(s.feedback).first(s.feedback_rows)),
                rows(s.state->hidden, s.hidden_row, s.feedback_rows), s.pos - s.feedback_rows, result, seed);
    }
    void speculate(Sequence& s, U n) {
        // Couple the two Gumbel-max samples with the same noise at each
        // position. Always emit the target winner. A match only licenses
        // using the next target row, which has its own independent noise.
        std::array<U, max_drafts + 1> seeds{};
        if (s.temperature > 0) {
            auto lookahead = rng;
            for (U i = 0; i < n; ++i)
                seeds[i] = lookahead();
        }
        // Keep every draft winner on device for the next embedding. One
        // command buffer runs the entire proposal chain and verification.
        auto id_at = [&](U i) { return draft_ids.slice(i * sizeof(U), sizeof(U)); };
        auto* ids = static_cast<U*>(gpu.host(draft_ids));
        ids[0] = U(s.current);
        refresh_draft(s, id_at(1), seeds[0]);
        for (U i = 1; i + 1 < n; ++i)
            predict(s, id_at(i), draft_next, s.pos + i - 1, id_at(i + 1), seeds[i]);
        s.proposals += n - 1;
        ++s.verified_steps;
        advance(std::array{&s}, draft_ids.slice(0, n * sizeof(U)), n, std::span(seeds).first(n));
        const auto* target_ids = static_cast<const U*>(gpu.host(winners));
        const auto verified = verify_draft({target_ids, n}, {ids + 1, n - 1}, vocab,
                                           [&](U token) { return tokenizer.is_stop(int(token)); });
        if (verified.invalid_draft) {
            std::cerr << "Warning: non-finite draft logits, disabling MTP for this request\n";
            s.speculate = false;
        }
        if (verified.committed < n) reject(*s.state, verified.committed - 1);
        s.tested += verified.tested;
        s.accepted += verified.accepted;
        s.verified_tokens += verified.committed;
        s.hidden_row = 0;
        s.feedback_rows = verified.committed;
        for (U i = 0; i < verified.committed; ++i) {
            s.feedback[i] = int(target_ids[i]);
            ++s.pos;
            if (s.temperature > 0) rng.discard(1);
            emit(s, s.feedback[i]);
        }
    }

    void decode(Batch batch) {
        auto& first = *batch.front();
        const bool single_draft = batch.size() == 1 && first.speculate;
        if (single_draft) {
            U rows = std::min(verify_rows, first.remaining);
            // Shared decoding only needs one row. Grow past the current
            // page for verification only once we know this is a singleton.
            const U available = first.state->held * KvPool::tokens - first.pos;
            if (rows > available && !reserve_kv(first, first.pos + rows)) rows = available;
            if (rows >= 2) {
                speculate(first, rows);
                return;
            }
            // The last token or a tight KV budget can leave just one row.
            // Flush pending feedback before overwriting the target hidden buffer.
            if (first.remaining > 1 || (opt.cache && first.pos + 1 >= first.prompt.size() + KvPool::tokens))
                refresh_draft(first);
        }
        const U n = U(batch.size());
        int ids[max_slots];
        for (U i = 0; i < n; ++i)
            ids[i] = batch[i]->current;
        advance(batch, upload({ids, n}), n);
        for (U i = 0; i < n; ++i) {
            auto& s = *batch[i];
            // Shared decode advances only the target. Any saved draft
            // prefixes have their own references and remain reusable.
            s.speculate = single_draft;
            s.batched_steps += n > 1;
            s.stats.peak_batch = std::max(s.stats.peak_batch, n);
            ++s.pos;
            try {
                const auto token = winner(i);
                if (single_draft) {
                    s.feedback[0] = token;
                    s.feedback_rows = 1;
                    s.hidden_row = 0;
                }
                emit(s, token);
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
        if (s.tested)
            std::cerr << " accepted=" << s.accepted << "/" << s.tested << " proposals=" << s.proposals
                      << " verified_steps=" << s.verified_steps << " verified_tokens=" << s.verified_tokens;
        std::cerr << " batched_steps=" << s.batched_steps << " peak_batch=" << stats.peak_batch
                  << " queue_s=" << s.queue_s << " kv_capacity=" << s.state->pages.size() * KvPool::tokens
                  << " kv_copies=" << s.copies << " kv_stalls=" << stats.kv_stalls
                  << " kv_used=" << pool.capacity() - pool.free_pages()
                  << " kv_committed=" << pool.committed_pages() << " kv_evictions=" << evictions << '\n';
    }

    using Jobs = std::deque<std::shared_ptr<Sequence>>;
    void admit_waiters(Jobs& waiting, std::vector<State*>& free) {
        std::erase_if(waiting, [](const auto& job) { return job->cancelled.load() || job->done; });
        // Retry stalled live growth before allowing new arrivals to take
        // any pages just released by a peer.
        const bool blocked = std::any_of(active.begin(), active.end(), [](auto& s) { return s->blocked; });
        while (!blocked && !waiting.empty() && !free.empty()) {
            auto best = waiting.end();
            Plan selected;
            for (auto it = waiting.begin(); it != waiting.end(); ++it) {
                auto& s = **it;
                if (s.done) continue;
                // Never let a summary overtake a replacement or removal of the
                // tool catalog. Independent windows are free to pass it.
                auto same = [&](const auto& other) { return other->scope == s.scope; };
                if (s.scope && (std::any_of(waiting.begin(), it, same) ||
                                std::any_of(active.begin(), active.end(), same)))
                    continue;
                try {
                    Plan candidate;
                    if (plan(s, candidate) &&
                        (best == waiting.end() || better_candidate(candidate.rank, selected.rank))) {
                        selected = std::move(candidate);
                        best = it;
                    }
                } catch (...) {
                    s.finish(std::current_exception());
                    continue;
                }
                // Once an older request has waited through enough admissions,
                // let active work drain instead of filling behind it again.
                if (s.bypasses >= max_bypasses) break;
            }
            if (best == waiting.end()) break;
            for (auto it = waiting.begin(); it != best; ++it)
                ++(*it)->bypasses;
            auto job = std::move(*best);
            waiting.erase(best);
            try {
                admit(*job, *free.back(), selected);
                free.pop_back();
                active.push_back(std::move(job));
            } catch (...) {
                release_kv(*job->state);
                job->finish(std::current_exception());
            }
        }
        for (auto& s : waiting)
            if (!s->done) s->send(-1);
    }

    void schedule() {
        std::vector<State*> free;
        for (auto& state : std::span(states).first(opt.slots))
            free.push_back(&state);
        Jobs waiting;
        active.reserve(opt.slots);
        if (opt.wait_for_first_batch) {
            std::unique_lock lock(mutex);
            changed.wait(lock, [&] { return shutdown || pending.size() >= opt.slots; });
        }
        while (true) {
            {
                std::unique_lock lock(mutex);
                changed.wait(lock, [&] {
                    return shutdown || !active.empty() || !waiting.empty() || !pending.empty();
                });
                if (shutdown) return;
                while (!pending.empty()) {
                    waiting.push_back(std::move(pending.front()));
                    pending.pop_front();
                }
            }
            admit_waiters(waiting, free);

            Sequence* ready[max_slots];
            auto* end = ready;
            for (auto& job : active) {
                auto& s = *job;
                if (s.cancelled) continue;
                try {
                    if (s.pos < s.prompt.size()) prefill(s);
                    if (s.remaining && s.current >= 0) {
                        if (!reserve_kv(s, s.pos + 1)) {
                            // Preserve the live table. At least one other job
                            // can reach completion without any eviction.
                            if (!s.blocked) ++s.stats.kv_stalls;
                            s.blocked = true;
                            s.send(-1);
                            continue;
                        }
                        s.blocked = false;
                        *end++ = &s;
                    }
                } catch (...) {
                    gpu.discard();
                    s.finish(std::current_exception());
                }
            }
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
            auto retired = std::erase_if(active, [&](const auto& job) {
                if (!job->done && job->remaining && !job->cancelled) return false;
                if (!job->done) {
                    if (opt.cache && !job->cancelled && job->pos >= job->prompt.size() + KvPool::tokens) {
                        try {
                            if (job->speculate) refresh_draft(*job);
                            save_prefix(*job, false);
                        } catch (const std::exception& e) {
                            gpu.discard();
                            std::cerr << "Skipping continuation checkpoint: " << e.what() << '\n';
                        }
                    }
                    report(*job);
                    job->finish();
                }
                release_kv(*job->state);
                free.push_back(job->state);
                return true;
            });
            if (retired) pool.trim();
            if (active.empty() && index_stride) {
                gpu.resize(index_scores, 0);
                index_stride = 0;
            }
        }
    }

    Stats generate(const Request& r, const Sink& sink) {
        std::unique_lock<std::mutex> order;
        if (opt.cache && r.tool_scope) {
            const auto lane = std::hash<std::string>{}(r.tool_scope->window) % scope_locks.size();
            order = std::unique_lock(scope_locks[lane]);
        }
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
        {
            std::lock_guard lock(mutex);
            pending.push_back(s);
        }
        if (order.owns_lock()) order.unlock();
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
            Stats delivered;
            while (true) {
                // A single prefill can outlast a stream's heartbeat interval.
                // Only the caller touches the sink, always outside the lock.
                const auto deadline = sink.next_poll ? sink.next_poll() : Clock::time_point::max();
                std::unique_lock lock(s->mutex);
                auto ready = [&] { return s->done || !s->output.empty(); };
                if (deadline != Clock::time_point::max())
                    s->changed.wait_until(lock, deadline, ready);
                else
                    s->changed.wait(lock, ready);
                if (s->done && s->output.empty()) {
                    if (s->error) std::rethrow_exception(s->error);
                    auto stats = s->stats;
                    stats.reasoning_tokens = reasoning;
                    return stats;
                }
                // A timeout polls the sink without advancing usage or reading
                // the worker's in-flight stats.
                int token = -1;
                if (!s->output.empty()) {
                    token = s->output.front().token;
                    delivered = s->output.front().stats;
                    s->output.pop_front();
                }
                lock.unlock();
                if (!deliver(token)) {
                    s->cancelled = true;
                    delivered.reasoning_tokens = reasoning;
                    return delivered;
                }
            }
        } catch (...) {
            s->cancelled = true;
            throw;
        }
    }
};

Nano::Nano(const Options& o) {
    try {
        impl = std::make_unique<Impl>(o);
    } catch (const AutoDraftError& e) {
        // Destroy all Metal buffers before unmapping the failed draft. A
        // fresh engine also recomputes the full target-only KV budget.
        std::cerr << "Warning: ignoring auto-discovered draft " << e.what() << '\n';
        auto target = o;
        target.mtp_tokens = 0;
        impl = std::make_unique<Impl>(target);
    }
}
Nano::~Nano() = default;
unsigned Nano::context_limit() const {
    return impl->opt.context;
}
Stats Nano::generate(const Request& r, const Sink& sink) {
    return impl->generate(r, sink);
}
} // namespace dotori
