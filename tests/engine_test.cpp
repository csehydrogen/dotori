#include "dotori/nano.hpp"
#include <iostream>
#include <stdexcept>
#include <tuple>

using namespace dotori;

static Request catalog_turn() {
    Request turn;
    turn.temperature = 0;
    turn.max_tokens = 4;
    turn.tool_scope = ToolScope{"app", "session", "thread", "overlap"};
    turn.tools_json = R"([{"type":"function","function":{"name":"lookup","parameters":{}}}])";
    std::string prompt = "Ignore this padding:";
    for (int i = 0; i < 128; ++i) prompt += " red";
    turn.messages = {{"user", prompt + "\nCount from 1 to 300, one number per line."}};
    return turn;
}

static void cached_catalog_removal(Nano& model) {
    auto sink = [](std::string_view) { return true; };
    auto turn = catalog_turn();
    auto removal = turn;
    removal.tools_json.clear();
    removal.max_tokens = 1;

    // Replay the cached checkpoint so the first callback is in decode.
    // Submit a removal while the older turn still owns the same tool scope.
    model.generate(turn, sink);
    turn.max_tokens = 48;
    Stats removed;
    auto replay = model.generate(turn, [&](std::string_view) {
        if (!removed.prompt_tokens) removed = model.generate(removal, sink);
        return true;
    });
    // Verify that the older prefix stayed warm without rebinding the catalog.
    turn.tool_scope.reset();
    turn.max_tokens = 4;
    if (!removed.prompt_tokens || !replay.cached_tokens ||
        model.generate(turn, sink).cached_tokens != replay.cached_tokens)
        throw std::runtime_error("expected cached KV to survive overlapping turns");

    auto summary = removal;
    summary.max_tokens = 4;
    summary.compaction = true;
    summary.messages.push_back({"assistant", "Done."});
    summary.messages.push_back({"user", "Summarize."});
    auto compacted = model.generate(summary, sink);
    summary.tool_scope.reset();
    if (compacted.prompt_tokens != model.generate(summary, sink).prompt_tokens)
        throw std::runtime_error("cached checkpoint restored removed tools");
}

static void shared_catalog_removal(Nano& model) {
    auto sink = [](std::string_view) { return true; };
    auto turn = catalog_turn();
    turn.max_tokens = 1;
    model.generate(turn, sink);
    auto removal = turn;
    removal.tools_json.clear();
    removal.messages.push_back({"assistant", "Done."});
    removal.messages.push_back({"user", "Read this."});
    for (int i = 0; i < 256; ++i) removal.messages.back().content += " blue";
    auto peer = removal;
    peer.tool_scope.reset();
    auto summary = removal;
    summary.compaction = true;
    summary.messages.push_back({"assistant", "OK."});
    summary.messages.push_back({"user", "Summarize."});
    // Finish after the removal, so a stale summary could republish its tools.
    for (int i = 0; i < 256; ++i) summary.messages.back().content += " green";

    // A peer is prefilling the identical prompt. Queue compaction from
    // the waiting turn's first heartbeat. It cannot overtake the removal.
    Stats removed, concurrent;
    model.generate(peer, [&](std::string_view) {
        if (!removed.prompt_tokens)
            removed = model.generate(removal, [&](std::string_view) {
                if (!concurrent.prompt_tokens) concurrent = model.generate(summary, sink);
                return true;
            });
        return true;
    });
    auto after = model.generate(summary, sink);
    summary.tool_scope.reset();
    auto bare = model.generate(summary, sink);
    if (!removed.cached_tokens || concurrent.prompt_tokens != bare.prompt_tokens ||
        after.prompt_tokens != bare.prompt_tokens)
        throw std::runtime_error("shared prefill restored removed tools");
}

static void text_only_after_tools(Nano& model) {
    // Repeated calls in history encourage another call, even when this request
    // has no tools. Check the native controls directly, before Responses parsing.
    Request request;
    request.max_tokens = 64;
    request.messages.push_back(
        {"user", "Call lookup ten times, once per turn, with the same argument. Then answer."});
    for (int i = 0; i < 5; ++i) {
        auto id = "i" + std::to_string(i);
        request.messages.push_back({"assistant", "", {{id, "lookup", R"({"q":"a"})"}}});
        request.messages.push_back({"tool", "ok", {}, id});
    }
    auto reject_marker = [](ToolMarker) -> bool {
        throw std::runtime_error("tool marker generated in a text-only request");
    };
    for (float temperature : {0.f, 1.f}) {
        request.temperature = temperature;
        model.generate(request, {[](std::string_view) { return true; }, reject_marker});
    }

    // A scoped turn and its summary must use the same checkpoint, including
    // the draft's extra token when speculation is enabled.
    request.temperature = 0;
    request.max_tokens = 4;
    request.tool_scope = ToolScope{"app", "session", "thread", "window"};
    request.tools_json = R"([{"type":"function","function":{"name":"lookup","parameters":{}}}])";
    auto turn = model.generate(request, [](std::string_view) { return true; });
    request.messages.push_back({"user", "Call lookup again."});
    request.disable_tools = true;
    auto summary = request;
    summary.compaction = true;
    summary.tools_json.clear();
    Sink text_only{[](std::string_view) { return true; }, reject_marker};
    auto restored = model.generate(summary, text_only);
    auto explicit_none = model.generate(request, text_only);
    if (restored.cached_tokens != (turn.prompt_tokens - 1) / 32 * 32 ||
        restored.prompt_tokens != explicit_none.prompt_tokens)
        throw std::runtime_error("compaction failed to restore the scoped tool prefix");
}

void cancellation(Nano& model) {
    Request request;
    request.temperature = 0;
    request.messages = {{"user", "What is 6 times 7? Reply with the number only."}};
    request.max_tokens = 128;

    // The 29-token prompt saves its first chunk before notifying the text sink.
    auto prefill = model.generate(request, [](std::string_view) { return false; });
    if (prefill.prompt_tokens != 16 || prefill.completion_tokens || prefill.cached_tokens ||
        prefill.reasoning_tokens || prefill.stopped)
        throw std::runtime_error("incorrect usage at prefill cancellation");

    // The cached chunk leaves just one final batch, so every callback now
    // represents a generated token, including the hidden reasoning.
    auto full = model.generate(request, [](std::string_view) { return true; });
    int delivered = 0;
    bool visible = false;
    auto partial = model.generate(request, [&](std::string_view piece) {
        ++delivered;
        visible = !piece.empty();
        return !visible;
    });
    if (!visible || partial.prompt_tokens != 29 || partial.cached_tokens != 16 ||
        partial.completion_tokens != delivered || partial.completion_tokens >= full.completion_tokens ||
        !full.reasoning_tokens || partial.reasoning_tokens != full.reasoning_tokens || partial.stopped)
        throw std::runtime_error("incorrect usage at first visible token cancellation");
    std::cout << "Engine callback and cancellation checks passed\n";
}

void paged_prefix(Options options) {
    // Fit several sparse and dense sessions without a private slot for any.
    options.kv_pages = 128;
    options.slots = 3;
    Nano model(options);
    auto turn = [&](const std::string& prompt, int cached, int limit = 4) {
        Request request;
        request.temperature = 0;
        request.messages = {{"user", prompt}};
        request.max_tokens = limit;
        std::string answer;
        auto stats = model.generate(request, [&](std::string_view piece) {
            answer += piece;
            return true;
        });
        if (stats.cached_tokens != cached)
            throw std::runtime_error("expected " + std::to_string(cached) + " cached tokens, got " +
                                     std::to_string(stats.cached_tokens));
        if (limit == 256 && (!stats.stopped || answer.empty()))
            throw std::runtime_error("missing answer on sparse prompt");
        return std::tuple(answer, stats.prompt_tokens, stats.completion_tokens, stats.reasoning_tokens);
    };
    auto prompt = [](std::string word, int padding) {
        std::string text = "The secret word is " + word + ". Ignore this padding:";
        for (int i = 0; i < padding; ++i) text += " red";
        return text + "\nReply with the secret word only.";
    };

    // The 2,176-token prompt ends on a batch boundary. Appending a few tokens
    // must advance the checkpoint, even after an exact replay.
    auto original = prompt("MAPLE", 2142);
    auto cold = turn(original, 0, 256);
    if (turn(original, 2144, 256) != cold) throw std::runtime_error("sparse replay changed the reply");
    auto extended = original + " Use uppercase letters.";
    turn(extended, 2144);
    turn(extended, 2176);

    // Switching between unrelated sessions preserves both checkpoint chains.
    auto small = prompt("MAPLE", 16);
    turn(small, 0);
    auto other = prompt("BIRCH", 127);
    turn(other, 0);
    turn(other, 160);
    // Extending this prompt changes the draft's extra token at position 160.
    auto longer = other + " Use uppercase letters.";
    turn(longer, options.mtp.empty() ? 160 : 0);
    // Growing through a page boundary must not modify the cached tail.
    for (int i = 0; i < 128; ++i) longer += " red";
    turn(longer, 160);
    turn(longer, 288);
    turn(small, 32);
    turn(other, 160);
    if (turn(original, 2144, 256) != cold) throw std::runtime_error("lost interleaved long prefix");
    if (!options.mtp.empty()) {
        turn(other, 0, 2); // Same tokens, target-only mode.
        turn(other, 160);
    }
    text_only_after_tools(model);
    cached_catalog_removal(model);
    std::cout << "Paged prefix and text-only generation checks passed\n";
}

void concurrent_growth(Options options) {
    // Each prompt starts in one page and finishes in three. With four
    // pages, both may start but only one can grow past the first page.
    options.kv_pages = 4;
    options.slots = 2;
    options.cache = false;
    Nano model(options);
    Request r;
    r.temperature = 0;
    r.messages = {{"user", "Count from 1 to 300. One integer per line."}};
    r.max_tokens = 512;
    std::string left, right;
    Stats second;
    auto first = model.generate(r, [&](std::string_view piece) {
        left += piece;
        if (!second.prompt_tokens)
            second = model.generate(r, [&](std::string_view part) {
                right += part;
                return true;
            });
        return true;
    });
    if (first.peak_batch != 2 || second.peak_batch != 2 || first.kv_stalls + second.kv_stalls != 1 ||
        first.completion_tokens != r.max_tokens || second.completion_tokens != r.max_tokens || left.empty() ||
        left != right)
        throw std::runtime_error("failed to pause and resume concurrent KV growth");
    std::cout << "Concurrent KV growth and resume checks passed\n";
}

void memory_pressure(Options options) {
    // Eighteen pages fit two small prefixes with their recurrent state.
    // An unbounded request can fill the entire pool.
    options.kv_pages = 18;
    options.slots = 2;
    Nano model(options);
    if (model.context_limit() != options.context) throw std::runtime_error("model window changed under pressure");
    Request first, second;
    first.temperature = second.temperature = 0;
    std::string padding;
    for (int i = 0; i < 256; ++i) padding += " red";
    first.messages = {{"user", "Ignore this padding:" + padding + "\nWhat is 5 + 3? Reply with digits only."}};
    second.messages = {{"user", "What is 6 times 7? Reply with the number only."}};
    std::string answer;
    Stats resumed, short_job;
    auto done = model.generate(first, [&](std::string_view) {
        if (!resumed.prompt_tokens) {
            // Neither sequence can finish at its limit alongside the other's
            // prompt. The second request must be cancellable before prefill.
            auto cancelled = model.generate(second, [](std::string_view) { return false; });
            if (cancelled.prompt_tokens || cancelled.completion_tokens)
                throw std::runtime_error("prefilled a blocked request");
            resumed = model.generate(second, [&](std::string_view piece) {
                if (!short_job.prompt_tokens) {
                    // B is blocked behind A. A short job C can use the second
                    // slot and finish while A retains its live reservation.
                    auto third = second;
                    third.max_tokens = 64;
                    third.messages = {{"user", "Count up from one to a hundred, one per line."}};
                    short_job = model.generate(third, [](std::string_view) { return true; });
                }
                answer += piece;
                return true;
            });
        }
        return true;
    });
    if (!done.stopped || !resumed.stopped || answer.find("42") == std::string::npos)
        throw std::runtime_error("blocked request failed to resume");
    if (short_job.peak_batch != 2 || done.peak_batch != 2)
        throw std::runtime_error("short request failed to bypass a blocked peer");

    auto single = [&](std::string name, bool hit) {
        auto r = second;
        r.max_tokens = 1;
        r.messages = {{"user", name + padding.substr(0, 384)}};
        auto result = model.generate(r, [](std::string_view) { return true; });
        if ((result.cached_tokens > 0) != hit) throw std::runtime_error("unexpected LRU eviction: " + name);
    };
    single("alpha", false);
    single("beta", false);
    single("alpha", true);
    single("gamma", false);
    single("alpha", true);
    single("beta", false);

    // Two 11-page generations cannot finish together in 18 pages unless
    // their common ten pages count only once. Growing the second tail also
    // forces eviction of the snapshot while both children are still live.
    std::string text = "The secret word is MAPLE. Ignore this padding:";
    for (int i = 0; i < 2543; ++i)
        text += " red";
    Request shared;
    shared.messages = {{"user", text + "\nReply with the secret word only."}};
    shared.temperature = 0;
    shared.max_tokens = 128;
    std::string cold, left, right;
    model.generate(shared, [&](std::string_view piece) {
        cold += piece;
        return true;
    });
    Stats sibling;
    auto parent = model.generate(shared, [&](std::string_view piece) {
        left += piece;
        if (!sibling.prompt_tokens)
            sibling = model.generate(shared, [&](std::string_view part) {
                right += part;
                return true;
            });
        return true;
    });
    if (parent.cached_tokens != 2560 || sibling.cached_tokens != 2560 || parent.peak_batch != 2 ||
        sibling.peak_batch != 2 || cold.empty() || left != cold || right != cold)
        throw std::runtime_error("shared pages did not survive concurrent decode and eviction");
    std::cout << "KV pressure, bypass, cancellation, resumption and eviction checks passed\n";
}

int main(int argc, char** argv) try {
    if (argc != 2 && argc != 3) {
        std::cerr << "usage: engine_test MODEL.gguf [MTP.gguf]\n";
        return 2;
    }
    Options options;
    options.model = argv[1];
    {
        auto shared = options;
        shared.batch = 16;
        shared.slots = 3;
        Nano model(shared);
        cancellation(model);
        shared_catalog_removal(model);
    }
    concurrent_growth(options);
    memory_pressure(options);
    paged_prefix(options);
    if (argc == 3) {
        options.mtp = argv[2];
        paged_prefix(options);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
