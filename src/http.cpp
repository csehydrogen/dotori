#include "dotori/http.hpp"
#include "codex_models.hpp"
#include "reasoning.hpp"
#include "responses.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <ctime>
#include <deque>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <strings.h>
#include <utility>

namespace dotori {
namespace {
using Json = nlohmann::json;
using HttpRequest = httplib::Request;
using Response = httplib::Response;
constexpr auto model = "dotori";

std::string encode(const Json& value) {
    // A token limit can cut off a byte-fallback character.
    return value.dump(-1, ' ', false, Json::error_handler_t::replace);
}

void reply(Response& res, int status, const Json& body) {
    res.status = status;
    res.set_content(encode(body), "application/json");
}

Json error(const std::string& message, const char* type = "invalid_request_error") {
    return {{"error", {{"type", type}, {"message", message}, {"param", nullptr}, {"code", nullptr}}}};
}

Json error(const ContextWindowExceeded& e) {
    auto body = error(e.what());
    body["error"]["code"] = "context_length_exceeded";
    return body;
}

struct Chat {
    Request request;
    bool stream = false;
    bool include_usage = false;
};

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

void check_fields(const Json& obj, std::initializer_list<std::string_view> allowed) {
    require(obj.is_object(), "Expected a JSON object.");
    for (const auto& item : obj.items()) {
        if (std::find(allowed.begin(), allowed.end(), item.key()) == allowed.end()) {
            throw std::invalid_argument("Unsupported field: " + item.key().substr(0, 80));
        }
    }
}

Chat parse_chat(const std::string& body) {
    require(body.find('\0') == std::string::npos, "Invalid JSON.");
    const auto j = Json::parse(body, [](int depth, Json::parse_event_t, Json&) {
        require(depth <= 10, "JSON is nested too deeply.");
        return true;
    });
    check_fields(j, {"model", "messages", "max_tokens", "max_completion_tokens", "temperature", "min_p",
                     "top_p", "reasoning_effort", "stream", "stream_options"});
    require(j.contains("model") && j["model"] == model, "Expected model 'dotori'.");
    require(j.contains("messages") && j["messages"].is_array() && !j["messages"].empty(),
            "Expected a nonempty messages array.");
    Chat chat;
    auto& request = chat.request;
    size_t replayed = 0;
    for (const auto& msg : j["messages"]) {
        check_fields(msg, {"role", "content", "reasoning_encrypted_content"});
        require(msg.contains("role") && msg.contains("content") && msg["content"].is_string(),
                "Each message requires a role and text content.");
        const auto& role = msg["role"];
        require(role == "system" || role == "user" || role == "assistant",
                "Supported roles are system, user and assistant.");
        request.messages.push_back({role.get<std::string>(), msg["content"].get<std::string>()});
        if (msg.contains("reasoning_encrypted_content")) {
            require(role == "assistant", "Only assistant messages can contain reasoning.");
            auto& tokens = request.messages.back().reasoning;
            tokens = open_reasoning(msg.at("reasoning_encrypted_content").get_ref<const std::string&>());
            replayed += tokens.size() + 2;
            if (replayed >= max_context_tokens) throw ContextWindowExceeded("Reasoning exceeds context.");
        }
    }
    require(!(j.contains("max_tokens") && j.contains("max_completion_tokens")),
            "Specify only one token limit.");
    for (const char* key : {"max_tokens", "max_completion_tokens"}) {
        if (!j.contains(key)) continue;
        const auto& limit = j[key];
        require(limit.is_number_unsigned() && limit.get<std::uint64_t>() >= 1 &&
                    limit.get<std::uint64_t>() <= max_output_tokens,
                "Token limit must be an integer from 1 to 262144.");
        request.max_tokens = limit.get<int>();
    }
    parse_sampling(j, request);
    if (j.contains("reasoning_effort")) {
        const auto& effort = j["reasoning_effort"];
        require(effort == "low" || effort == "high" || effort == "max",
                "reasoning_effort must be low, high or max.");
        request.reasoning_effort = effort.get<std::string>();
    }
    chat.stream = j.value("stream", false);
    if (j.contains("stream_options")) {
        require(chat.stream, "stream_options requires stream=true.");
        check_fields(j["stream_options"], {"include_usage"});
        chat.include_usage = j["stream_options"].value("include_usage", false);
    }
    return chat;
}

// Admit tickets in FIFO order up to the engine's slot count. A streaming response
// holds its ticket until the body finishes or the peer leaves.
struct Queue {
    struct Ticket;
    const unsigned slots;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Ticket*> tickets;

    explicit Queue(unsigned slots) : slots(slots) {}

    struct Ticket {
        Queue& queue;
        bool admitted;

        explicit Ticket(Queue& q) : queue(q) {
            std::lock_guard lock(q.mutex);
            admitted = q.tickets.size() < size_t(q.slots) + 2;
            if (admitted) q.tickets.push_back(this);
        }
        Ticket(const Ticket&) = delete;
        Ticket& operator=(const Ticket&) = delete;

        bool wait(const HttpRequest& req) {
            std::unique_lock lock(queue.mutex);
            while (!req.is_connection_closed()) {
                auto first = queue.tickets.begin();
                if (std::find(first, queue.tickets.end(), this) - first < queue.slots) return true;
                queue.changed.wait_for(lock, std::chrono::milliseconds(50));
            }
            return false;
        }

        ~Ticket() {
            if (!admitted) return;
            std::lock_guard lock(queue.mutex);
            std::erase(queue.tickets, this);
            queue.changed.notify_all();
        }
    };
};

Json usage(const Stats& stats) {
    Json result = {{"prompt_tokens", stats.prompt_tokens},
                   {"completion_tokens", stats.completion_tokens},
                   {"total_tokens", stats.prompt_tokens + stats.completion_tokens}};
    if (stats.cached_tokens) result["prompt_tokens_details"] = {{"cached_tokens", stats.cached_tokens}};
    if (stats.reasoning_tokens)
        result["completion_tokens_details"] = {{"reasoning_tokens", stats.reasoning_tokens}};
    return result;
}

Json envelope(bool stream) {
    static std::atomic<std::uint64_t> next{0};
    const auto now = std::time(nullptr);
    return {{"id", "chatcmpl-" + std::to_string(now) + "-" + std::to_string(++next)},
            {"created", now},
            {"model", model},
            {"object", stream ? "chat.completion.chunk" : "chat.completion"}};
}

void complete(const HttpRequest& req, Response& res, const Chat& chat, const Generate& generate) {
    auto result = envelope(false);
    std::string text;
    std::string reasoning;
    Sink sink = [&](std::string_view piece) {
        if (req.is_connection_closed()) return false;
        text.append(piece);
        return true;
    };
    sink.reasoning = [&](std::span<const int> tokens) {
        reasoning = seal_reasoning(tokens);
        return !req.is_connection_closed();
    };
    auto stats = generate(chat.request, sink);
    Json message = {{"role", "assistant"}, {"content", std::move(text)}};
    if (!reasoning.empty()) message["reasoning_encrypted_content"] = std::move(reasoning);
    result["choices"] = Json::array({{{"index", 0},
                                      {"message", std::move(message)},
                                      {"finish_reason", stats.stopped ? "stop" : "length"}}});
    result["usage"] = usage(stats);
    reply(res, 200, result);
}

bool send(httplib::DataSink& out, const std::string& payload) {
    const std::string frame = "data: " + payload + "\n\n";
    return out.write(frame.data(), frame.size());
}

bool stream(httplib::DataSink& out, const Chat& chat, const Generate& generate, std::chrono::milliseconds) {
    auto packet = envelope(true);
    if (chat.include_usage) packet["usage"] = nullptr;
    auto chunk = [&](Json delta, Json finish = nullptr) {
        packet["choices"] =
            Json::array({{{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", std::move(finish)}}});
        return send(out, encode(packet));
    };

    if (!chunk({{"role", "assistant"}, {"content", ""}})) return false;
    std::string pending;
    try {
        Sink sink = [&](std::string_view piece) {
            if (!out.is_writable()) return false;
            pending.append(piece);
            auto count = complete_prefix(pending);
            if (!count) return true;
            bool ok = chunk({{"content", pending.substr(0, count)}});
            pending.erase(0, count);
            return ok;
        };
        sink.reasoning = [&](std::span<const int> tokens) {
            return out.is_writable() && chunk({{"reasoning_encrypted_content", seal_reasoning(tokens)}});
        };
        auto stats = generate(chat.request, sink);
        if (!out.is_writable()) return false;
        if (!pending.empty() && !chunk({{"content", pending}})) return false;
        if (!chunk(Json::object(), stats.stopped ? "stop" : "length")) return false;
        if (chat.include_usage) {
            packet["choices"] = Json::array();
            packet["usage"] = usage(stats);
            if (!send(out, encode(packet))) return false;
        }
    } catch (const ContextWindowExceeded& e) {
        if (!send(out, encode(error(e)))) return false;
    } catch (const std::invalid_argument& e) {
        // HTTP headers have already been sent. Signal generation errors in-band.
        if (!send(out, encode(error(e.what())))) return false;
    } catch (...) {
        if (!send(out, encode(error("Generation failed.", "server_error")))) return false;
    }
    if (!send(out, "[DONE]")) return false;
    out.done();
    return true;
}

void complete(const HttpRequest& req, Response& res, const ResponseRequest& input, const Generate& generate) {
    auto body = generate_response(input, generate, [&] { return !req.is_connection_closed(); });
    if (!req.is_connection_closed()) reply(res, 200, body);
}

bool stream(httplib::DataSink& out, const ResponseRequest& input, const Generate& generate,
            std::chrono::milliseconds progress_interval) {
    const auto send_event = [&](const Json& event) {
        const auto frame =
            "event: " + event.at("type").get<std::string>() + "\ndata: " + encode(event) + "\n\n";
        return out.write(frame.data(), frame.size());
    };
    auto body = generate_response(input, generate, [&] { return out.is_writable(); }, send_event,
                                  progress_interval);
    if (body.is_null()) return false;
    out.done();
    return true;
}
} // namespace

void serve(int port, Generate generate, unsigned slots, unsigned context,
           std::chrono::milliseconds progress_interval) {
    require(port > 0 && port <= 65535, "Port must be between 1 and 65535.");
    require(static_cast<bool>(generate), "Missing generation engine.");
    require(slots > 0, "Expected at least one generation slot.");
    require(progress_interval.count() > 0, "Expected a positive stream progress interval.");
    Queue queue(slots);
    httplib::Server server;
    // Keep workers available for health checks and 429s even with two waiters.
    server.new_task_queue = [workers = size_t(slots) + 5] {
        return new httplib::ThreadPool(workers, workers, 16);
    };
    server.set_payload_max_length(16u << 20);
    server.set_read_timeout(10);
    server.set_write_timeout(10);
    server.set_tcp_nodelay(true);
    server.set_socket_options(
        [](socket_t socket) { httplib::set_socket_opt(socket, SOL_SOCKET, SO_REUSEADDR, 1); });
    server.set_error_handler([](const HttpRequest&, Response& res) {
        if (res.body.empty()) reply(res, res.status, error(httplib::status_message(res.status)));
    });
    server.Get("/health", [](const HttpRequest&, Response& res) { reply(res, 200, {{"status", "ok"}}); });
    server.Get("/v1/models", [created = std::time(nullptr)](const HttpRequest&, Response& res) {
        Json item = {{"id", model}, {"object", "model"}, {"created", created}, {"owned_by", "local"}};
        reply(res, 200, {{"object", "list"}, {"data", Json::array({item})}});
    });
    // Codex needs the tool protocol and instructions in addition to the OpenAI model ID.
    auto catalog = Json::parse(codex_models);
    auto& info = catalog.at("models").at(0);
    info.at("context_window") = std::min(context, default_input_tokens);
    info.at("max_context_window") = std::min(context, max_context_tokens);
    server.Get("/v1/codex/models", [body = encode(catalog)](const HttpRequest&, Response& res) {
        res.set_content(body, "application/json");
    });
    auto handler = [&](auto parse) {
        return [&, parse](const HttpRequest& req, Response& res) {
            auto type = req.get_header_value("Content-Type");
            type = type.substr(0, type.find(';'));
            type.erase(type.find_last_not_of(" \t") + 1);
            if (strcasecmp(type.c_str(), "application/json") != 0) {
                reply(res, 415, error("Expected Content-Type application/json."));
                return;
            }
            try {
                auto input = parse(req.body);
                auto ticket = std::make_shared<Queue::Ticket>(queue);
                if (!ticket->admitted) {
                    res.set_header("Retry-After", "1");
                    reply(res, 429, error("Generation queue is full.", "rate_limit_error"));
                    return;
                }
                if (!ticket->wait(req)) return;
                if constexpr (std::is_same_v<decltype(input), ResponseRequest>) {
                    // Codex otherwise adds prior reasoning to reported usage a second time.
                    if (input.echo["reasoning"]["context"] == "all_turns")
                        res.set_header("x-reasoning-included", "true");
                }
                if (!input.stream) {
                    complete(req, res, input, generate);
                    return;
                }
                res.set_header("Cache-Control", "no-cache");
                res.set_chunked_content_provider(
                    "text/event-stream",
                    [ticket, input = std::move(input), &generate, progress_interval](
                        size_t, httplib::DataSink& out) {
                        return stream(out, input, generate, progress_interval);
                    });
            } catch (const ContextWindowExceeded& e) {
                reply(res, 400, error(e));
            } catch (const std::invalid_argument& e) {
                reply(res, 400, error(e.what()));
            } catch (const Json::exception&) {
                reply(res, 400, error("Invalid JSON or field type."));
            } catch (...) {
                reply(res, 500, error("Generation failed.", "server_error"));
            }
        };
    };
    server.Post("/v1/chat/completions", handler(parse_chat));
    server.Post("/v1/responses", handler(parse_response_request));
    if (!server.listen("127.0.0.1", port)) {
        throw std::runtime_error("Could not listen on 127.0.0.1:" + std::to_string(port));
    }
}
} // namespace dotori
