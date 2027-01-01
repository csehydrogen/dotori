#include "responses.hpp"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <set>
#include <stdexcept>

namespace dotori {
namespace {
using Json = nlohmann::json;

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

Json parse(const std::string& text) {
    require(text.find('\0') == std::string::npos, "Invalid JSON.");
    return Json::parse(text, [](int depth, Json::parse_event_t, Json&) {
        require(depth <= 64, "JSON is nested too deeply.");
        return true;
    });
}

void fields(const Json& object, std::initializer_list<std::string_view> allowed) {
    require(object.is_object(), "Expected a JSON object.");
    for (const auto& field : object.items())
        if (std::find(allowed.begin(), allowed.end(), field.key()) == allowed.end())
            throw std::invalid_argument("Unsupported field: " + field.key().substr(0, 80));
}

std::string content(const Json& value) {
    if (value.is_string()) return value.get<std::string>();
    require(value.is_array() && !value.empty(), "Expected text or a nonempty array of text parts.");
    std::string result;
    for (const auto& part : value) {
        fields(part, {"type", "text", "annotations", "logprobs"});
        require(part.at("type") == "input_text" || part.at("type") == "output_text",
                "Only input_text and output_text are supported.");
        result += part.at("text").get_ref<const std::string&>();
    }
    return result;
}

std::string name(const Json& item, const char* key = "name") {
    auto s = item.at(key).get<std::string>();
    constexpr auto valid = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-";
    require(!s.empty() && s.size() <= 128 && s.find_first_not_of(valid) == std::string::npos,
            "Invalid function or namespace name.");
    return s;
}

std::string qualified(const Json& item) {
    return item.contains("namespace") && !item.at("namespace").is_null()
               ? name(item, "namespace") + "." + name(item)
               : name(item);
}

void input_messages(const Json& input, Request& request, bool current_turn, const auto& load_tools) {
    auto& messages = request.messages;
    if (input.is_string()) {
        messages.push_back({"user", input.get<std::string>()});
        return;
    }
    require(input.is_array() && !input.empty(), "Expected text or a nonempty input array.");
    // Tool results continue the current turn. Only a user message starts a new one.
    auto replay_from = input.begin();
    if (current_turn) {
        replay_from = std::find_if(input.rbegin(), input.rend(), [](const Json& item) {
            return item.value("type", "message") == "message" && item.value("role", "") == "user";
        }).base();
    }
    std::string reasoning;
    // A parallel batch may return results in any order. The tokenizer restores call order.
    std::set<std::string> seen;
    std::map<std::string, std::string> pending;
    for (auto pos = input.begin(); pos != input.end(); ++pos) {
        const auto& item = *pos;
        const auto type = item.value("type", "message");
        if (type == "reasoning") {
            fields(item, {"type", "id", "summary", "status", "content", "encrypted_content"});
            require(reasoning.empty() && pending.empty(), "Reasoning must start an assistant turn.");
            if (item.contains("status") && !item.at("status").is_null())
                require(item.at("status") == "completed", "Expected completed reasoning.");
            require(!item.contains("encrypted_content") || item.at("encrypted_content").is_null(),
                    "Encrypted reasoning is unsupported.");
            require(!item.contains("summary") || item.at("summary").is_null() ||
                        (item.at("summary").is_array() && item.at("summary").empty()),
                    "Reasoning summaries are unsupported.");
            const auto& parts = item.at("content");
            require(parts.is_array() && !parts.empty(), "Expected an array of reasoning text parts.");
            for (const auto& part : parts) {
                fields(part, {"type", "text"});
                const auto& text = part.at("text").get_ref<const std::string&>();
                require(part.at("type") == "reasoning_text" && !text.empty(),
                        "Expected nonempty reasoning_text.");
                reasoning += text;
            }
            continue;
        }
        if (type == "message") {
            fields(item, {"type", "role", "content", "id", "status", "phase"});
            require(pending.empty(), "Missing tool output before next message.");
            auto role = item.at("role").get<std::string>();
            if (role == "developer") role = "system";
            require(role == "system" || role == "user" || role == "assistant", "Unsupported input role.");
            messages.push_back({role, content(item.at("content"))});
        } else if (type == "function_call" || type == "tool_search_call") {
            require(pending.empty() || messages.back().role == "assistant",
                    "Finish the previous batch of function calls first.");
            auto id = item.at("call_id").get<std::string>();
            require(!id.empty() && seen.insert(id).second, "Expected a unique, nonempty call_id.");
            ToolCall call{id, {}, {}};
            if (type == "tool_search_call") {
                fields(item, {"type", "execution", "arguments", "call_id", "id", "status"});
                require(item.at("execution") == "client" && item.at("arguments").is_object() &&
                            item.value("status", "completed") == "completed",
                        "Expected a completed client tool search with object arguments.");
                call.name = "tool_search";
                call.arguments = item.at("arguments").dump();
                pending.emplace(id, "tool_search_output");
            } else {
                fields(item, {"type", "name", "namespace", "arguments", "call_id", "id", "status"});
                call.name = qualified(item);
                call.arguments = item.at("arguments").get<std::string>();
                require(valid_arguments(call.arguments), "Function arguments must encode a JSON object.");
                pending.emplace(id, "function_call_output");
            }
            // A leading reasoning item starts a distinct response, even if the
            // preceding response also ended with an assistant message.
            if (!reasoning.empty() || messages.empty() || messages.back().role != "assistant")
                messages.push_back({"assistant", ""});
            messages.back().tool_calls.push_back(std::move(call));
        } else if (type == "function_call_output" || type == "tool_search_output") {
            auto id = item.at("call_id").get<std::string>();
            auto it = pending.find(id);
            require(it != pending.end() && it->second == type, "Missing or mismatched call for tool output.");
            pending.erase(it);
            if (type == "tool_search_output") {
                fields(item, {"type", "call_id", "execution", "tools", "id", "status"});
                require(item.at("execution") == "client" && item.value("status", "completed") == "completed",
                        "Expected completed client tool search output.");
                messages.push_back({"tool", load_tools(item.at("tools")), {}, id});
            } else {
                fields(item, {"type", "call_id", "output", "id", "status"});
                messages.push_back({"tool", content(item.at("output")), {}, id});
            }
        } else {
            throw std::invalid_argument("Unsupported input item: " + type.substr(0, 80));
        }
        if (!reasoning.empty()) {
            // An interrupted stream can leave a completed reasoning item
            // without its assistant message. Never carry it into a later turn.
            if (messages.back().role == "assistant" && pos >= replay_from)
                messages.back().reasoning = std::move(reasoning);
            reasoning.clear();
        }
    }
    require(pending.empty(), "Missing tool output for a call.");
}

// Only Codex's explicit compaction marker can request an omitted catalog.
// Other clients may share prompt_cache_key across unrelated conversations.
void parse_tool_scope(const Json& body, Request& request) {
    if (!body.contains("client_metadata")) return;
    const auto& metadata = body.at("client_metadata");
    auto field = metadata.find("x-codex-turn-metadata");
    if (field == metadata.end() || !field->is_string()) return;
    const auto& text = field->get_ref<const std::string&>();
    if (text.size() > 16384) return;
    Json turn;
    try {
        turn = parse(text);
    } catch (const Json::exception&) {
        return;
    } catch (const std::invalid_argument&) {
        return;
    }
    if (!turn.contains("request_kind")) return;
    const auto& kind = turn.at("request_kind");
    if (kind != "turn" && kind != "compaction") return;
    for (const auto* key : {"installation_id", "session_id", "thread_id", "context_window_id"}) {
        auto it = turn.find(key);
        if (it == turn.end() || !it->is_string()) return;
        const auto& id = it->get_ref<const std::string&>();
        if (id.empty() || id.size() > 128 ||
            !std::all_of(id.begin(), id.end(), [](unsigned char c) { return c > 32 && c < 127; }))
            return;
        if (metadata.contains(key) && metadata.at(key) != id) return;
    }
    if (metadata.contains("x-codex-installation-id") &&
        metadata.at("x-codex-installation-id") != turn.at("installation_id"))
        return;
    if (kind == "compaction") {
        request.disable_tools = true;
        // Explicit definitions replace any previous catalog for this window.
        request.compaction = !body.contains("tools") || body.at("tools").empty();
    }
    request.tool_scope = ToolScope{turn.at("installation_id"), turn.at("session_id"), turn.at("thread_id"),
                                   turn.at("context_window_id")};
}

void parse_tools_and_input(const Json& body, ResponseRequest& result, bool current_turn) {
    auto& request = result.request;
    parse_tool_scope(body, request);
    const auto choice = body.contains("tool_choice") ? body.at("tool_choice") : Json("auto");
    if (choice.is_object()) {
        fields(choice, {"type", "name", "namespace"});
        require(choice.at("type") == "function", "Expected a function choice.");
        result.required = qualified(choice);
    } else if (choice == "required") {
        result.required = "*";
    } else {
        require(choice == "auto" || choice == "none", "Unsupported tool_choice.");
    }
    require(!request.disable_tools || result.required.empty(), "Compaction cannot require a tool.");
    if (choice == "none") request.disable_tools = true;

    Json specs = Json::array();
    std::map<std::string, const Json*> seen;
    bool client_search = false;
    auto add = [&](const Json& tool, const std::string& ns, Json* loaded) {
        const bool search = tool.at("type") == "tool_search";
        if (search) {
            fields(tool, {"type", "execution", "parameters", "description"});
            require(!loaded && ns.empty() && tool.at("execution") == "client",
                    "Only top-level client tool search is supported.");
            client_search = true;
        } else {
            fields(tool, {"type", "name", "parameters", "description", "strict", "defer_loading"});
            require(tool.at("type") == "function", "Expected a function tool.");
            require(!tool.value("strict", false), "Strict schema validation is unsupported.");
            require(!tool.value("defer_loading", false) || loaded, "Expected an already loaded function.");
        }
        auto fn = search ? "tool_search" : name(tool);
        auto key = ns.empty() ? fn : ns + "." + fn;
        auto parameters = tool.value("parameters", Json::object());
        require(parameters.is_object() && parameters.value("type", "object") == "object",
                "Function parameters must be an object schema.");
        auto description = tool.value("description", "");
        if (loaded) {
            // Compaction replays searches without enabling tools. Preserve the result
            // names, but keep historical schemas out of the current tool catalog.
            loaded->push_back(key);
            if (!client_search) return;
        }
        auto [prior, inserted] = seen.emplace(key, &tool);
        if (!inserted) {
            // Repeated searches may return the same function, but never replace a schema.
            require(loaded && *prior->second == tool, "Duplicate or conflicting function name.");
            return;
        }
        if (choice.is_object() && (search || key != result.required)) return;
        // Preserve the declared prompt prefix even when this turn has no callable tools.
        if (!request.disable_tools) result.tools.emplace(key, ResponseRequest::Tool{ns, fn, search});
        Json spec = {{"name", key}, {"description", description}, {"parameters", std::move(parameters)}};
        specs.push_back({{"type", "function"}, {"function", std::move(spec)}});
    };
    auto add_tools = [&](const Json& tools, Json* loaded) {
        require(tools.is_array(), "Expected a tools array.");
        for (const auto& tool : tools) {
            if (tool.at("type") == "web_search") {
                // Codex includes optional cached search even on a local gateway. There is no
                // hosted search backend here, so never offer this tool to the checkpoint.
                require(!loaded && (choice == "auto" || choice == "none") && tool.size() == 2 &&
                            tool.contains("external_web_access") && tool.at("external_web_access") == false,
                        "Hosted web search is unsupported.");
            } else if (tool.at("type") == "namespace") {
                fields(tool, {"type", "name", "description", "tools"});
                auto ns = name(tool);
                const auto& members = tool.at("tools");
                require(members.is_array() && !members.empty(), "Expected a nonempty namespace.");
                for (const auto& member : members)
                    add(member, ns, loaded);
            } else {
                add(tool, "", loaded);
            }
        }
    };
    if (body.contains("tools")) add_tools(body.at("tools"), nullptr);
    auto& messages = request.messages;
    const auto prefix = messages.size();
    input_messages(body.at("input"), request, current_turn, [&](const Json& tools) {
        // Put schemas in the checkpoint's normal tool catalog only once. The call result
        // tells the model which qualified names this particular search made available.
        Json loaded = Json::array();
        add_tools(tools, &loaded);
        return Json{{"loaded_tools", std::move(loaded)}}.dump();
    });
    require(messages.size() > prefix, "Input must include a message or call.");
    require(result.required.empty() || !result.tools.empty(), "tool_choice requires an available function.");
    if (!specs.empty()) request.tools_json = specs.dump();
    if (result.tools.empty()) {
        // A long history of tool use can elicit a progress update followed by
        // another call, even when the latest task is a text-only handoff.
        auto turn = messages.end();
        while (turn != messages.begin() && (turn - 1)->role == "user")
            --turn;
        if (turn != messages.end() &&
            std::any_of(messages.begin(), turn, [](const Message& m) { return !m.tool_calls.empty(); }))
            messages.insert(turn, Message{"system", "Tools are unavailable for this turn. Use the conversation "
                                                    "so far to deliver the complete requested result in your "
                                                    "next message. Do not just announce future work or claim "
                                                    "to have made new tool calls."});
    } else if (!result.required.empty()) {
        messages.insert(messages.begin() + prefix,
                        Message{"system", "Call an available function on this turn."});
    }
}
} // namespace

bool valid_arguments(const std::string& arguments) {
    try {
        return parse(arguments).is_object();
    } catch (const Json::exception&) {
        return false;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

void parse_sampling(const Json& body, Request& request) {
    if (body.contains("temperature")) {
        const auto& t = body.at("temperature");
        require(t.is_number() && t >= 0 && t <= 2, "Temperature must be between 0 and 2.");
        request.temperature = t.get<float>();
    }
    if (body.contains("min_p")) {
        const auto& p = body.at("min_p");
        require(p.is_number() && p >= 0 && p <= 1, "min_p must be between 0 and 1.");
        request.min_p = p.get<double>();
    }
    if (body.contains("top_p")) {
        const auto& p = body.at("top_p");
        require(p.is_number() && p == 1, "Only top_p=1 is supported.");
    }
}

ResponseRequest parse_response_request(const std::string& body) {
    auto j = parse(body);
    fields(j, {"model", "instructions", "input", "stream", "tools", "tool_choice", "parallel_tool_calls",
               "max_output_tokens", "temperature", "min_p", "top_p", "reasoning", "store",
               "previous_response_id", "text", "include", "prompt_cache_key", "metadata", "client_metadata"});
    require(j.at("model") == "dotori",
            "Expected model 'dotori'. For Codex, set this provider's model_catalog_url to the "
            "server's /v1/codex/models endpoint and select Dotori.");
    require(!j.value("store", false), "Response storage is unsupported. Set store=false.");
    require(!j.contains("previous_response_id") || j.at("previous_response_id").is_null(),
            "Replay prior input and output items instead of using previous_response_id.");
    ResponseRequest result;
    auto& request = result.request;
    result.stream = j.value("stream", false);
    request.parallel_tool_calls = j.value("parallel_tool_calls", true);
    if (j.contains("max_output_tokens")) {
        const auto& n = j.at("max_output_tokens");
        require(n.is_number_unsigned() && n.get<std::uint64_t>() >= 1 &&
                    n.get<std::uint64_t>() <= max_output_tokens,
                "max_output_tokens must be an integer from 1 to 262144.");
        request.max_tokens = n.get<int>();
    }
    parse_sampling(j, request);
    bool current_turn = false;
    if (j.contains("reasoning")) {
        const auto& r = j.at("reasoning");
        fields(r, {"effort", "summary", "context"});
        const auto context = r.value("context", "auto");
        require(context == "auto" || context == "all_turns" || context == "current_turn",
                "Unknown reasoning context.");
        current_turn = context == "current_turn";
        auto summary = r.value("summary", "auto");
        // Desktop requests summaries by default. Dotori returns the reasoning text.
        require(summary == "auto" || summary == "none" || summary == "concise" || summary == "detailed",
                "Unknown reasoning summary preference.");
        request.reasoning_effort = r.value("effort", "low");
        // Match client effort presets to the three levels in the checkpoint template.
        auto& effort = request.reasoning_effort;
        if (effort == "none" || effort == "minimal" || effort == "medium") effort = "low";
        if (effort == "xhigh") effort = "max";
        require(effort == "low" || effort == "high" || effort == "max", "Unknown reasoning effort.");
    }
    if (j.contains("text")) {
        const auto& text = j.at("text");
        fields(text, {"format"});
        if (text.contains("format")) {
            fields(text.at("format"), {"type"});
            require(text.at("format").at("type") == "text", "Only plain text output is supported.");
        }
    }
    for (const auto* key : {"metadata", "client_metadata"})
        require(!j.contains(key) || j.at(key).is_object(), "Expected a metadata object.");
    require(!j.contains("prompt_cache_key") || j.at("prompt_cache_key").is_string(),
            "Expected a string prompt_cache_key.");
    if (j.contains("include")) {
        // Codex sends this hint even when replaying plaintext reasoning.
        require(j.at("include").is_array(), "Expected an include array.");
        for (const auto& item : j.at("include"))
            require(item == "reasoning.encrypted_content", "Unsupported include item.");
    }
    if (j.contains("instructions") && !j.at("instructions").is_null())
        request.messages.push_back({"system", j.at("instructions").get<std::string>()});
    parse_tools_and_input(j, result, current_turn);
    request.default_compaction_limit = request.compaction && !j.contains("max_output_tokens");
    if (!request.tools_json.empty()) {
        // The checkpoint inserts the tool catalog before the first user turn.
        require(std::any_of(request.messages.begin(), request.messages.end(),
                            [](const Message& m) { return m.role == "user"; }),
                "Input with tool definitions must include a user message.");
    }
    result.echo = {{"tools", Json::array()},
                   {"tool_choice", "auto"},
                   {"instructions", nullptr},
                   {"metadata", Json::object()},
                   {"reasoning", {{"effort", request.reasoning_effort}}},
                   {"temperature", request.temperature},
                   {"min_p", request.min_p},
                   {"top_p", 1.0},
                   {"max_output_tokens", request.max_tokens},
                   {"parallel_tool_calls", request.parallel_tool_calls}};
    for (const char* key : {"tools", "tool_choice", "instructions", "metadata", "reasoning", "text"})
        if (j.contains(key)) result.echo[key] = std::move(j.at(key));
    result.echo["reasoning"]["context"] = current_turn ? "current_turn" : "all_turns";
    return result;
}
} // namespace dotori
