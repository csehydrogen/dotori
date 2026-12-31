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

void input_messages(const Json& input, Request& request) {
    auto& messages = request.messages;
    if (input.is_string()) {
        messages.push_back({"user", input.get<std::string>()});
        return;
    }
    require(input.is_array() && !input.empty(), "Expected text or a nonempty input array.");
    // A parallel batch may return results in any order. The tokenizer restores call order.
    std::set<std::string> seen, pending;
    for (const auto& item : input) {
        const auto type = item.value("type", "message");
        if (type == "message") {
            fields(item, {"type", "role", "content", "id", "status", "phase"});
            require(pending.empty(), "Missing function_call_output before next message.");
            auto role = item.at("role").get<std::string>();
            if (role == "developer") role = "system";
            require(role == "system" || role == "user" || role == "assistant", "Unsupported input role.");
            messages.push_back({role, content(item.at("content"))});
        } else if (type == "function_call") {
            fields(item, {"type", "name", "namespace", "arguments", "call_id", "id", "status"});
            require(pending.empty() || messages.back().role == "assistant",
                    "Finish the previous batch of function calls first.");
            auto id = item.at("call_id").get<std::string>();
            require(!id.empty() && seen.insert(id).second, "Expected a unique, nonempty call_id.");
            pending.insert(id);
            auto args = item.at("arguments").get<std::string>();
            require(valid_arguments(args), "Function arguments must encode a JSON object.");
            if (messages.empty() || messages.back().role != "assistant")
                messages.push_back({"assistant", ""});
            messages.back().tool_calls.push_back({id, qualified(item), std::move(args)});
        } else if (type == "function_call_output") {
            fields(item, {"type", "call_id", "output", "id", "status"});
            auto id = item.at("call_id").get<std::string>();
            require(pending.erase(id) == 1, "Unexpected or duplicate function_call_output call_id.");
            messages.push_back({"tool", content(item.at("output")), {}, id});
        } else {
            throw std::invalid_argument("Unsupported input item: " + type.substr(0, 80));
        }
    }
    require(pending.empty(), "Missing function_call_output for a function call.");
}

void parse_tools(const Json& body, ResponseRequest& result) {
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

    Json specs = Json::array();
    std::set<std::string> seen;
    auto add = [&](const Json& tool, const std::string& ns) {
        fields(tool, {"type", "name", "parameters", "description", "strict", "defer_loading"});
        require(tool.at("type") == "function", "Only function tools are supported.");
        require(!tool.value("strict", false), "Strict schema validation is unsupported.");
        require(!tool.value("defer_loading", false), "Deferred tools are unsupported.");
        auto fn = name(tool);
        auto key = ns.empty() ? fn : ns + "." + fn;
        require(seen.insert(key).second, "Duplicate function name.");
        auto parameters = tool.value("parameters", Json::object());
        require(parameters.is_object() && parameters.value("type", "object") == "object",
                "Function parameters must be an object schema.");
        auto description = tool.value("description", "");
        if (choice == "none" || (choice.is_object() && key != result.required)) return;
        result.tools.emplace(key, std::pair{ns, fn});
        Json spec = {{"name", key}, {"description", description}, {"parameters", std::move(parameters)}};
        specs.push_back({{"type", "function"}, {"function", std::move(spec)}});
    };
    if (body.contains("tools")) {
        const auto& tools = body.at("tools");
        require(tools.is_array(), "Expected a tools array.");
        for (const auto& tool : tools) {
            if (tool.at("type") == "namespace") {
                fields(tool, {"type", "name", "description", "tools"});
                auto ns = name(tool);
                const auto& members = tool.at("tools");
                require(members.is_array() && !members.empty(), "Expected a nonempty namespace.");
                for (const auto& member : members)
                    add(member, ns);
            } else {
                add(tool, "");
            }
        }
    }
    require(result.required.empty() || !specs.empty(), "tool_choice requires an available function.");
    if (specs.empty()) return;
    result.request.tools_json = specs.dump();
    std::string guidance;
    if (!result.required.empty()) guidance = "Call an available function on this turn.";
    if (!result.parallel) guidance += " Make at most one function call on this turn.";
    if (!guidance.empty()) result.request.messages.push_back({"system", std::move(guidance)});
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

ResponseRequest parse_response_request(const std::string& body) {
    auto j = parse(body);
    fields(j, {"model", "instructions", "input", "stream", "tools", "tool_choice", "parallel_tool_calls",
               "max_output_tokens", "temperature", "reasoning", "store", "previous_response_id", "text",
               "include", "prompt_cache_key", "metadata", "client_metadata"});
    require(j.at("model") == "dotori", "Expected model 'dotori'.");
    require(!j.value("store", false), "Response storage is unsupported. Set store=false.");
    require(!j.contains("previous_response_id") || j.at("previous_response_id").is_null(),
            "Replay prior input and output items instead of using previous_response_id.");
    ResponseRequest result;
    auto& request = result.request;
    result.stream = j.value("stream", false);
    result.parallel = j.value("parallel_tool_calls", true);
    if (j.contains("max_output_tokens")) {
        const auto& n = j.at("max_output_tokens");
        require(n.is_number_unsigned() && n.get<std::uint64_t>() >= 1 && n.get<std::uint64_t>() <= 32768,
                "max_output_tokens must be an integer from 1 to 32768.");
        request.max_tokens = n.get<int>();
    }
    if (j.contains("temperature")) {
        const auto& t = j.at("temperature");
        require(t.is_number() && t >= 0 && t <= 2, "Temperature must be between 0 and 2.");
        request.temperature = t.get<float>();
    }
    if (j.contains("reasoning")) {
        const auto& r = j.at("reasoning");
        fields(r, {"effort", "summary"});
        auto summary = r.value("summary", "auto");
        // Desktop requests summaries by default. Dotori never emits hidden reasoning.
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
    // Codex sends these hints even for stateless requests. There are no cached or exported reasoning items.
    for (const auto* key : {"metadata", "client_metadata"})
        require(!j.contains(key) || j.at(key).is_object(), "Expected a metadata object.");
    require(!j.contains("prompt_cache_key") || j.at("prompt_cache_key").is_string(),
            "Expected a string prompt_cache_key.");
    if (j.contains("include")) {
        require(j.at("include").is_array(), "Expected an include array.");
        for (const auto& item : j.at("include"))
            require(item == "reasoning.encrypted_content", "Unsupported include item.");
    }
    if (j.contains("instructions") && !j.at("instructions").is_null())
        request.messages.push_back({"system", j.at("instructions").get<std::string>()});
    parse_tools(j, result);
    input_messages(j.at("input"), request);
    if (!request.tools_json.empty()) {
        // The checkpoint inserts the tool catalog before the first user turn.
        require(std::any_of(request.messages.begin(), request.messages.end(),
                            [](const Message& m) { return m.role == "user"; }),
                "Tool-enabled input must include a user message.");
    }
    result.echo = {{"tools", Json::array()},
                   {"tool_choice", "auto"},
                   {"instructions", nullptr},
                   {"metadata", Json::object()},
                   {"reasoning", {{"effort", request.reasoning_effort}}},
                   {"temperature", request.temperature},
                   {"max_output_tokens", request.max_tokens},
                   {"parallel_tool_calls", result.parallel}};
    for (const char* key : {"tools", "tool_choice", "instructions", "metadata", "reasoning", "text"})
        if (j.contains(key)) result.echo[key] = std::move(j.at(key));
    return result;
}
} // namespace dotori
