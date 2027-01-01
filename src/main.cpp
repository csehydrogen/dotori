#include "dotori/http.hpp"
#include "dotori/nano.hpp"
#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
unsigned number(std::string_view text) {
    unsigned n;
    auto [p, ec] = std::from_chars(text.data(), text.data() + text.size(), n);
    if (ec != std::errc{} || p != text.data() + text.size() || n == 0)
        throw std::invalid_argument("expected a positive number");
    return n;
}
double sampling_value(std::string_view key, std::string_view text, unsigned max) {
    double value;
    auto [p, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || p != text.data() + text.size() || !(value >= 0 && value <= max))
        throw std::invalid_argument(std::string(key) + " must be 0.." + std::to_string(max));
    return value;
}
void usage() {
    std::cout << "dotori serve --model FILE [--port 8080] [--slots 3] [--no-cache]\n"
                 "dotori run --model FILE --prompt TEXT [--max-tokens 262144] [--effort low|high|max]\n"
                 "           [--temperature 1] [--min-p 0.005]\n"
                 "Options: --mtp FILE --ctx 1048576 --batch 32 --kernels kernels\n";
}
} // namespace
int main(int argc, char** argv) try {
    if (argc < 2 || std::string_view(argv[1]) == "--help") {
        usage();
        return argc < 2 ? 2 : 0;
    }
    std::string_view cmd = argv[1];
    if (cmd != "serve" && cmd != "run") throw std::invalid_argument("use serve or run");
    dotori::Options opt;
    opt.cache = cmd == "serve";
    if (cmd == "serve") opt.slots = 3;
    dotori::Request req;
    unsigned port = 8080;
    for (int i = 2; i < argc;) {
        std::string_view key = argv[i++];
        if (key == "--no-cache" && cmd == "serve") {
            opt.cache = false;
            continue;
        }
        if (i >= argc) throw std::invalid_argument("missing option value");
        const char* v = argv[i++];
        if (key == "--model")
            opt.model = v;
        else if (key == "--mtp")
            opt.mtp = v;
        else if (key == "--kernels")
            opt.kernels = v;
        else if (key == "--ctx")
            opt.context = number(v);
        else if (key == "--batch")
            opt.batch = number(v);
        else if (key == "--port" && cmd == "serve")
            port = number(v);
        else if (key == "--slots" && cmd == "serve")
            opt.slots = number(v);
        else if (key == "--prompt" && cmd == "run")
            req.messages.push_back({"user", v});
        else if (key == "--max-tokens" && cmd == "run") {
            unsigned limit = number(v);
            if (limit > dotori::max_output_tokens)
                throw std::invalid_argument("--max-tokens must be 1..262144");
            req.max_tokens = int(limit);
        } else if (key == "--effort" && cmd == "run")
            req.reasoning_effort = v;
        else if (key == "--temperature" && cmd == "run")
            req.temperature = float(sampling_value(key, v, 2));
        else if (key == "--min-p" && cmd == "run")
            req.min_p = sampling_value(key, v, 1);
        else
            throw std::invalid_argument("unknown option " + std::string(key));
    }
    if (port > 65535 || opt.model.empty() || (cmd == "run" && req.messages.empty())) {
        usage();
        return 2;
    }
    dotori::Nano model(opt);
    if (cmd == "serve") {
        std::cerr << "Starting dotori on http://127.0.0.1:" << port << "\n";
        dotori::serve(
            int(port), [&](const auto& r, const auto& sink) { return model.generate(r, sink); }, opt.slots,
            model.context_limit());
    } else {
        dotori::Sink sink{[](auto part) {
            std::cout << part << std::flush;
            return true;
        }};
        model.generate(req, sink);
        std::cout << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << "dotori: " << e.what() << '\n';
    return 1;
}
