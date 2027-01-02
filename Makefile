CXX = clang++
MODEL ?= models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf
MTP_NAME = mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
ifeq ($(MTP),off)
MTP_FLAGS = --no-mtp
else
MTP_FILE = $(MTP)
MTP_FLAGS = $(if $(MTP_FILE),--mtp "$(MTP_FILE)")
endif
PORT ?= 8080
PCRE_CFLAGS := $(shell pkg-config --cflags libpcre2-8)
PCRE_LIBS := $(shell pkg-config --libs libpcre2-8)
CPPFLAGS += -Iinclude -isystem .deps $(PCRE_CFLAGS)
CXXFLAGS += -O3 -g -std=c++20 -Wall -Wextra -MMD -MP
LDLIBS += -framework Foundation -framework Metal $(PCRE_LIBS)
HTTP_OBJS = build/http.o build/responses.o build/responses_request.o
ENGINE_OBJS = build/gguf.o build/tokenizer.o build/gpu.o build/nano.o
OBJS = build/main.o $(HTTP_OBJS) $(ENGINE_OBJS)
TESTS = build/memory_test build/compile build/core build/linear build/gguf_test build/http_fixture
.PHONY: all serve serve-mtp test test-model bench-quick bench clean
all: build/dotori

serve-mtp: MTP = models/$(MTP_NAME)
serve serve-mtp: build/dotori
	build/dotori serve --model "$(MODEL)" --port "$(PORT)" $(MTP_FLAGS) $(if $(MTP_TOKENS),--mtp-tokens "$(MTP_TOKENS)")

build .deps .deps/nlohmann:
	mkdir -p "$@"

# Third-party headers are downloaded once. They are not part of the inference engine.
.deps/httplib.h: | .deps
	curl -qfsSL --retry 3 https://raw.githubusercontent.com/yhirose/cpp-httplib/v0.73.0/httplib.h -o "$@.tmp"
	echo "e319edbd4013038d77ed4ed682f82f9c143a656da5cd06cd7546495da76a6363  $@.tmp" | shasum -a 256 -c -
	mv "$@.tmp" "$@"
.deps/nlohmann/json.hpp: | .deps/nlohmann
	curl -qfsSL --retry 3 https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp -o "$@.tmp"
	echo "aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63  $@.tmp" | shasum -a 256 -c -
	mv "$@.tmp" "$@"

# Ship the same catalog whether launched from the checkout or a background service.
build/codex_models.hpp: tools/codex-models.json | build
	{ echo 'namespace dotori { constexpr char codex_models[] = R"json('; cat $<; echo ')json"; }'; } > $@
build/http.o: CPPFLAGS += -Ibuild
build/http.o: .deps/httplib.h build/codex_models.hpp
$(HTTP_OBJS): .deps/nlohmann/json.hpp
build/%.o: src/%.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
build/gpu.o: src/gpu.mm | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fobjc-arc -c $< -o $@
build/dotori: $(OBJS)
	$(CXX) $^ $(LDLIBS) -o $@

build/compile build/core build/linear: build/%: tests/%.cpp build/gpu.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/gpu.o $(LDLIBS) -o $@
build/memory_test: tests/memory_test.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@
build/gguf_test: tests/gguf_test.cpp build/gguf.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/gguf.o $(LDLIBS) -o $@
build/tokenizer_test: tests/tokenizer_test.cpp build/tokenizer.o build/gguf.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/tokenizer.o build/gguf.o $(LDLIBS) -o $@
build/engine_test: tests/engine_test.cpp $(ENGINE_OBJS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(ENGINE_OBJS) $(LDLIBS) -o $@
build/http_fixture: tests/http_fixture.cpp $(HTTP_OBJS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(HTTP_OBJS) $(LDLIBS) -o $@

test: build/dotori $(TESTS)
	build/gguf_test
	build/memory_test
	build/compile kernels/iq_tables.metal kernels/linear.metal kernels/nano.metal
	build/core kernels/nano.metal
	build/linear kernels
	python3 tests/http_test.py build/http_fixture
	python3 tests/benchmark_test.py

test-model: build/tokenizer_test build/engine_test build/dotori
	test -n "$(MODEL)"
	build/tokenizer_test "$(MODEL)"
ifeq ($(MTP),)
	draft="$$(dirname "$(MODEL)")/$(MTP_NAME)"; \
	test -f "$$draft" || draft=; \
	build/engine_test "$(MODEL)" $${draft:+"$$draft"}
else
	build/engine_test "$(MODEL)" $(if $(MTP_FILE),"$(MTP_FILE)")
endif
	python3 tests/model_test.py build/dotori "$(MODEL)" $(MTP_FLAGS)

# Avoid overlapping GPU runs even with "make -j bench-quick bench".
ifeq ($(words $(filter bench bench-quick,$(MAKECMDGOALS))),2)
bench: bench-quick
endif
bench-quick: BENCH_MODE = --quick
bench-quick bench: build/dotori
	python3 tests/benchmark.py build/dotori "$(MODEL)" $(BENCH_MODE) $(BENCH_ARGS)
ifneq ($(MTP_FILE),)
	python3 tests/benchmark.py build/dotori "$(MODEL)" $(BENCH_MODE) --mtp "$(MTP_FILE)" $(BENCH_ARGS)
endif

clean:
	rm -rf build

-include $(wildcard build/*.d)
