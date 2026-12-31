// Scalar references for the fixed NemoChonk Nano graph. No GGUF file needed.
#include "dotori/gpu.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace dotori;
using U = std::uint32_t;

namespace {
constexpr U rows = 3;
std::mt19937 rng(1205);
float sample() {
    return (int(rng() % 65537) - 32768) / 32768.f;
}

template <typename T = float> struct Array {
    Buffer buf;
    T* data;
    U size;

    Array(GPU& gpu, U n) : buf(gpu.allocate(n * sizeof(T))), data(static_cast<T*>(gpu.host(buf))), size(n) {
        if constexpr (std::is_same_v<float, T>)
            std::generate_n(data, n, sample);
        else
            std::fill_n(data, n, std::numeric_limits<T>::max());
    }
    T& operator[](U i) const { return data[i]; }
    operator Arg() const { return buf; }
    Arg row(U t) const { return buf.slice(t * buf.bytes / rows, buf.bytes / rows); }
};

double worst = 0;
void check(const char* name, U i, double got, double want, double tolerance = 2e-5) {
    const double err = std::abs(got - want) / std::max(1., std::abs(want));
    if (!(err <= tolerance)) {
        std::cerr << name << "[" << i << "] got " << got << ", expected " << want << "\n";
        throw std::runtime_error("Metal output differs from scalar reference");
    }
    worst = std::max(worst, err);
}

double sigmoid(double x) {
    return 1. / (1. + std::exp(-x));
}

void residual(GPU& g) {
    constexpr U d = 3072, n = rows * d;
    Array x(g, n), s(g, 3 * n), w(g, 3), mix(g, 9), update(g, n), gamma(g, d), out(g, n);
    g.launch("hc_init", {n / 256}, 256, {x, s});
    g.finish();
    for (U i = 0; i < 3 * n; ++i)
        check("hc_init", i, s[i], x[i / 3], 0);

    // Use distinct channels so a transposed or in-place mixing error is visible.
    std::generate_n(s.data, s.size, sample);
    std::vector<float> before(s.data, s.data + s.size);
    g.launch("hc_write", {n / 256}, 256, {s, mix, w, update});
    g.launch("hc_read", {rows}, 256, {s, w, gamma, out});
    g.finish();
    for (U t = 0; t < rows; ++t) {
        double sum = 0;
        std::vector<double> ref(d);
        for (U j = 0; j < d; ++j) {
            U i = t * d + j;
            for (U c = 0; c < 3; ++c) {
                double y = double(w[c]) * update[i];
                for (U k = 0; k < 3; ++k)
                    y += double(before[3 * i + k]) * mix[3 * c + k];
                check("hc_write", 3 * i + c, s[3 * i + c], y);
                ref[j] += w[c] * y;
            }
            sum += ref[j] * ref[j];
        }
        for (U j = 0; j < d; ++j)
            check("hc_read", t * d + j, out[t * d + j], ref[j] * gamma[j] / std::sqrt(sum / d + 1e-5));
    }
    Array concat(g, 2 * n);
    g.launch("concat_pair", {n / 256}, 256, {x, update, concat});
    g.launch("sum_rows2", {n / 256}, 256, {x, update, out});
    g.launch("sqrelu", {n / 256}, 256, {out});
    g.finish();
    for (U i = 0; i < n; ++i) {
        U p = (i / d) * 2 * d + i % d;
        check("concat_pair", p, concat[p], x[i], 0);
        check("concat_pair", p + d, concat[p + d], update[i], 0);
        double a = 16 * std::tanh(std::max(0., double(x[i]) + update[i]) / 16);
        check("sum + sqrelu", i, out[i], a * a);
    }
}

void norm(GPU& g) {
    for (U d : {128u, 3072u})
        for (U center : {0u, 1u}) {
            Array x(g, rows * d), w(g, d), bias(g, d), y(g, rows * d);
            std::fill_n(x.data, d, 0.f);
            g.launch("norm_rows", {rows}, 256, {x, w, bias, y, Arg(d, center)});
            g.finish();
            for (U t = 0; t < rows; ++t) {
                auto p = x.data + t * d;
                double mean = center ? std::accumulate(p, p + d, 0.) / d : 0.;
                double ss = 0;
                for (U k = 0; k < d; ++k)
                    ss += (p[k] - mean) * (p[k] - mean);
                double rms = std::sqrt(ss / d + (center ? 1e-6 : 1e-5));
                for (U k = 0; k < d; ++k)
                    check("norm_rows", t * d + k, y[t * d + k],
                          (p[k] - mean) * w[k] / rms + (center ? bias[k] : 0));
            }
        }
}

void moe(GPU& g) {
    Array logits(g, rows * 512), bias(g, 512), weights(g, rows * 10), x(g, rows * 10 * 768),
        out(g, rows * 768);
    Array<U> ids(g, rows * 10);
    // The two lane-local candidates can both win. For the first row all
    // uncorrected scores tie, so selecting with bias and weighting without it matter.
    std::fill_n(logits.data, 512, 0.f);
    // Exercise the denominator floor with ten tiny but nonzero scores.
    std::fill_n(logits.data + 512, 512, -15.f);
    bias[17] = bias[273] = 2;
    g.launch("route10", {rows}, 256, {logits, bias, ids, weights});
    g.launch("merge10", {rows * 3}, 256, {x, weights, out});
    g.finish();
    for (U t = 0; t < rows; ++t) {
        std::vector<U> rank(512);
        std::iota(rank.begin(), rank.end(), 0u);
        auto score = [&](U j) { return sigmoid(logits[t * 512 + j]); };
        std::stable_sort(rank.begin(), rank.end(),
                         [&](U a, U b) { return score(a) + bias[a] > score(b) + bias[b]; });
        double sum = 0;
        for (U j = 0; j < 10; ++j) {
            check("route10.id", t * 10 + j, ids[t * 10 + j], rank[j], 0);
            sum += score(rank[j]);
        }
        double scale[10];
        for (U j = 0; j < 10; ++j) {
            scale[j] = 3.16 * score(rank[j]) / std::max(sum, 0x1p-14);
            check("route10.weight", t * 10 + j, weights[t * 10 + j], scale[j]);
        }
        for (U k = 0; k < 768; ++k) {
            double ref = 0;
            for (U j = 0; j < 10; ++j)
                ref += x[(t * 10 + j) * 768 + k] * scale[j];
            check("merge10", t * 768 + k, out[t * 768 + k], ref);
        }
    }
}

constexpr U width = 16896, heads = 24, channels = heads * 64, state_size = channels * 128;

void conv(GPU& g) {
    Array q(g, rows * 3072), k(g, rows * 9216), v(g, rows * 4608), filter(g, 4 * width);
    Array state(g, 3 * width), saved(g, 3 * width), outputs(g, rows * width), split(g, rows * width);
    Array step(g, 3 * width);
    g.launch("causal_conv", {width / 256}, 256, {q, k, v, filter, state, outputs, Arg(rows, 0, 1, 0), saved});
    for (U t = 0; t < rows; ++t) {
        g.launch("causal_conv", {width / 256}, 256,
                 {q.row(t), k.row(t), v.row(t), filter, step, split.row(t), Arg(1, t != 0, 0, 0), saved});
    }
    g.finish();
    for (U i = 0; i < width; ++i) {
        double hist[4] = {};
        for (U t = 0; t < rows; ++t) {
            hist[3] = i < 3072    ? q[t * 3072 + i]
                      : i < 12288 ? k[t * 9216 + i - 3072]
                                  : v[t * 4608 + i - 12288];
            double a = std::inner_product(hist, hist + 4, filter.data + 4 * i, 0.);
            U p = t * width + i;
            check("causal_conv", p, outputs[p], a * sigmoid(a));
            check("causal_conv.step", p, split[p], outputs[p]);
            for (U j = 0; j < 3; ++j) {
                hist[j] = hist[j + 1];
                if (!t) check("conv.saved", i * 3 + j, saved[i * 3 + j], hist[j], 0);
            }
        }
        for (U j = 0; j < 3; ++j) {
            check("conv.state", i * 3 + j, state[i * 3 + j], hist[j], 0);
            check("conv.step.state", i * 3 + j, step[i * 3 + j], hist[j], 0);
        }
    }
    // Include a low-norm query where the stabilizer changes the scale.
    for (U j = 0; j < 128; ++j) outputs[j] = split[j] = 1.e-4f;
    // Only the Q and K heads get normalized. V must not be touched.
    g.launch("head_l2", {rows * 96 * 32 / 256}, 256, {outputs});
    g.finish();
    for (U t = 0; t < rows; ++t)
        for (U h = 0; h < width / 128; ++h) {
            U p = t * width + h * 128;
            double ss = 0;
            for (U j = 0; j < 128; ++j)
                ss += double(split[p + j]) * split[p + j];
            double length = h < 96 ? std::sqrt(ss + 1e-6) : 1.;
            for (U j = 0; j < 128; ++j)
                check("head_l2", p + j, outputs[p + j], split[p + j] / length);
        }
}

void delta(GPU& g) {
    Array f(g, rows * width), alpha(g, rows * heads), beta(g, rows * 3 * heads), a(g, heads), dt(g, heads);
    Array gate(g, rows * channels), state(g, state_size), step(g, state_size), saved(g, state_size);
    Array out(g, rows * channels), split(g, rows * channels);
    for (U h = 0; h < heads; ++h)
        a[h] = -std::abs(a[h]);
    // Normalize the synthetic keys and queries independently of head_l2.
    for (U t = 0; t < rows; ++t)
        for (U h = 0; h < 96; ++h) {
            auto p = f.data + t * width + h * 128;
            double norm = std::sqrt(std::inner_product(p, p + 128, p, 0.));
            for (U j = 0; j < 128; ++j)
                p[j] /= norm;
        }
    constexpr Grid grid{state_size / (4 * 256)};
    std::vector<double> ref(state.data, state.data + state_size);
    std::copy_n(state.data, state_size, step.data);
    g.launch("delta_product", grid, 256,
             {f, alpha, beta, a, dt, state, gate, out, Arg(rows, 1, 1, 0), saved});
    for (U t = 0; t < rows; ++t) {
        g.launch("delta_product", grid, 256,
                 {f.row(t), alpha.row(t), beta.row(t), a, dt, step, gate.row(t), split.row(t),
                  Arg(1, 1, 0, 0), saved});
    }
    g.finish();
    auto advance = [&](U t, const float* output, const float* snapshot) {
        for (U r = 0; r < channels; ++r) {
            U h = r / 64;
            double* s = ref.data() + r * 128;
            double z = alpha[t * heads + h] + double(dt[h]);
            double decay = std::exp(a[h] * std::log1p(std::exp(z)));
            for (U j = 0; j < 128; ++j)
                s[j] *= decay;
            for (U b = 0; b < 3; ++b) {
                U head = b * heads + h;
                auto key = f.data + t * width + 3072 + head * 128;
                double value = f[t * width + 12288 + head * 64 + r % 64];
                double error = value - std::inner_product(s, s + 128, key, 0.);
                double correction = sigmoid(beta[t * 72 + head]) * error;
                for (U j = 0; j < 128; ++j)
                    s[j] += key[j] * correction;
            }
            double read = std::inner_product(s, s + 128, f.data + t * width + h * 128, 0.);
            double zgate = gate[t * channels + r];
            check("delta_product.out", t * channels + r, output[r],
                  read * zgate * sigmoid(zgate) / std::sqrt(128.));
            if (snapshot)
                for (U j = 0; j < 128; ++j)
                    check("delta_product.state", r * 128 + j, snapshot[r * 128 + j], s[j]);
        }
    };
    for (U t = 0; t < rows; ++t) {
        advance(t, out.data + t * channels, t == 0 ? saved.data : t + 1 == rows ? state.data : nullptr);
        for (U j = t * channels; j < (t + 1) * channels; ++j)
            check("delta_product.step", j, split[j], out[j]);
    }
    for (U i = 0; i < state_size; ++i)
        check("delta_product.step.state", i, step[i], state[i]);

    // Replay from the accepted prefix after discarding two speculative rows.
    for (U t = 1; t < rows; ++t)
        g.launch("delta_product", grid, 256,
                 {f.row(t), alpha.row(t), beta.row(t), a, dt, saved, gate.row(t), split.row(t),
                  Arg(1, 1, 0, 0), step});
    g.finish();
    for (U i = 0; i < state_size; ++i)
        check("delta_product.replay", i, saved[i], state[i]);

    // Fresh context with poisoned state, exactly one update.
    std::fill(ref.begin(), ref.end(), 0.);
    g.launch("delta_product", grid, 256, {f, alpha, beta, a, dt, state, gate, out, Arg(1, 0, 0, 0), saved});
    g.finish();
    advance(0, out.data, state.data);
}
// Check the lightning indexer independently of top-k so floating-point
// differences near the cutoff cannot conceal a tie-breaking error.
void attention(GPU& g, U offset) {
    const U stride = offset + rows;
    Array iq(g, rows * 4 * 128), ik(g, stride * 128), gates(g, rows * 4), score(g, rows * stride);
    std::fill_n(score.data, score.size, -999.f);
    g.launch("index_scores", {(stride + 7) / 8, rows}, 256, {iq, ik, gates, score, Arg(offset, stride)});
    g.finish();
    for (U t = 0; t < rows; ++t) {
        for (U k = 0; k < stride; ++k) {
            U pos = t * stride + k;
            if (k > offset + t) {
                check("index_scores.future", pos, score[pos], -999., 0);
                continue;
            }
            double sum = 0;
            for (U h = 0; h < 4; ++h) {
                auto q = iq.data + (t * 4 + h) * 128;
                double d = std::inner_product(q, q + 128, ik.data + k * 128, 0.);
                sum += std::max(0., d) * gates[t * 4 + h];
            }
            check("index_scores", pos, score[pos], sum);
            // All tied, large tie groups at a negative cutoff, and unique scores.
            score[pos] = !t ? 1.f : t == 1 ? float((k * 11) % 17) - 12.f : -float(k ^ 127);
        }
    }
    Array<U> chosen(g, rows * 2048);
    g.launch("select_keys", {rows}, 256, {score, chosen, Arg(offset, stride)});
    g.finish();
    std::vector<std::vector<U>> selected(rows);
    for (U t = 0; t < rows; ++t) {
        auto& keys = selected[t];
        keys.resize(offset + t + 1);
        std::iota(keys.begin(), keys.end(), 0u);
        if (keys.size() <= 2048) continue;
        auto p = score.data + t * stride;
        std::stable_sort(keys.begin(), keys.end(), [&](U a, U b) { return p[a] > p[b]; });
        keys.resize(2048);
        // Attention is permutation invariant. Compare the exact set of key
        // indices, including lowest-position wins on tied scores.
        std::sort(keys.begin(), keys.end());
        auto start = chosen.data + t * 2048;
        std::vector<U> actual(start, start + 2048);
        std::sort(actual.begin(), actual.end());
        for (U i = 0; i < 2048; ++i)
            check("select_keys", t * 2048 + i, actual[i], keys[i], 0);
    }

    Array q(g, rows * 16 * 256), keys(g, stride * 256), values(g, stride * 256), out(g, q.size);
    g.launch("causal_mqa", {16, rows}, 256, {q, keys, values, chosen, out, offset});
    g.finish();
    for (U t = 0; t < rows; ++t)
        for (U h = 0; h < 16; ++h) {
            const U base = (16 * t + h) * 256;
            auto query = q.data + base;
            std::vector<double> logits;
            for (U j : selected[t])
                logits.push_back(std::inner_product(query, query + 256, keys.data + 256 * j, 0.) / 16.);
            double peak = *std::max_element(logits.begin(), logits.end());
            double denom = 0, accum[256] = {};
            for (U i = 0; i < logits.size(); ++i) {
                double weight = std::exp(logits[i] - peak);
                denom += weight;
                auto v = values.data + 256 * selected[t][i];
                for (U j = 0; j < 256; ++j)
                    accum[j] += weight * v[j];
            }
            for (U j = 0; j < 256; ++j)
                check("causal_mqa", base + j, out[base + j], accum[j] / denom);
        }
}

void batched_attention(GPU& g) {
    constexpr U context = 3072, dim = 16 * 256;
    constexpr U pos[rows] = {37, 2179, context - 1};
    Array q(g, rows * dim), single(g, q.size), batch(g, q.size);
    Array keys(g, rows * context * 256), values(g, keys.size);
    Array<U> chosen(g, rows * 2048);
    // A short dense sequence and two sparse sequences with distinct KV and selected keys.
    for (U t = 0; t < rows; ++t) {
        for (U i = 0; i < 2048; ++i)
            chosen[t * 2048 + i] = (pos[t] + context - i) % context;
        g.launch("causal_mqa", {16}, 256,
                 {q.row(t), keys.row(t), values.row(t), chosen.row(t), single.row(t), pos[t]});
    }
    g.finish();
    for (U n : {2u, 3u}) {
        std::fill_n(batch.data, batch.size, -5.f);
        g.launch("batched_mqa", {16, n}, 256,
                 {q, chosen, batch, Arg(pos[0], pos[1], pos[2], 0), keys.row(0), values.row(0), keys.row(1),
                  values.row(1), keys.row(2), values.row(2)});
        g.finish();
        for (U i = 0; i < batch.size; ++i)
            check("batched_mqa", i, batch[i], i < n * dim ? single[i] : -5.f, 0);
    }
}

void head_norm(GPU& g) {
    Array x(g, rows * 1536), w(g, 1536);
    for (U i = 0; i < x.size; i++)
        x[i] *= (1 + (i / 64) % 24);
    std::vector<float> input(x.data, x.data + x.size);
    g.launch("gdp_rms", {rows * 3}, 256, {x, w});
    g.finish();
    for (U a = 0; a < x.size; a += 64) {
        double sum = 0;
        for (U j = 0; j < 64; j++)
            sum += double(input[a + j]) * input[a + j];
        for (U j = 0; j < 64; j++)
            check("gdp_rms", a + j, x[a + j], input[a + j] * w[(a + j) % 1536] / std::sqrt(sum / 64 + 1e-5));
    }
}

void greedy(GPU& g) {
    constexpr U vocab = 262144;
    Array logits(g, vocab * rows);
    Array<U> blocks(g, rows * 1024), tokens(g, rows);
    // Within-block ties, across-block ties, and uniformly negative scores.
    logits[37] = logits[49] = logits[vocab - 1] = 4;
    logits[2 * vocab - 1] = 9;
    std::fill_n(logits.data + 2 * vocab, vocab, -15.f);
    g.launch("best_block", {rows * 1024}, 256, {logits, blocks});
    g.launch("best_token", {rows}, 256, {logits, blocks, tokens});
    g.finish();
    for (U i = 0; i < rows * 1024; ++i) {
        auto p = logits.data + i * 256;
        check("best_block", i, blocks[i], std::max_element(p, p + 256) - logits.data, 0);
    }
    for (U t = 0; t < rows; ++t) {
        auto p = logits.data + t * vocab;
        check("best_token", t, tokens[t], std::max_element(p, p + vocab) - p, 0);
    }
    std::fill_n(logits.data, vocab, std::numeric_limits<float>::quiet_NaN());
    g.launch("best_block", {1024}, 256, {logits, blocks});
    g.launch("best_token", {1}, 256, {logits, blocks, tokens});
    g.finish();
    if (tokens[0] != UINT32_MAX) throw std::runtime_error("invalid logits became a valid token");
}

void failed_batch(GPU& g) {
    Array x(g, 1), abandoned(g, 1), next(g, 1);
    x[0] = 2;
    abandoned[0] = next[0] = 0;
    g.launch("sum_rows2", {1}, 1, {x, x, abandoned});
    try {
        g.launch("sum_rows2", {0}, 1, {x, x, abandoned});
        throw std::runtime_error("invalid grid was accepted");
    } catch (const std::invalid_argument&) {
        // The earlier write must be discarded along with the invalid launch.
    }
    g.launch("sum_rows2", {1}, 1, {x, x, next});
    g.finish();
    check("abandoned write", 0, abandoned[0], 0, 0);
    check("next write", 0, next[0], 4, 0);
}

void sampling(GPU& g) {
    constexpr U vocab = 262144, seed = 1205;
    Array logits(g, vocab);
    Array<U> blocks(g, 1024), token(g, 1);
    std::vector<double> ref(vocab);
    for (float temperature : {0.5f, 1.5f}) {
        // Token 37 wins cold and the largest Gumbel draw wins hot, both by over one logit.
        std::fill_n(logits.data, vocab, 0.f);
        logits[37] = 10;
        for (U i = 0; i < vocab; ++i) {
            U x = seed + i * 747796405u;
            x = ((x >> ((x >> 28) + 4)) ^ x) * 277803737u;
            x ^= x >> 22;
            double u = ((x >> 9) + 0.5) / (1u << 23);
            double gumbel = -std::log(-std::log(u));
            ref[i] = logits[i] + temperature * gumbel;
        }
        g.launch("sample_logits", {1024}, 256, {logits, Arg(seed, std::bit_cast<U>(temperature))});
        g.launch("best_block", {1024}, 256, {logits, blocks});
        g.launch("best_token", {1}, 256, {logits, blocks, token});
        g.finish();
        for (U i = 0; i < vocab; ++i)
            check("sample_logits", i, logits[i], ref[i]);
        check("sample_token", 0, token[0], std::max_element(ref.begin(), ref.end()) - ref.begin(), 0);
    }
}
} // namespace

int main(int argc, char** argv) try {
    std::ifstream source(argc > 1 ? argv[1] : "kernels/nano.metal");
    if (!source) throw std::runtime_error("Cannot open nano.metal");
    GPU gpu(std::string(std::istreambuf_iterator<char>(source), {}));
    residual(gpu);
    norm(gpu);
    moe(gpu);
    conv(gpu);
    delta(gpu);
    attention(gpu, 0);
    attention(gpu, 2047);
    attention(gpu, 4097);
    head_norm(gpu);
    greedy(gpu);
    sampling(gpu);
    failed_batch(gpu);
    batched_attention(gpu);
    std::cout << gpu.name() << " core kernels passed, max normalized error " << worst << "\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
