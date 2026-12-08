#include "model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <limits>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace dorm {
bool g_exact = false;
namespace {

uint32_t rd_u32(const uint8_t*& p, const uint8_t* end, bool& ok) {
    if (p + 4 > end) { ok = false; return 0; }
    uint32_t v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
                 (uint32_t(p[3]) << 24);
    p += 4;
    return v;
}

float rd_f32(const uint8_t*& p, const uint8_t* end, bool& ok) {
    uint32_t v = rd_u32(p, end, ok);
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

// Unpack 2-bit codes to {0,1,2} = {code-1, code0, code+1}.  The kernel computes
// sum(w * xq) - sum(xq), which is exactly sum(code * xq) for code in {-1,0,1}.
void unpack_codes(Tensor& t) {
    const uint32_t n = t.rows * t.cols;
    t.codes.resize(n);
    uint8_t* out = t.codes.data();
    for (uint32_t i = 0; i < n; i += 4) {
        const uint8_t b = t.packed[i >> 2];
        for (uint32_t j = 0; j < 4; ++j) {
            const uint8_t two = (b >> (2 * j)) & 3u;
            out[i + j] = two == 2u ? 0u : uint8_t(two + 1u);
        }
    }
}

constexpr float kEps = 1e-6f;

float silu(float x) { return x / (1.0f + std::exp(-x)); }

}  // namespace

float rms_norm_into(const float* x, const float* gain, uint32_t n, float* out) {
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) sum += double(x[i]) * double(x[i]);
    const float inv = 1.0f / std::sqrt(float(sum / double(n)) + kEps);
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * gain[i];
    return inv;
}

// Integer activation quantiser: one scale per vector (per token).  Returns the
// max magnitude so the caller can report or rescale, but only the int8 vector
// and its scale are used by the matvec.
static float quantize_i8(const float* x, uint32_t n, std::vector<int8_t>& q,
                         std::vector<int32_t>& correction) {
    float amax = 0.0f;
    for (uint32_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    q.resize(n);
    int32_t sum = 0;
    for (uint32_t i = 0; i < n; ++i) {
        int v = int(std::lround(x[i] / scale));
        v = std::max(-127, std::min(127, v));
        q[i] = int8_t(v);
        sum += v;
    }
    correction.assign(1, sum);
    return scale;
}

// y[row] = scale_w[row] * sum_k code[row,k] * x[k], with the dot accumulated in
// int32 and multiplied by the activation scale once per row.  No fp32 copy of
// the weight exists at any point.
void matvec(const Tensor& w, const float* x, float* y, uint32_t rows, uint32_t cols) {
    static thread_local std::vector<int8_t> xq;
    static thread_local std::vector<int32_t> corr;
    if (g_exact) {
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t* row = w.codes.data() + size_t(r) * cols;
            float acc = 0.0f;
            for (uint32_t k = 0; k < cols; ++k) acc += float(int(row[k]) - 1) * x[k];
            y[r] = acc * w.scales[r];
        }
        return;
    }
    const float xscale = quantize_i8(x, cols, xq, corr);
    const int32_t correction = corr[0];
    const uint8_t* codes = w.codes.data();

    for (uint32_t r = 0; r < rows; ++r) {
        const uint8_t* row = codes + size_t(r) * cols;
        int32_t acc = -correction;
#if defined(__AVX2__)
        uint32_t k = 0;
        __m256i vacc = _mm256_setzero_si256();
        for (; k + 32 <= cols; k += 32) {
            const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + k));
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq.data() + k));
            const __m256i pairs = _mm256_maddubs_epi16(wv, xv);
            vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
        }
        __m128i lo = _mm256_castsi256_si128(vacc);
        __m128i hi = _mm256_extracti128_si256(vacc, 1);
        __m128i sum = _mm_add_epi32(lo, hi);
        sum = _mm_hadd_epi32(sum, sum);
        sum = _mm_hadd_epi32(sum, sum);
        acc += _mm_cvtsi128_si32(sum);
        for (; k < cols; ++k) acc += int32_t(row[k]) * int32_t(xq[k]);
#else
        for (uint32_t k = 0; k < cols; ++k) acc += int32_t(row[k]) * int32_t(xq[k]);
#endif
        y[r] = xscale * w.scales[r] * float(acc);
    }
}

// Plain fp32 matvec for the tied output head (the model keeps it fp32).
void matvec_f32(const Tensor& w, const float* x, float* y, uint32_t rows, uint32_t cols) {
    for (uint32_t r = 0; r < rows; ++r) {
        const float* row = w.f32.data() + size_t(r) * cols;
        float acc = 0.0f;
#if defined(__AVX2__)
        uint32_t k = 0;
        __m256 vacc = _mm256_setzero_ps();
        for (; k + 8 <= cols; k += 8) {
            vacc = _mm256_fmadd_ps(_mm256_loadu_ps(row + k), _mm256_loadu_ps(x + k), vacc);
        }
        __m128 lo = _mm256_castps256_ps128(vacc);
        __m128 hi = _mm256_extractf128_ps(vacc, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        acc = _mm_cvtss_f32(s);
        for (; k < cols; ++k) acc += row[k] * x[k];
#else
        for (uint32_t k = 0; k < cols; ++k) acc += row[k] * x[k];
#endif
        y[r] = acc;
    }
}

bool Model::load(const std::string& path, std::string& error) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) { error = "cannot open " + path; return false; }
    const std::streamsize size = in.tellg();
    in.seekg(0);
    std::vector<uint8_t> buf(static_cast<size_t>(size));
    if (!in.read(reinterpret_cast<char*>(buf.data()), size)) {
        error = "short read on " + path;
        return false;
    }
    const uint8_t* p = buf.data();
    const uint8_t* end = p + buf.size();
    if (size < 8 || std::memcmp(p, "DORMRT01", 8) != 0) {
        error = "not a DORMRT01 file";
        return false;
    }
    p += 8;
    bool ok = true;
    const uint32_t version = rd_u32(p, end, ok);
    if (version != 1) { error = "unsupported format version"; return false; }
    cfg.n_layers = rd_u32(p, end, ok);
    cfg.d_model = rd_u32(p, end, ok);
    cfg.n_heads = rd_u32(p, end, ok);
    cfg.n_kv_heads = rd_u32(p, end, ok);
    cfg.head_dim = rd_u32(p, end, ok);
    cfg.d_ffn = rd_u32(p, end, ok);
    cfg.vocab = rd_u32(p, end, ok);
    cfg.seq_len = rd_u32(p, end, ok);
    cfg.rope = rd_u32(p, end, ok);
    cfg.eos = rd_u32(p, end, ok);
    cfg.rope_base = rd_f32(p, end, ok);
    if (!ok) { error = "truncated header"; return false; }
    if (cfg.n_heads % cfg.n_kv_heads || cfg.d_model % 2 || cfg.head_dim % 2) {
        error = "inconsistent head geometry";
        return false;
    }

    const uint32_t count = rd_u32(p, end, ok);
    std::vector<Tensor> tensors;
    tensors.reserve(count);
    for (uint32_t t = 0; t < count && ok; ++t) {
        Tensor tensor;
        const uint32_t name_len = rd_u32(p, end, ok);
        if (p + name_len > end) { ok = false; break; }
        tensor.name.assign(reinterpret_cast<const char*>(p), name_len);
        p += name_len;
        tensor.kind = rd_u32(p, end, ok);
        const uint32_t rank = rd_u32(p, end, ok);
        if (rank < 1 || rank > 4) { ok = false; break; }
        uint32_t dims[4] = {1, 1, 1, 1};
        for (uint32_t d = 0; d < rank; ++d) dims[d] = rd_u32(p, end, ok);
        uint64_t elements = 1;
        for (uint32_t d = 0; d < rank; ++d) elements *= dims[d];
        if (tensor.kind == 0) {
            if (p + elements * 4 > end) { ok = false; break; }
            tensor.f32.resize(elements);
            std::memcpy(tensor.f32.data(), p, size_t(elements) * 4);
            p += elements * 4;
        } else if (tensor.kind == 1) {
            if (rank != 2) { ok = false; break; }
            tensor.rows = dims[0];
            tensor.cols = dims[1];
            if (tensor.cols % 4) { ok = false; break; }
            const uint64_t packed_bytes = uint64_t(tensor.rows) * (tensor.cols / 4);
            if (p + packed_bytes + uint64_t(tensor.rows) * 4 > end) { ok = false; break; }
            tensor.packed.assign(p, p + packed_bytes);
            p += packed_bytes;
            tensor.scales.resize(tensor.rows);
            std::memcpy(tensor.scales.data(), p, size_t(tensor.rows) * 4);
            p += uint64_t(tensor.rows) * 4;
            unpack_codes(tensor);
        } else {
            ok = false;
            break;
        }
        tensors.push_back(std::move(tensor));
    }
    if (!ok || p > end) { error = "truncated tensor table"; return false; }

    // Account before the tensors are moved into the model fields.
    weight_bytes = 0;
    touched_bytes = 0;
    ternary_params = 0;
    resident_codes_bytes = 0;
    for (const auto& t : tensors) {
        weight_bytes += t.f32.size() * 4 + t.packed.size() + t.scales.size() * 4;
        resident_codes_bytes += t.codes.size();
        if (t.kind == 1) {
            touched_bytes += t.packed.size() + t.scales.size() * 4;
            ternary_params += uint64_t(t.rows) * t.cols;
        }
    }

    auto find = [&](const std::string& name) -> Tensor* {
        for (auto& t : tensors) if (t.name == name) return &t;
        return nullptr;
    };
    auto take = [&](const std::string& name, Tensor& dst) -> bool {
        Tensor* t = find(name);
        if (!t) { error = "missing tensor " + name; return false; }
        dst = std::move(*t);
        return true;
    };
    if (!take("embed.weight", embed) || !take("norm.weight", norm)) return false;
    if (!take("head.weight", head)) return false;  // always written by the exporter
    layers.resize(cfg.n_layers);
    for (uint32_t i = 0; i < cfg.n_layers; ++i) {
        const std::string s = "blocks." + std::to_string(i) + ".";
        Layer& l = layers[i];
        if (!take(s + "norm1.weight", l.norm1) ||
            !take(s + "attn.q_proj.weight", l.q) ||
            !take(s + "attn.k_proj.weight", l.k) ||
            !take(s + "attn.v_proj.weight", l.v) ||
            !take(s + "attn.o_proj.weight", l.o) ||
            !take(s + "norm2.weight", l.norm2) ||
            !take(s + "mlp.gate.weight", l.gate) ||
            !take(s + "mlp.up.weight", l.up) ||
            !take(s + "mlp.down.weight", l.down)) return false;
    }

    // Shape checks: a swapped matrix must fail loudly, not produce noise.
    const uint32_t d = cfg.d_model, h = cfg.head_dim;
    const uint32_t kv = cfg.n_kv_heads * h;
    auto check = [&](const Tensor& t, uint32_t rows, uint32_t cols) {
        if (t.kind != 1 || t.rows != rows || t.cols != cols) {
            error = "shape mismatch on " + t.name;
            return false;
        }
        return true;
    };
    if (embed.kind != 0 || embed.rows != 0 || embed.f32.size() != uint64_t(cfg.vocab) * d) {
        error = "embedding shape mismatch";
        return false;
    }
    if (norm.kind != 0 || norm.f32.size() != d) { error = "final norm shape mismatch"; return false; }
    if (head.kind != 0 || head.f32.size() != uint64_t(cfg.vocab) * d) {
        error = "head shape mismatch (expected fp32)";
        return false;
    }
    for (auto& l : layers) {
        if (!check(l.q, cfg.n_heads * h, d) || !check(l.k, kv, d) || !check(l.v, kv, d) ||
            !check(l.o, d, cfg.n_heads * h) || !check(l.gate, cfg.d_ffn, d) ||
            !check(l.up, cfg.d_ffn, d) || !check(l.down, d, cfg.d_ffn)) return false;
        if (l.norm1.f32.size() != d || l.norm2.f32.size() != d) {
            error = "norm shape mismatch";
            return false;
        }
    }

    max_seq = kMaxSeq;
    kcache.assign(size_t(cfg.n_layers) * max_seq * kv, 0.0f);
    vcache.assign(size_t(cfg.n_layers) * max_seq * kv, 0.0f);
    rope_cos.assign(size_t(max_seq) * (h / 2), 0.0f);
    rope_sin.assign(size_t(max_seq) * (h / 2), 0.0f);
    for (uint32_t pos = 0; pos < max_seq; ++pos) {
        for (uint32_t i = 0; i < h / 2; ++i) {
            const float freq = std::pow(cfg.rope_base, -2.0f * float(i) / float(h));
            const float angle = float(pos) * freq;
            rope_cos[size_t(pos) * (h / 2) + i] = std::cos(angle);
            rope_sin[size_t(pos) * (h / 2) + i] = std::sin(angle);
        }
    }

    // The integer kernel reads the unpacked int8 codes, not the packed file bytes.
    kv_bytes_per_token = uint64_t(cfg.n_layers) * kv * 4 * 2;
    return true;
}

void Model::reset() {
    std::fill(kcache.begin(), kcache.end(), 0.0f);
    std::fill(vcache.begin(), vcache.end(), 0.0f);
}

void Model::forward(uint32_t token, uint32_t pos, float* logits) {
    const uint32_t d = cfg.d_model, h = cfg.head_dim, nh = cfg.n_heads;
    const uint32_t nkv = cfg.n_kv_heads, kv = nkv * h;
    const uint32_t ff = cfg.d_ffn;
    const uint32_t group = nh / nkv;
    const float attn_scale = 1.0f / std::sqrt(float(h));

    std::vector<float> hbuf(d), xn(d), q(d), kbuf(kv), vbuf(kv), attn(d), tmp(ff), upbuf(ff), write(d);
    std::memcpy(hbuf.data(), embed.f32.data() + size_t(token) * d, size_t(d) * 4);

    for (uint32_t li = 0; li < cfg.n_layers; ++li) {
        Layer& l = layers[li];
        rms_norm_into(hbuf.data(), l.norm1.f32.data(), d, xn.data());
        matvec(l.q, xn.data(), q.data(), nh * h, d);
        matvec(l.k, xn.data(), kbuf.data(), kv, d);
        matvec(l.v, xn.data(), vbuf.data(), kv, d);

        if (cfg.rope) {
            for (uint32_t head = 0; head < nh; ++head) {
                float* base = q.data() + head * h;
                for (uint32_t i = 0; i < h / 2; ++i) {
                    const float c = rope_cos[size_t(pos) * (h / 2) + i];
                    const float s = rope_sin[size_t(pos) * (h / 2) + i];
                    const float a = base[2 * i], b = base[2 * i + 1];
                    base[2 * i] = a * c - b * s;
                    base[2 * i + 1] = a * s + b * c;
                }
            }
            for (uint32_t head = 0; head < nkv; ++head) {
                float* base = kbuf.data() + head * h;
                for (uint32_t i = 0; i < h / 2; ++i) {
                    const float c = rope_cos[size_t(pos) * (h / 2) + i];
                    const float s = rope_sin[size_t(pos) * (h / 2) + i];
                    const float a = base[2 * i], b = base[2 * i + 1];
                    base[2 * i] = a * c - b * s;
                    base[2 * i + 1] = a * s + b * c;
                }
            }
        }

        float* kc = kcache.data() + (size_t(li) * max_seq + pos) * kv;
        float* vc = vcache.data() + (size_t(li) * max_seq + pos) * kv;
        std::memcpy(kc, kbuf.data(), size_t(kv) * 4);
        std::memcpy(vc, vbuf.data(), size_t(kv) * 4);

        std::vector<float> scores(pos + 1);
        for (uint32_t head = 0; head < nh; ++head) {
            const uint32_t kh = head / group;
            const float* qh = q.data() + head * h;
            float max_score = -std::numeric_limits<float>::infinity();
            for (uint32_t s = 0; s <= pos; ++s) {
                const float* ks = kcache.data() + (size_t(li) * max_seq + s) * kv + kh * h;
                float dot = 0.0f;
                for (uint32_t i = 0; i < h; ++i) dot += qh[i] * ks[i];
                dot *= attn_scale;
                scores[s] = dot;
                max_score = std::max(max_score, dot);
            }
            float sum = 0.0f;
            for (uint32_t s = 0; s <= pos; ++s) {
                scores[s] = std::exp(scores[s] - max_score);
                sum += scores[s];
            }
            float* out = attn.data() + head * h;
            std::fill(out, out + h, 0.0f);
            for (uint32_t s = 0; s <= pos; ++s) {
                const float w = scores[s] / sum;
                const float* vs = vcache.data() + (size_t(li) * max_seq + s) * kv + kh * h;
                for (uint32_t i = 0; i < h; ++i) out[i] += w * vs[i];
            }
        }
        matvec(l.o, attn.data(), write.data(), d, nh * h);
        for (uint32_t i = 0; i < d; ++i) hbuf[i] += write[i];

        rms_norm_into(hbuf.data(), l.norm2.f32.data(), d, xn.data());
        matvec(l.gate, xn.data(), tmp.data(), ff, d);
        matvec(l.up, xn.data(), upbuf.data(), ff, d);
        for (uint32_t i = 0; i < ff; ++i) tmp[i] = silu(tmp[i]) * upbuf[i];
        matvec(l.down, tmp.data(), write.data(), d, ff);
        for (uint32_t i = 0; i < d; ++i) hbuf[i] += write[i];
        if (!dump_hidden.empty()) {
            FILE* f = std::fopen(dump_hidden.c_str(), "ab");
            if (f) { std::fwrite(hbuf.data(), sizeof(float), d, f); std::fclose(f); }
        }
    }

    rms_norm_into(hbuf.data(), norm.f32.data(), d, xn.data());
    if (head.kind == 0) matvec_f32(head, xn.data(), logits, cfg.vocab, d);
    else matvec(head, xn.data(), logits, cfg.vocab, d);
}

}  // namespace dorm
