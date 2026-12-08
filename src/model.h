// dorm-runtime: a byte-level ternary transformer, integer matmul, no Python.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace dorm {

constexpr uint32_t kMaxSeq = 4096;

// Validation-only switch: fp32 activations against integer weights.  Off in the
// shipped path; the default kernel accumulates int8 products in int32.
extern bool g_exact;

// Kernel selection.  true (default): read the packed 2-bit codes and decode
// inside the row loop.  false: the v0.1.0 path that unpacks the codes to int8
// at load and reads 4x the bytes.
extern bool g_kernel_packed;

// Worker threads for the row loop of each matvec.  The attention/KV walk stays
// on the calling thread.
void set_threads(int n);
int thread_count();

struct Config {
    uint32_t n_layers = 0;
    uint32_t d_model = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t d_ffn = 0;
    uint32_t vocab = 0;
    uint32_t seq_len = 0;
    uint32_t rope = 1;
    uint32_t eos = 0;
    float rope_base = 10000.0f;
};

// One matrix.  kind 0 is fp32.  kind 1 is 2-bit ternary: `packed` holds four
// codes per byte along the input axis, `scales` holds one fp32 scale per output
// row.  `codes` is the load-time unpack to {0,1,2} = {code-1,code0,code+1} used
// by the int8 kernel; it is only materialised when that kernel is selected
// (or for --exact), not in the packed path.
struct Tensor {
    std::string name;
    uint32_t kind = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::vector<float> f32;
    std::vector<uint8_t> packed;
    std::vector<float> scales;
    std::vector<uint8_t> codes;
};

struct Layer {
    Tensor norm1, q, k, v, o, norm2, gate, up, down;
};

struct Model {
    Config cfg;
    Tensor embed;
    Tensor head;
    Tensor norm;
    std::vector<Layer> layers;

    // KV cache: [layer][max_seq][n_kv_heads * head_dim].
    std::vector<float> kcache;
    std::vector<float> vcache;

    // Cos/sin tables: [max_seq][head_dim / 2].
    std::vector<float> rope_cos;
    std::vector<float> rope_sin;

    uint64_t weight_bytes = 0;     // file bytes of parameters
    uint64_t touched_bytes = 0;    // weight bytes one token's matvecs read
    uint64_t kv_bytes_per_token = 0;
    uint64_t ternary_params = 0;
    uint64_t resident_codes_bytes = 0;
    uint64_t kernel_bytes_per_token = 0;   // measured in the row loops
    uint64_t ternary_read_bytes = 0;       // measured, packed/int8 ternary reads
    uint64_t head_read_bytes = 0;          // measured, fp32 head reads
    std::string dump_hidden;  // debug: append [d] floats after every layer
    uint32_t max_seq = 0;

    bool load(const std::string& path, std::string& error);
    void reset();
    // Run one token through the stack and return logits [vocab].  `pos` is its
    // absolute position; the KV cache must hold positions 0..pos-1.
    void forward(uint32_t token, uint32_t pos, float* logits);
};

float rms_norm_into(const float* x, const float* gain, uint32_t n, float* out);
void matvec(const Tensor& w, const float* x, float* y, uint32_t rows, uint32_t cols);
void matvec_f32(const Tensor& w, const float* x, float* y, uint32_t rows, uint32_t cols);

}  // namespace dorm
