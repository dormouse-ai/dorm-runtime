#include "model.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <limits>
#include <thread>

#if defined(__linux__)
#include <sched.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace dorm {
bool g_exact = false;
bool g_kernel_packed = true;

namespace {

constexpr uint32_t kMaxThreads = 64;

int g_threads = 8;
uint64_t g_matvec_bytes = 0;   // measured by the row loops, reset each token
uint64_t g_ternary_read = 0;
uint64_t g_head_read = 0;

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

// Unpack 2-bit codes to {0,1,2} = {code-1, code0, code+1}.  The int8 kernel
// computes sum(w * xq) - sum(xq), which is exactly sum(code * xq).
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

// Relabel the packed 2-bit codes once at load from the file's signed codes
// {0 -> 0, 1 -> +1, 2 -> -1} to (weight + 1) {1, 2, 0}, so the row loop can
// feed them to vpmaddubsw directly and subtract sum(xq) once.  Code 3 is not
// produced by the exporter and is a hard load error rather than noise.
bool relabel_codes(Tensor& t) {
    const uint8_t lut[4] = {1, 2, 0, 0};
    for (uint8_t& b : t.packed) {
        if (((b >> 0) & 3u) == 3u || ((b >> 2) & 3u) == 3u ||
            ((b >> 4) & 3u) == 3u || ((b >> 6) & 3u) == 3u) return false;
        b = uint8_t(lut[b & 3u] | (lut[(b >> 2) & 3u] << 2) |
                    (lut[(b >> 4) & 3u] << 4) | (lut[(b >> 6) & 3u] << 6));
    }
    return true;
}

constexpr float kEps = 1e-6f;

float silu(float x) { return x / (1.0f + std::exp(-x)); }

#if defined(__AVX2__)
// exp(x) for eight lanes, Cephes polynomial, |rel err| < 1e-7 over [-87.3, 88.4].
inline __m256 exp256_ps(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.33654f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.37626f));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    __m256 fx = _mm256_fmadd_ps(x, log2e, _mm256_set1_ps(0.5f));
    fx = _mm256_floor_ps(fx);
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0f));
    const __m256i n = _mm256_cvtps_epi32(fx);
    const __m256 pow2n = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(y, pow2n);
}

// Four-accumulator dot.  Attention is ~4x the throughput of the scalar
// reduction; the summation order differs from v0.1.0 by design.
inline float dot_avx(const float* a, const float* b, uint32_t n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), a3);
    }
    for (; i + 8 <= n; i += 8) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), a0);
    }
    a0 = _mm256_add_ps(a0, a1);
    a2 = _mm256_add_ps(a2, a3);
    a0 = _mm256_add_ps(a0, a2);
    __m128 lo = _mm256_castps256_ps128(a0);
    __m128 hi = _mm256_extractf128_ps(a0, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float acc = _mm_cvtss_f32(s);
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}
#endif

// x[i] = silu(x[i]) * up[i], eight lanes at a time.
void silu_mul(float* x, const float* up, uint32_t n) {
    uint32_t i = 0;
#if defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 den = _mm256_add_ps(one, exp256_ps(_mm256_xor_ps(v, sign)));
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_div_ps(v, den), _mm256_loadu_ps(up + i)));
    }
#endif
    for (; i < n; ++i) x[i] = silu(x[i]) * up[i];
}

// Spin-wait worker pool.  A matvec is a few hundred microseconds, so a pool
// that pays a futex wake per call would dominate the gain: workers pause-spin
// on a generation counter and the calling thread does slice 0 itself.
struct Job {
    void (*fn)(const void*, uint32_t, uint32_t) = nullptr;
    const void* arg = nullptr;
    std::atomic<uint32_t> gen{0};
    std::atomic<uint32_t> done{0};
    std::atomic<bool> quit{false};
    std::atomic<uint32_t> nthreads{1};
    std::vector<std::thread> workers;
    bool started = false;
    bool main_pinned = false;
    int cpus[kMaxThreads] = {0};
    int ncpu = 0;

    // The row loop is a barrier per matvec: leaving eight threads to the
    // scheduler on a shared host lets one straggler gate every call.  Pin the
    // team to the CPUs this process is allowed to run on.
    void init_cpus(uint32_t threads) {
#if defined(__linux__)
        cpu_set_t set;
        CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof(set), &set) == 0) {
            ncpu = 0;
            for (int c = 0; c < CPU_SETSIZE && ncpu < int(threads); ++c) {
                if (CPU_ISSET(c, &set)) cpus[ncpu++] = c;
            }
        }
#else
        (void)threads;
#endif
    }

    void pin(int slot) {
#if defined(__linux__)
        if (ncpu > 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpus[slot % ncpu], &set);
            sched_setaffinity(0, sizeof(set), &set);
        }
#else
        (void)slot;
#endif
    }

    void loop(uint32_t idx) {
        pin(int(idx));
        uint32_t seen = 0;
        for (;;) {
            uint32_t spins = 0;
            while (gen.load(std::memory_order_acquire) == seen) {
                if (quit.load(std::memory_order_relaxed)) return;
#if defined(__AVX2__)
                _mm_pause();
#else
                std::this_thread::yield();
#endif
                if (++spins > (1u << 22)) {
                    std::this_thread::yield();
                    spins = 0;
                }
            }
            seen = gen.load(std::memory_order_acquire);
            const uint32_t n = nthreads.load(std::memory_order_relaxed);
            if (idx < n) {
                fn(arg, idx, n);
                done.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }

    void run(void (*f)(const void*, uint32_t, uint32_t), const void* a, uint32_t threads) {
        if (threads <= 1) { f(a, 0, 1); return; }
        // The team is created once, from the thread count set before the first
        // token; set_threads() after that falls back to one thread.
        if (!started) {
            init_cpus(threads);
            started = true;
            for (uint32_t i = 1; i < threads; ++i) workers.emplace_back(&Job::loop, this, i);
        }
        if (workers.size() + 1 < threads) { f(a, 0, 1); return; }
        if (!main_pinned) {
            pin(0);
            main_pinned = true;
        }
        fn = f;
        arg = a;
        nthreads.store(threads, std::memory_order_relaxed);
        done.store(threads - 1, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        f(a, 0, threads);
        while (done.load(std::memory_order_acquire) != 0) {
#if defined(__AVX2__)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }
    }

    ~Job() {
        quit.store(true);
        for (auto& t : workers) t.join();
    }
};

Job& pool() {
    static Job pool_instance;
    return pool_instance;
}

inline void split_rows(uint32_t rows, uint32_t idx, uint32_t n, uint32_t& r0, uint32_t& r1) {
    r0 = uint32_t(uint64_t(rows) * idx / n);
    r1 = uint32_t(uint64_t(rows) * (idx + 1) / n);
}

// ---- packed 2-bit kernel ---------------------------------------------------
// The file stores four codes per byte, low bits first.  For byte b, code k is
// in bits 2k..2k+1.  A 16-bit right shift by 2p puts code p of the high byte of
// each byte pair into the low two bits of that byte, so after masking 0x03 one
// 32-byte packed vector yields the four code planes:
//   plane p = { code(4i+p) for i = 0..31 }.
// The activation vector is deinterleaved into the same four planes once per
// matvec, and each plane is a vpmaddubsw against the (unsigned) codes with the
// (signed) int8 activation.  Four planes are added as int16 (max 2032, no
// overflow) and widened once with vpmaddwd.
struct MatvecPackedArgs {
    const uint8_t* packed;
    const float* scales;
    const int8_t* xq;
    const int8_t* xqp;
    float* y;
    uint32_t rows, cols;
    int32_t correction;
    float xscale;
    mutable uint64_t bytes[kMaxThreads];
};

void packed_row_range(const MatvecPackedArgs& a, uint32_t r0, uint32_t r1, uint64_t& bytes) {
    const uint32_t cols4 = a.cols / 4;
#if defined(__AVX2__)
    const uint32_t full = (cols4 / 32) * 32;
    const uint32_t done_codes = full * 4;
    const __m256i mask = _mm256_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi16(1);
    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* row = a.packed + size_t(r) * cols4;
        int32_t acc = -a.correction;
        __m256i vacc = _mm256_setzero_si256();
        __m256i acc16 = _mm256_setzero_si256();
        uint32_t group = 0;
        for (uint32_t cb = 0; cb < full; cb += 32) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + cb));
            const __m256i m0 = _mm256_maddubs_epi16(
                _mm256_and_si256(v, mask),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.xqp + cb)));
            const __m256i m1 = _mm256_maddubs_epi16(
                _mm256_and_si256(_mm256_srli_epi16(v, 2), mask),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.xqp + cols4 + cb)));
            const __m256i m2 = _mm256_maddubs_epi16(
                _mm256_and_si256(_mm256_srli_epi16(v, 4), mask),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.xqp + 2 * cols4 + cb)));
            const __m256i m3 = _mm256_maddubs_epi16(
                _mm256_and_si256(_mm256_srli_epi16(v, 6), mask),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.xqp + 3 * cols4 + cb)));
            acc16 = _mm256_add_epi16(acc16, _mm256_add_epi16(_mm256_add_epi16(m0, m1),
                                                            _mm256_add_epi16(m2, m3)));
            // 8 chunks max sum to 16256, inside int16; widen once per group.
            if (++group == 8) {
                vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(acc16, ones));
                acc16 = _mm256_setzero_si256();
                group = 0;
            }
        }
        vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(acc16, ones));
        __m128i lo = _mm256_castsi256_si128(vacc);
        __m128i hi = _mm256_extracti128_si256(vacc, 1);
        __m128i sum = _mm_add_epi32(lo, hi);
        sum = _mm_hadd_epi32(sum, sum);
        sum = _mm_hadd_epi32(sum, sum);
        acc += _mm_cvtsi128_si32(sum);
        for (uint32_t k = done_codes; k < a.cols; ++k) {
            const uint8_t code = (row[k >> 2] >> (2 * (k & 3))) & 3u;
            acc += int32_t(code) * int32_t(a.xq[k]);
        }
        a.y[r] = a.xscale * a.scales[r] * float(acc);
        bytes += cols4 + 4;
    }
#else
    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* row = a.packed + size_t(r) * cols4;
        int32_t acc = -a.correction;
        for (uint32_t k = 0; k < a.cols; ++k) {
            const uint8_t code = (row[k >> 2] >> (2 * (k & 3))) & 3u;
            acc += int32_t(code) * int32_t(a.xq[k]);
        }
        a.y[r] = a.xscale * a.scales[r] * float(acc);
        bytes += cols4 + 4;
    }
#endif
}

void matvec_packed_rows(const void* vp, uint32_t idx, uint32_t nthreads) {
    const MatvecPackedArgs& a = *static_cast<const MatvecPackedArgs*>(vp);
    uint32_t r0, r1;
    split_rows(a.rows, idx, nthreads, r0, r1);
    uint64_t bytes = 0;
    packed_row_range(a, r0, r1, bytes);
    a.bytes[idx] = bytes;
}

// ---- int8 code kernel (v0.1.0 path, kept for comparison) -------------------
struct MatvecI8Args {
    const uint8_t* codes;
    const float* scales;
    const int8_t* xq;
    float* y;
    uint32_t rows, cols;
    int32_t correction;
    float xscale;
    mutable uint64_t bytes[kMaxThreads];
};

void matvec_i8_rows(const void* vp, uint32_t idx, uint32_t nthreads) {
    const MatvecI8Args& a = *static_cast<const MatvecI8Args*>(vp);
    uint32_t r0, r1;
    split_rows(a.rows, idx, nthreads, r0, r1);
    uint64_t bytes = 0;
    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* row = a.codes + size_t(r) * a.cols;
        int32_t acc = -a.correction;
#if defined(__AVX2__)
        uint32_t k = 0;
        __m256i vacc = _mm256_setzero_si256();
        for (; k + 32 <= a.cols; k += 32) {
            const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + k));
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.xq + k));
            const __m256i pairs = _mm256_maddubs_epi16(wv, xv);
            vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
        }
        __m128i lo = _mm256_castsi256_si128(vacc);
        __m128i hi = _mm256_extracti128_si256(vacc, 1);
        __m128i sum = _mm_add_epi32(lo, hi);
        sum = _mm_hadd_epi32(sum, sum);
        sum = _mm_hadd_epi32(sum, sum);
        acc += _mm_cvtsi128_si32(sum);
        for (; k < a.cols; ++k) acc += int32_t(row[k]) * int32_t(a.xq[k]);
#else
        for (uint32_t k = 0; k < a.cols; ++k) acc += int32_t(row[k]) * int32_t(a.xq[k]);
#endif
        a.y[r] = a.xscale * a.scales[r] * float(acc);
        bytes += a.cols + 4;
    }
    a.bytes[idx] = bytes;
}

// ---- fp32 matvec (tied output head) ---------------------------------------
struct MatvecF32Args {
    const float* w;
    const float* x;
    float* y;
    uint32_t rows, cols;
    mutable uint64_t bytes[kMaxThreads];
};

void matvec_f32_rows(const void* vp, uint32_t idx, uint32_t nthreads) {
    const MatvecF32Args& a = *static_cast<const MatvecF32Args*>(vp);
    uint32_t r0, r1;
    split_rows(a.rows, idx, nthreads, r0, r1);
    uint64_t bytes = 0;
    for (uint32_t r = r0; r < r1; ++r) {
        const float* row = a.w + size_t(r) * a.cols;
        float acc = 0.0f;
#if defined(__AVX2__)
        uint32_t k = 0;
        __m256 vacc = _mm256_setzero_ps();
        for (; k + 8 <= a.cols; k += 8) {
            vacc = _mm256_fmadd_ps(_mm256_loadu_ps(row + k), _mm256_loadu_ps(a.x + k), vacc);
        }
        __m128 lo = _mm256_castps256_ps128(vacc);
        __m128 hi = _mm256_extractf128_ps(vacc, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        acc = _mm_cvtss_f32(s);
        for (; k < a.cols; ++k) acc += row[k] * a.x[k];
#else
        for (uint32_t k = 0; k < a.cols; ++k) acc += row[k] * a.x[k];
#endif
        a.y[r] = acc;
        bytes += uint64_t(a.cols) * 4;
    }
    a.bytes[idx] = bytes;
}

// A quantised activation vector: int8 values, their scale, the
// sum(xq) correction, the raw float pointer for --exact, and the int8
// deinterleaved into the four 2-bit code planes.
struct Act {
    std::vector<int8_t> xq;
    std::vector<int8_t> xqp;
    int32_t correction = 0;
    float scale = 1.0f;
    const float* x = nullptr;
};

// One quantisation per activation vector, shared by every matvec reading it.
// SIMD, but lround semantics are kept: nearest, ties away from zero.
void quantize_act(const float* x, uint32_t n, Act& a) {
    a.x = x;
    a.xq.resize(n);
    a.xqp.resize(n);
    float amax = 0.0f;
#if defined(__AVX2__)
    {
        const __m256 sign = _mm256_set1_ps(-0.0f);
        __m256 vmax = _mm256_setzero_ps();
        uint32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + i)));
        }
        __m128 lo = _mm256_castps256_ps128(vmax);
        __m128 hi = _mm256_extractf128_ps(vmax, 1);
        __m128 m = _mm_max_ps(lo, hi);
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
        amax = _mm_cvtss_f32(m);
        for (; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    }
#else
    for (uint32_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
#endif
    const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    a.scale = scale;
    const uint32_t q4 = n / 4;
    int32_t sum = 0;
    uint32_t i = 0;
#if defined(__AVX2__)
    {
        const __m256 vs = _mm256_set1_ps(scale);
        const __m256 sign = _mm256_set1_ps(-0.0f);
        const __m256 half = _mm256_set1_ps(0.5f);
        const __m256i lo = _mm256_set1_epi32(-127);
        const __m256i hi = _mm256_set1_epi32(127);
        __m256i vsum = _mm256_setzero_si256();
        for (; i + 8 <= n; i += 8) {
            const __m256 v = _mm256_div_ps(_mm256_loadu_ps(x + i), vs);
            const __m256 h = _mm256_or_ps(half, _mm256_and_ps(v, sign));
            __m256i qi = _mm256_cvttps_epi32(_mm256_add_ps(v, h));
            qi = _mm256_min_epi32(_mm256_max_epi32(qi, lo), hi);
            vsum = _mm256_add_epi32(vsum, qi);
            alignas(32) int32_t tmp[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), qi);
            for (uint32_t j = 0; j < 8; ++j) {
                a.xq[i + j] = int8_t(tmp[j]);
                a.xqp[((i + j) & 3u) * q4 + ((i + j) >> 2)] = int8_t(tmp[j]);
            }
        }
        alignas(32) int32_t tmp[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), vsum);
        for (uint32_t j = 0; j < 8; ++j) sum += tmp[j];
    }
#endif
    for (; i < n; ++i) {
        int v = int(std::lround(x[i] / scale));
        v = std::max(-127, std::min(127, v));
        a.xq[i] = int8_t(v);
        a.xqp[(i & 3u) * q4 + (i >> 2)] = int8_t(v);
        sum += v;
    }
    a.correction = sum;
}

}  // namespace

void set_threads(int n) {
    g_threads = std::max(1, std::min(n, int(kMaxThreads)));
}

int thread_count() { return g_threads; }

float rms_norm_into(const float* x, const float* gain, uint32_t n, float* out) {
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) sum += double(x[i]) * double(x[i]);
    const float inv = 1.0f / std::sqrt(float(sum / double(n)) + kEps);
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * gain[i];
    return inv;
}

// y[row] = scale_w[row] * sum_k w[row,k] * x[k], accumulated in int32.
static void matvec_act(const Tensor& w, const Act& a, float* y, uint32_t rows, uint32_t cols) {
    if (g_exact) {
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t* row = w.codes.data() + size_t(r) * cols;
            float acc = 0.0f;
            for (uint32_t k = 0; k < cols; ++k) acc += float(int(row[k]) - 1) * a.x[k];
            y[r] = acc * w.scales[r];
            g_matvec_bytes += cols + 4;
            g_ternary_read += cols + 4;
        }
        return;
    }
    if (g_kernel_packed) {
        MatvecPackedArgs args;
        args.packed = w.packed.data();
        args.scales = w.scales.data();
        args.xq = a.xq.data();
        args.xqp = a.xqp.data();
        args.y = y;
        args.rows = rows;
        args.cols = cols;
        args.correction = a.correction;
        args.xscale = a.scale;
        pool().run(matvec_packed_rows, &args, uint32_t(g_threads));
        uint64_t total = 0;
        for (int i = 0; i < g_threads; ++i) total += args.bytes[i];
        g_matvec_bytes += total;
        g_ternary_read += total;
    } else {
        MatvecI8Args args;
        args.codes = w.codes.data();
        args.scales = w.scales.data();
        args.xq = a.xq.data();
        args.y = y;
        args.rows = rows;
        args.cols = cols;
        args.correction = a.correction;
        args.xscale = a.scale;
        pool().run(matvec_i8_rows, &args, uint32_t(g_threads));
        uint64_t total = 0;
        for (int i = 0; i < g_threads; ++i) total += args.bytes[i];
        g_matvec_bytes += total;
        g_ternary_read += total;
    }
}

void matvec(const Tensor& w, const float* x, float* y, uint32_t rows, uint32_t cols) {
    Act a;
    quantize_act(x, cols, a);
    matvec_act(w, a, y, rows, cols);
}

void matvec_f32(const Tensor& w, const float* x, float* y, uint32_t rows, uint32_t cols) {
    MatvecF32Args args;
    args.w = w.f32.data();
    args.x = x;
    args.y = y;
    args.rows = rows;
    args.cols = cols;
    pool().run(matvec_f32_rows, &args, uint32_t(g_threads));
    uint64_t total = 0;
    for (int i = 0; i < g_threads; ++i) total += args.bytes[i];
    g_matvec_bytes += total;
    g_head_read += total;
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
            // The packed kernel never materialises the int8 array.  Only the
            // int8 comparison path and --exact need it.
            if (g_exact || !g_kernel_packed) unpack_codes(tensor);
            if (!relabel_codes(tensor)) {
                error = "invalid ternary code 3 in " + tensor.name;
                ok = false;
                break;
            }
        } else {
            ok = false;
            break;
        }
        tensors.push_back(std::move(tensor));
    }
    if (!ok || p > end) { error = "truncated tensor table"; return false; }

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
    Act qa, aa, ga, da;
    std::vector<float> scores(size_t(nh) * (pos + 1));
    std::vector<float> head_max(nh), head_sum(nh);
    std::memcpy(hbuf.data(), embed.f32.data() + size_t(token) * d, size_t(d) * 4);
    g_matvec_bytes = 0;
    g_ternary_read = 0;
    g_head_read = 0;
    g_matvec_bytes += uint64_t(d) * 4;  // embedding row, read by this memcpy

    for (uint32_t li = 0; li < cfg.n_layers; ++li) {
        Layer& l = layers[li];
        rms_norm_into(hbuf.data(), l.norm1.f32.data(), d, xn.data());
        g_matvec_bytes += uint64_t(d) * 4;  // norm gain
        quantize_act(xn.data(), d, qa);
        matvec_act(l.q, qa, q.data(), nh * h, d);
        matvec_act(l.k, qa, kbuf.data(), kv, d);
        matvec_act(l.v, qa, vbuf.data(), kv, d);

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

        {
        const uint32_t npos = pos + 1;
        for (uint32_t kh = 0; kh < nkv; ++kh) {
            const uint32_t base = kh * group;
            const uint32_t jmax = std::min(group, nh - base);
            float* sc = scores.data() + size_t(base) * npos;
            for (uint32_t j = 0; j < jmax; ++j) head_max[base + j] = -std::numeric_limits<float>::infinity();
            for (uint32_t s = 0; s <= pos; ++s) {
                const float* ks = kcache.data() + (size_t(li) * max_seq + s) * kv + kh * h;
                for (uint32_t j = 0; j < jmax; ++j) {
                    const float* qh = q.data() + size_t(base + j) * h;
#if defined(__AVX2__)
                    const float dot = dot_avx(qh, ks, h) * attn_scale;
#else
                    float dot = 0.0f;
                    for (uint32_t i = 0; i < h; ++i) dot += qh[i] * ks[i];
                    dot *= attn_scale;
#endif
                    sc[j * npos + s] = dot;
                    head_max[base + j] = std::max(head_max[base + j], dot);
                }
            }
            for (uint32_t j = 0; j < jmax; ++j) {
                float* sj = sc + j * npos;
                const float max_score = head_max[base + j];
                float sum = 0.0f;
                uint32_t s = 0;
#if defined(__AVX2__)
                const __m256 vmax = _mm256_set1_ps(max_score);
                __m256 vsum = _mm256_setzero_ps();
                for (; s + 8 <= npos; s += 8) {
                    const __m256 e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(sj + s), vmax));
                    _mm256_storeu_ps(sj + s, e);
                    vsum = _mm256_add_ps(vsum, e);
                }
                __m128 va = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
                va = _mm_hadd_ps(va, va);
                va = _mm_hadd_ps(va, va);
                sum = _mm_cvtss_f32(va);
#endif
                for (; s <= pos; ++s) {
                    sj[s] = std::exp(sj[s] - max_score);
                    sum += sj[s];
                }
                head_sum[base + j] = sum;
            }
            for (uint32_t j = 0; j < jmax; ++j) {
                float* out = attn.data() + size_t(base + j) * h;
                std::fill(out, out + h, 0.0f);
            }
            // One V row feeds every query head of the group.
            for (uint32_t s = 0; s <= pos; ++s) {
                const float* vs = vcache.data() + (size_t(li) * max_seq + s) * kv + kh * h;
                for (uint32_t j = 0; j < jmax; ++j) {
                    const float w = sc[j * npos + s] / head_sum[base + j];
                    float* out = attn.data() + size_t(base + j) * h;
#if defined(__AVX2__)
                    const __m256 wv = _mm256_set1_ps(w);
                    uint32_t i = 0;
                    for (; i + 8 <= h; i += 8) {
                        _mm256_storeu_ps(out + i,
                            _mm256_fmadd_ps(wv, _mm256_loadu_ps(vs + i), _mm256_loadu_ps(out + i)));
                    }
                    for (; i < h; ++i) out[i] += w * vs[i];
#else
                    for (uint32_t i = 0; i < h; ++i) out[i] += w * vs[i];
#endif
                }
            }
        }
        }
        quantize_act(attn.data(), nh * h, aa);
        matvec_act(l.o, aa, write.data(), d, nh * h);
        for (uint32_t i = 0; i < d; ++i) hbuf[i] += write[i];

        rms_norm_into(hbuf.data(), l.norm2.f32.data(), d, xn.data());
        g_matvec_bytes += uint64_t(d) * 4;  // norm gain
        quantize_act(xn.data(), d, ga);
        matvec_act(l.gate, ga, tmp.data(), ff, d);
        matvec_act(l.up, ga, upbuf.data(), ff, d);
        silu_mul(tmp.data(), upbuf.data(), ff);
        quantize_act(tmp.data(), ff, da);
        matvec_act(l.down, da, write.data(), d, ff);
        for (uint32_t i = 0; i < d; ++i) hbuf[i] += write[i];
        if (!dump_hidden.empty()) {
            FILE* f = std::fopen(dump_hidden.c_str(), "ab");
            if (f) { std::fwrite(hbuf.data(), sizeof(float), d, f); std::fclose(f); }
        }
    }

    rms_norm_into(hbuf.data(), norm.f32.data(), d, xn.data());
    g_matvec_bytes += uint64_t(d) * 4;  // final norm gain
    if (head.kind == 0) matvec_f32(head, xn.data(), logits, cfg.vocab, d);
    else {
        quantize_act(xn.data(), d, qa);
        matvec_act(head, qa, logits, cfg.vocab, d);
    }

    kernel_bytes_per_token = g_matvec_bytes;
    ternary_read_bytes = g_ternary_read;
    head_read_bytes = g_head_read;
}

}  // namespace dorm
