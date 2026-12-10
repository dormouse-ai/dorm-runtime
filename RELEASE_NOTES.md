Native C++17 inference for a 26.35M-parameter ternary (1.58-bit) byte-level
transformer. One binary, no Python at runtime.

## v0.1.1

- **Packed 2-bit matvec.** The kernel decodes four codes per byte inside the
  row loop and never materialises the int8 copy. Measured bytes read per token:
  7,409,664 total (6,595,584 of ternary codes and scales) versus 26,873,856 for
  the v0.1.0 int8 path. `--kernel int8` keeps the old path for comparison.
- **8 threads for the matvec.** `--threads N` splits each matmul over output
  rows across the calling thread and N-1 workers, pinned to the process's
  allowed CPUs. The KV cache, attention and activation quantiser stay on the
  calling thread.
- **Faster serial stages.** GQA attention shares each K/V row across the query
  heads, the dot and softmax are AVX2, silu uses a Cephes exp, and the int8
  quantiser runs once per activation vector instead of once per matmul.

Measured on a shared Intel Xeon E5-2640 v4 (10 cores, 20 hardware threads;
load average 2.8-3.1 on 20 CPUs during the runs), 128 greedy tokens, median of
15 runs, observed range in brackets:

| | single thread | 8 threads |
|---|---:|---:|
| v0.1.0 int8 path | 401 tok/s (343-431) | not available (single-threaded) |
| int8 kernel in this binary | 459 tok/s (387-508) | 1,794 tok/s (1,539-1,968) |
| **packed kernel, `--threads 8` (headline)** | 935 tok/s (827-1,092) | **2,511 tok/s** (2,288-2,726) |
| bytes read per token | 7,409,664 | 7,409,664 |

The headline number is the default `--kernel packed` at `--threads 8`; at one
thread the same mode is 935 tok/s. The host is shared, so quote the medians,
not the best run.

Honest limits:

- **The packed kernel is ALU-bound.** It spends seven p0 ops per 128 weights
  (three shifts, four `vpmaddubsw`, one `vpmaddwd` per eight chunks) against 4x
  fewer bytes, so the traffic cut buys 2.0x single-threaded, not 4x.
- **The serial stages cap 8 threads.** Attention and the activation quantiser
  stay on the calling thread and cost about 0.19 ms/token, which is why 8
  threads give 2.7x one thread, not 8x. The 5,000 tok/s 8-thread and 1,300
  tok/s single-thread targets are not reached on this machine state.
- **`--exact` is the only Python-identical mode.** Over a 64-token greedy
  decode only `--exact` matches the fp32 PyTorch model (64/64). The default
  packed path matched 29/64 on one earlier prompt set: the int8 activation
  quantiser drifts after the first few tokens. Next-byte top-1 on the eight
  `tools/validate.py` prompts was 8/8, which is not long generation.

Correctness: 64 greedy tokens are byte-for-byte identical to v0.1.0 on two
prompts, at 1 and 8 threads, for both kernels, and from a scalar no-AVX2 build
(re-run on the release host while preparing this release). File format
unchanged (version 1). The loader relabels codes in memory and now rejects the
never-exported code 3.

Assets (SHA-256, also in `SHA256SUMS`):

- `dorm` - Linux x86-64 binary, built with g++ -O3 -funroll-loops -march=native
  on an AVX2 host; sha256
  `624aeeec298af2763c49ba3489ec7cff473e59179c58a0a05fdf3b0322014086`
- `demo26m.bin` - 8.20 MB model: 3 GQA layers, d=768, SwiGLU 3072, byte vocab;
  byte-identical to the v0.1.0 asset, sha256
  `6955c161770b4ad7af5d8fdd2f7c481e7563236db92d603ec5c249ae50d776f4`

Run:

    ./dorm -m demo26m.bin -p "The capital of France is" -n 64 --threads 8

The model is an early demo checkpoint (9,000 steps, 4.6M bytes seen, held-out
BPB 1.74), not a chat model. The runtime is attention-only: the exported graph
has no KDA layers, no looped depth, no MoE. See the README for the full "what
this is not".
