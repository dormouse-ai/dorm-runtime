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

Measured on a shared Intel Xeon E5-2640 v4 host (effective clock moved between
1.2 and 2.6 GHz), 128 greedy tokens, median of 5 runs:

| | single thread | 8 threads |
|---|---:|---:|
| v0.1.0 int8 path | 390 tok/s | not available (single-threaded) |
| int8 kernel in this binary | 435 tok/s | 1,765 tok/s |
| packed kernel | 946 tok/s | 2,522 tok/s |
| bytes read per token | 7,409,664 | 7,409,664 |

The 8-thread and single-thread targets were not reached on this machine state
(see README): the row loop has about seven p0 ops per 128 weights, and the
serial attention + quantiser cost ~0.19 ms/token. The packed kernel is kept
because it is faster than int8 at both thread counts.

Correctness: 64 greedy tokens are byte-for-byte identical to v0.1.0 on two
prompts, at 1 and 8 threads, for both kernels, and from a scalar no-AVX2 build.
File format unchanged (version 1). The loader relabels codes in memory and now
rejects the never-exported code 3.

Assets:
- `dorm` - Linux x86-64 binary, built with g++ -O3 -funroll-loops -march=native
  on an AVX2 host
- `demo26m.bin` - 8.20 MB model: 3 GQA layers, d=768, SwiGLU 3072, byte vocab

Run:

    ./dorm -m demo26m.bin -p "The capital of France is" -n 64 --threads 8

The model is an early demo checkpoint (9,000 steps, 4.6M bytes seen, held-out
BPB 1.74), not a chat model. The runtime is attention-only: the exported graph
has no KDA layers, no looped depth, no MoE. See the README for the full "what
this is not".
