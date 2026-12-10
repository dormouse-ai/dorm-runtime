# dorm-runtime

A standalone inference runtime for a 1.58-bit (ternary) transformer: one C++17
binary, no Python at runtime, integer matmuls on 2-bit weights.

```
make
./dorm -m model/demo26m.bin -p "The capital of France is" -n 64
```

```
The capital of France issue. In individualist analysis and astronomers definition, and s
```

(verbatim output of the command above; the model is trained on 4.6M bytes and is
not a chat model)

Or download the release binary and the model (Linux x86-64, AVX2 host):

```
curl -fsSL -o dorm https://github.com/dormouse-ai/dorm-runtime/releases/download/v0.1.1/dorm -o demo26m.bin https://github.com/dormouse-ai/dorm-runtime/releases/download/v0.1.1/demo26m.bin && chmod +x dorm && ./dorm -m demo26m.bin -p "The capital of France is" -n 64
```

`SHA256SUMS` is attached to the release. The model file is the same
`demo26m.bin` as v0.1.0, so only the binary changed.

## What it is

- **26.35M-parameter byte-level transformer**: 3 layers, d_model=768, 12 query /
  4 KV heads of 64, SwiGLU FFN 3072, RoPE, tied byte head, vocab 257 (raw bytes
  plus an unused id). 25.95M of the parameters are ternary.
- **Weights are 2-bit codes.** Every block projection is exported as four
  codes per byte plus one fp32 scale per output row. The file is 8.20 MB.
- **Packed 2-bit matmul.** The shipped file stores four codes per byte. The
  loader relabels them in memory to `{1,2,0} = {weight + 1}`; the kernel reads
  the packed bytes, extracts the four code planes with three 16-bit shifts and
  four masks, and feeds them to `vpmaddubsw`/`vpmaddwd` (AVX2). It never
  materialises an int8 copy of the weights: 6.60 MB of codes are read per token,
  not 25.95 MB. Activations are quantised to int8 with one scale per vector; the
  int32 dot is multiplied by the activation scale and the row's weight scale
  once. No fp32 copy of a ternary weight exists at any point.
- **The v0.1.0 int8 kernel is still there** behind `--kernel int8` for the byte
  comparison: it unpacks the codes to `{0,1,2}` int8 bytes at load and reads
  25.95 MB per token.
- **Byte tokenizer.** The model reads raw UTF-8 bytes; there is no BPE table to
  ship or load. `-p` is fed byte by byte.
- **KV cache.** Standard per-layer GQA cache, `6,144` bytes per token
  (3 layers x 2 x 4 KV heads x 64 x 4 bytes). The cache is what makes generation
  linear in the number of generated tokens.

## Measured

Host: Intel Xeon E5-2640 v4 @ 2.40 GHz (10 cores, 20 hardware threads), AVX2,
g++ `-O3 -funroll-loops -march=native`. The host is shared: a training job and a
browser were running during these runs, load average 2.8-3.1 on 20 CPUs. The
numbers are medians of 15 runs of the same 128 greedy tokens, with the observed
range in brackets.

```
$ ./dorm -m model/demo26m.bin -p "The capital of France is" -n 128 --greedy --stats
The capital of France is a strong and some of the construction of the construction of the construction of the construction of the construction of the st
tokens=128 seconds=0.054 tok_s=2380.3 ms_per_token=0.42
bytes_read_per_token=7409664 ternary_bytes_per_token=6595584 head_bytes_per_token=789504 kv_bytes_per_token=6144
kernel=packed threads=8 weight_bytes=8196096 packed_ternary_bytes_per_token=6595584 resident_codes_bytes_per_token=0
params_ternary=25952256 layers=3 d_model=768 vocab=257
```

That run is one of the fifteen (median 2,511; this one is 2,380).

| | single thread | 8 threads |
|---|---:|---:|
| tokens/sec, v0.1.0 int8 path | 401 (343-431) | not available (v0.1.0 is single-threaded) |
| tokens/sec, int8 kernel in this binary | 459 (387-508) | 1,794 (1,539-1,968) |
| tokens/sec, packed kernel | **935** (827-1,092) | **2,511** (2,288-2,726) |
| bytes read per token, int8 kernel | 26,873,856 | 26,873,856 |
| bytes read per token, packed kernel | 7,409,664 | 7,409,664 |
| of which packed ternary codes + scales | 6,595,584 | 6,595,584 |
| of which fp32 head | 789,504 | 789,504 |
| of which embedding row + norm gains | 24,576 | 24,576 |
| KV bytes per token | 6,144 | 6,144 |
| held-out BPB of the checkpoint (step 8999) | 1.74 | 1.74 |
| model file | 8.20 MB | 8.20 MB |
| batch/prefill | none | none |

The low end of each range is a co-tenant stall during that run, not a
steady-state number: the five runs alternated between 2.5k and 1.1k tok/s at 8
threads. The medians are the numbers to compare.

The byte rows are the runtime counters printed by `--stats`, not file-size
arithmetic: the matvec row loops add the bytes they load, and the embedding row
and norm gains are added where they are read.
`resident_codes_bytes_per_token=0` in the packed path confirms that the 25.95 MB
int8 array is never materialised. `--kernel int8` keeps the v0.1.0 path alive
for the comparison and reads 26.87 MB per token.

The packed kernel is 2.0x the int8 kernel single-threaded and 1.4x at 8 threads.
It is not the 4x that the traffic cut predicts because the decode is ALU-bound:
seven p0 ops per 128 weights (three shifts, four `vpmaddubsw`, one `vpmaddwd`
per eight chunks) against 4x fewer bytes. On an isolated matvec mix 8 threads
gave 5.4x one thread (0.845 ms -> 0.155 ms per token); attention and the
activation quantiser stay on the calling thread and cost about 0.19 ms per
token. The 5,000 tok/s 8-thread and 1,300 tok/s single-thread targets are not
reached on this machine state; the measured medians are 2,511 and 935.

### Correctness check against the training code

`tools/validate.py` runs the fp32 PyTorch model and `dorm` on eight prompts and
compares the next-byte distribution:

```
top1_agreement=8/8
logit_diff mean=0.0487 max=0.2669
```

With the validation-only fp32-activation path (`--exact`), the logits match
PyTorch to `7.6e-6`; the remaining difference is the int8 activation quantiser.
The top-1 byte agrees on every prompt tested. This harness ran on the 17k-step
validation checkpoint; the 9k-step checkpoint in the shipped file is not retained,
so the check does not rerun against the binary's own Python weights.

**Limit: the default path is not bit-identical to Python.** On the same exported
checkpoint, 64 greedy tokens from the default packed kernel diverge from the fp32
PyTorch model at token 29 (29/64 prefix); only `--exact` matches 64/64. The 8/8
above is next-token top-1 on eight prompts, not long generation. The 64/64
checks below are runtime against runtime (packed vs int8, 1 vs 8 threads), not
against Python.

The packed kernel is integer-exact against the int8 kernel, and this release was
checked the stronger way: 64 greedy tokens are byte-for-byte identical to the
v0.1.0 binary on two prompts, at 1 and 8 threads, for both kernels, and from a
scalar (no-AVX2) build. The PyTorch 8-prompt harness above was not rerun in this
environment; the only numerical change since v0.1.0 is a reassociated attention
dot and a Cephes exp, both around 1e-7 relative.

## The binary

```
$ ./dorm -m model/demo26m.bin -p "def fibonacci(n):" -n 64
```

```
def fibonacci(n):
In
Archeology was really been the form of the Earth. It such as
```

That is the whole point of the honesty section below: the engine runs, the 26M
checkpoint saw 4.6M bytes and produces web-text continuations, not code.

CLI:

```
-m PATH       model file
-p TEXT       prompt, raw UTF-8 bytes
-n N          tokens to generate (default 64)
--temp F      sampling temperature (default 0.8, 0 = greedy)
--top-k N     top-k truncation (default 40, 0 = off)
--seed N      RNG seed
--stats       throughput and byte counts on stderr
--exact       fp32 activations, integer weights (validation only, ~30x slower)
--threads N   matvec worker threads (default 8; 1 = fixed to the calling thread)
--kernel K    packed (default, 2-bit codes decoded in the row loop) or int8
```

## Format

Little endian, magic `DORMRT01`:

```
u32 version=1
u32 n_layers, d_model, n_heads, n_kv_heads, head_dim, d_ffn, vocab, seq_len, rope, eos
f32 rope_base
u32 n_tensors
per tensor:
  u32 name_len, name
  u32 kind (0=fp32, 1=ternary)
  u32 rank, u32 dims[rank]
  kind 0: f32 data
  kind 1: u8 packed[rows * cols / 4], f32 scales[rows]
```

Ternary packing is the training repo's: `-1 -> 10`, `0 -> 00`, `+1 -> 01`,
four codes per byte, low bits first. The loader rewrites each code in memory to
`weight + 1` so the row loop can use it directly; the file on disk is unchanged.
A code 3, which the exporter never writes, is a load error rather than noise.

`tools/export.py` converts a `dormouse_train` `ckpt.pt` to this format. It
refuses configs the runtime cannot run (KDA, loops, MoE, factorised FFN,
factorised embeddings, BPE vocab) instead of writing a file that would be
silently wrong.

Development commands:

```
python tools/export.py --checkpoint ckpt.pt --out model/demo26m.bin
PYTHONPATH=<train>/src python tools/validate.py \
    --config tools/train_demo.toml --checkpoint ckpt.pt --model model/demo26m.bin
sh tools/bench.sh model/demo26m.bin 128
```

## Training

The shipped checkpoint is the 26M browser demo from the dormouse training
pipeline, config in `tools/train_demo.toml`: 3 GQA layers, ternary QAT from step
0, 9,000 steps x 2 x 256 bytes (4.6M bytes seen). It is an early demo
checkpoint, not a converged model.

## What this is not

- **Not a KDA runtime.** The 26M demo model is attention-only
  (`attn_pattern = ["gqa", "gqa", "gqa"]`), so there is no KDA state to carry
  and no KDA kernel here. The larger dormouse checkpoints mix KDA with a
  12-pass weight-shared loop and delta experts; this runtime implements none of
  that and the exporter refuses them.
- **Not a looped-depth runtime.** One pass over 3 blocks. No weight sharing
  across passes, no delta experts, no MoE, no tape/slots.
- **Not a BPE runtime.** Byte-level only.
- **Not faster than llama.cpp.** It is a 26M model; 935 tok/s on one thread and
  2,511 on eight is the honest number for this kernel on this host.
- **Not a chat model.** It continues bytes. It was trained on 4.6M bytes and
  will loop and hallucinate; held-out BPB is 1.74. The demo shows the engine,
  not model quality.
- **8 threads by default, and they do not fix the serial part.** The matvec row
  loop splits over output rows (`--threads N`; the calling thread takes one
  slice, 7 workers take the rest, all pinned to the process's allowed CPUs).
  The KV cache, attention and quantiser stay on the calling thread. Those serial
  stages cost about 0.19 ms/token, which is why 8 threads are not 8x one thread.
  Bytes read per token, measured: 7,409,664 packed (6,595,584 of ternary codes
  and scales) versus 26,873,856 with `--kernel int8`.
- **Not bit-identical to Python by default.** The int8 activation quantiser
drifts after the first few tokens; `--exact` is the only path that matches the
fp32 PyTorch model over a 64-token greedy decode.
- **Not portable SIMD.** The release binary was built on an AVX2 host; the
  scalar fallback builds and runs anywhere, slower. `make` builds for the
  machine it runs on.

## License

Apache-2.0. See `LICENSE`.
