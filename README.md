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

## What it is

- **26.35M-parameter byte-level transformer**: 3 layers, d_model=768, 12 query /
  4 KV heads of 64, SwiGLU FFN 3072, RoPE, tied byte head, vocab 257 (raw bytes
  plus an unused id). 25.95M of the parameters are ternary.
- **Weights are 2-bit codes.** Every block projection is exported as four
  codes per byte plus one fp32 scale per output row. The file is 8.20 MB.
- **Integer matmul.** At load the 2-bit codes are unpacked to
  `{0,1,2} = {code-1, 0, code+1}` bytes. A token's activations are quantised to
  int8 with one scale per vector, and the dot product is `int8 x uint8 -> int32`
  (`vpmaddubsw`/`vpmaddwd` on AVX2). The result is multiplied by the activation
  scale and the row's weight scale once. No fp32 copy of a ternary weight exists
  at any point.
- **Byte tokenizer.** The model reads raw UTF-8 bytes; there is no BPE table to
  ship or load. `-p` is fed byte by byte.
- **KV cache.** Standard per-layer GQA cache, `6,144` bytes per token
  (3 layers x 2 x 4 KV heads x 64 x 4 bytes). The cache is what makes generation
  linear in the number of generated tokens.

## Measured

Host: Intel Xeon E5-2640 v4 @ 2.40 GHz, AVX2, one thread, g++ `-O3 -march=native`.
The host was also running another training job during the benchmark, so the
number below is the conservative one.

```
$ ./dorm -m model/demo26m.bin -p "The capital of France is" -n 128 --greedy --stats
The capital of France is a strong and some of the construction of the construction of the construction of the construction of the construction of the st
tokens=128 seconds=0.380 tok_s=337.0 ms_per_token=2.97
weight_bytes=8196096 packed_ternary_bytes_per_token=6595584 resident_codes_bytes_per_token=25952256 kv_bytes_per_token=6144
params_ternary=25952256 layers=3 d_model=768 vocab=257
```

| | |
|---|---:|
| tokens/sec, 128 tokens, greedy | **337** median under co-tenant load (5 runs, 333-363) |
| tokens/sec, same binary, idle host | **469** median (5 runs, 432-473) |
| ms/token at 337 tok/s | 2.97 |
| held-out BPB of the checkpoint (step 8999) | 1.74 |
| model file | 8.20 MB |
| packed ternary weights read per token | 6,595,584 B |
| int8 code array read by the kernel per token | 25,952,256 B |
| KV bytes per token | 6,144 B |
| batch/prefill | none: the prompt is processed one token at a time |

The last two byte rows are both true and mean different things: the shipped file
stores 2 bits per weight (6.60 MB of codes), while this kernel keeps the unpacked
int8 codes in RAM (25.95 MB) and reads those. A packed-bit kernel would read 4x
less and is the obvious next optimisation; it was not faster on this CPU in the
time available.

### Correctness check against the training code

`tools/validate.py` runs the fp32 PyTorch model and `dorm` on eight prompts and
compares the next-byte distribution:

```
top1_agreement=8/8
logit_diff mean=0.0487 max=0.2669
```

With the validation-only fp32-activation path (`--exact`), the logits match
PyTorch to `7.6e-6`; the remaining difference is the int8 activation quantiser.
The top-1 byte agrees on every prompt tested.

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
--exact       fp32 activations, integer weights (validation only, ~10x slower)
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
four codes per byte, low bits first. The runtime refuses a file whose shapes do
not match its supported graph.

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
- **Not faster than llama.cpp.** It is a 26M model on one CPU thread;
  337-469 tok/s is the honest number for this kernel on this host.
- **Not a chat model.** It continues bytes. It was trained on 4.6M bytes and
  will loop and hallucinate; held-out BPB is 1.74. The demo shows the engine,
  not model quality.
- **Not portable SIMD.** The release binary was built on an AVX2 host; the
  scalar fallback builds and runs anywhere, slower. `make` builds for the
  machine it runs on.

## License

Apache-2.0. See `LICENSE`.
