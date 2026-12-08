Native C++17 inference for a 26.35M-parameter ternary (1.58-bit) byte-level
transformer. One binary, no Python at runtime.

Assets:
- `dorm` - Linux x86-64 binary, built with g++ -O3 -march=native on an AVX2 host
- `demo26m.bin` - 8.20 MB model: 3 GQA layers, d=768, SwiGLU 3072, byte vocab

Run:

    ./dorm -m demo26m.bin -p "The capital of France is" -n 64

Measured on Intel Xeon E5-2640 v4, one thread: 337 tok/s while the host ran
another training job (5-run median), 469 tok/s on an idle host. 6.60 MB of
packed ternary weights per token (25.95 MB of unpacked int8 codes read by the
kernel), 6,144 B of KV per token. Next-byte top-1 agrees with the fp32 PyTorch
model on 8/8 validation prompts.

The model is an early demo checkpoint (9,000 steps, 4.6M bytes seen, held-out
BPB 1.74), not a chat model. The runtime is attention-only: the exported graph
has no KDA layers, no looped depth, no MoE. See the README for the full "what
this is not".
