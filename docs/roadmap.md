# Engineering roadmap (December 30, 2026)

1. Develop a clean independently tested Lisp machine learning library:
   rank-2 CPU reference, differentiable layers, general tensor graph,
   serialization, model loading and precision/device abstraction.
2. Scruffy v1: Leela-style 64-square attention model, policy and WDL
   outputs, MCTS/PUCT search; numerical parity with a local existing
   Leela network first. Target a separate ~128M parameter model for
   later training/distillation rather than constraining the architecture
   prematurely.
3. Profile actual single-position full activation on the Pi globally.
   Keep weights/activations resident, fuse kernels and profile arithmetic
   utilization; challenge correctness with reproducible precision tests.
4. Optimize for the Pi GPU; quantization only where parity/strength and
   speed justify it. Do not assume FP16 shader support or INT8 dot
   acceleration. 128-board batching and selective six-ply searches
   are deliberately deferred until the pipeline is efficient.
5. After a correct and strong baseline, measure model size/accuracy
   scaling and search strength, then explore novel architectures.

Existing experiments remain available in Scruffy; never publish local
model weights or private credentials.
