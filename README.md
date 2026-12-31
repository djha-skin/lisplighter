# LispLighter

A small, standalone Common Lisp machine-learning library, using Lisp-Stat
arrays and reverse-mode automatic differentiation. This is an early
research implementation, not a finished PyTorch replacement.

- CPU reference: typed rank-2 arrays, differentiable tensor algebra,
  recurrent cells, sparse affine layers, dense/normalization/attention.
- Optional CFFI/Vulkan backend. CPU semantics are the numerical reference.
- Raspberry Pi compute performance is a research priority; optimized
  kernels must pass numerical parity before becoming defaults.

## Develop

Use Roswell/SBCL and OCICL as in the existing Scruffy project.

```sh
ocicl install
./test.ros
```

Optional Vulkan: build `vulkan-backend` with Cargo on a computer with
Vulkan. Run `./vulkan-smoke.ros <path-to-library>` to verify forward
and gradient parity. No GPU is needed to load or test the CPU system.

The code is derived from the existing Scruffy experiments, preserving
their CPU semantics while moving general operations into a separate
library. Scruffy is an application of LispLighter, not a dependency.

## ONNX reference model loader

The optional `lisplighter/onnx` system streams protobuf graph metadata
and decodes raw FP32 and integer initializers on demand. It also supports
an operator runtime. Inspect a local model without loading every weight:

```sh
./inspect-onnx.ros path/to/model.onnx
./inspect-onnx.ros # independent binary fixture test
```

`lisplighter/graph` executes a typed, contiguous N-dimensional subset of
ONNX operators in native Lisp. The currently supported operators include
MatMul, broadcasting Add/Mul, Reshape, Transpose, LayerNormalization,
Softmax, Relu, Sigmoid, Softplus, Tanh, Concat, Expand, Gather, Slice,
Shape and Split. This is a reference inference runtime, not general
ONNX compatibility or full ONNX autodiff.

`lisplighter/blas` supports explicit CBLAS LP64/ILP64 interfaces.
`lisplighter/graph-vulkan` replaces the FP32 matrix backend with the
existing pinned Vulkan API; non-matrix graph operators remain CPU
reference operations. Tensor outputs are checked against the CPU and an
independent reference before speed comparisons.

Reference validation on the local Leela 82.58M-weight model:
all 795 operators, two deterministic numerical inputs, policy maximum
absolute errors 3.82e-6 (BLAS) and 6.32e-6 (Intel UHD620 Vulkan).
WDL max absolute errors below 1.8e-6. No model weights included.

On a quiet Pi 4, the synthetic complete 82.58M Leela reference forward
passes fell from 15.61/15.47 s (original Vulkan) to 8.24/8.08 s (native
QPU hybrid), 5.72/5.60 s (padded skinny QPU scheduling), and **3.05/2.91 s**
after specializing contiguous FP32 broadcasting, transpose and row
normalization. All outputs preserve the same independent-reference
errors. The synthetic inputs test numerical parity, not playing strength.
The optional QPU backend is documented under qpu-backend/README.md.
