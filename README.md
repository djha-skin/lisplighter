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
and decodes raw FP32 and integer initializers on demand. It is not yet
an operator runtime. Inspect a local model without loading every weight:

```sh
./inspect-onnx.ros path/to/model.onnx
./inspect-onnx.ros # independent binary fixture test
```
