# Raspberry Pi 4 VideoCore VI direct-QPU backend

Optional Linux ARM64 native FP32 GEMM for compatible shapes (M multiple
of 32 and N multiple of 64). It uses one persistently mapped GEM BO and
the standard V3D DRM ioctls, not a privileged mailbox or Python at
inference time. The embedded kernel is the verified 8-QPU SGEMM from
the MIT-licensed upstream example in
[Idein/py-videocore6](https://github.com/Idein/py-videocore6/blob/175741a389348a739a7d2bf559b9d302d7e390a9/examples/sgemm.py).
See KERNEL-LICENSE and generator checksum. The bridge never executes a
different arbitrary shader file. No kernel, firmware or clock changes.

Build and test on a Pi 4 with Linux DRM headers:

```sh
make test
```

Use `lisplighter/graph-qpu` as a shape-specialized backend, with an
explicit backend for unsupported dimensions. The exported C context is
synchronous and requires exclusive, sequential access. A submission
error is fatal for that context; no silent CPU fallback.

Measured complete 82.58M reference network, two synthetic numerical
inputs on the quiet Pi 4: Vulkan 15.61/15.47s versus hybrid
QPU/Vulkan 8.24/8.08s, numerically identical errors versus the independent
reference. Native QPU smoke 3.5–3.7 GFLOPS for dominant 64-row FP32
projection shapes. This is not yet a full device-resident transformer.

A second measured scheduling improvement handles skinny matrices with
1–16 rows (N divisible by 128). Pad missing rows with zeros and assign
one 16-row panel across eight column partitions. No new GPU instructions
or model changes; discard padded outputs. The actual 82.58M reference
improved again to 5.72/5.60s (mean 5.66s) with unchanged parity errors,
381 of 402 matrix products per activation using direct QPU. Only 21
remaining small/ragged products use Vulkan. Large skinny matrix outputs
were independently checked against an FP32 CPU reference.
