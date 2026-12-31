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

## Opt-in resident inference

A second reviewed kernel differs only in its A-input address and step.
The host packs each 16-row A panel into contiguous columns, cutting
texture-cache misses in the actual graph by approximately 86%. By
itself this did not reliably improve wall time; combining it with
explicit resident B slices did.

```lisp
(let* ((device (lisplighter.graph-qpu:open-device library nil :cache-mib 128))
       (lisplighter.ndarray:*sgemm*
         (lisplighter.graph-qpu:make-sgemm device fallback
            :immutable-weights (lisplighter.graph:model-weights model))))
  (unwind-protect
       (lisplighter.graph:execute-model model inputs)
    (lisplighter.graph-qpu:close-device device)))
```

The opt-in cache allocates 1–128 MiB beyond the 16 MiB workspace,
fills once, and copies surplus matrices normally. Only explicitly
registered immutable FP32 initializer arrays are eligible; the Lisp
backend assigns unique device-lifetime keys to exact array-identity,
offset, K and N slices. Never register training weights or mutable
arrays. Reopen the context to invalidate weights. Unregistered dynamic
matrices are copied on every call. The original zero-cache kernel and
ABI remain unchanged. `profile` prints cache hits, avoided bytes, and
allocated bytes in use.

Both embedded kernels are reproducible with `generate-kernel.py`
against the pinned upstream source; pass `--contiguous` for the
packed-input version. Arbitrary code files remain disallowed.
`make test` checks both kernel modes, cached hits, the memory cap,
and changed dynamic inputs against a CPU reference.

On the exact 82.58M reference, three interleaved runs with two
fixtures each (common timing instrumentation):

| Mode | Cold mean | Warm mean | Overall mean |
|---|---:|---:|---:|
| Original | 2.912 s | 2.772 s | 2.842 s |
| Resident B only (prototype) | 2.949 s | 2.615 s | 2.782 s |
| Packed A + resident B | 2.605 s | 2.329 s | 2.467 s |

The integrated build without perf-counter instrumentation measured
2.600/2.316 s; policy/WDL/MLH numerical errors were unchanged from
the original reference. Every run avoided thermal throttling. The
128 MiB context retained 133,529,600 bytes and avoided 368,410,624
bytes of uploads across two activations. These timings are synthetic
numerical forward tests, not chess-strength measurements.
