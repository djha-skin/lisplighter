# Device-resident Vulkan compute arena

This optional FP32 inference backend records operations against one bounded,
host-coherent Vulkan storage buffer. The Lisp graph owns tensor shapes and
lifetimes. Upload immutable weights once and encoded inputs at the start of
inference; perform matmul, embedding, normalization, softmax, elementwise
operations, pooling and layout transformations on-device. Read only final
outputs. Explicit shader-memory barriers order reused intermediate slices.
No Python, CPU neural-network runtime, or privileged operations in inference.

Build with Vulkan SDK headers/loader and glslang:
```sh
make
python3 smoke.py            # NumPy is used for independent tests only
python3 shared-smoke.py     # Raspberry Pi 4: Vulkan -> QPU -> Vulkan
python3 batch-smoke.py      # 8/16/32 independent attention products
```
Use `VK_DRIVER_FILES` to select a hardware ICD where appropriate. The device
selector rejects software devices and unsupported vendors. The C ABI checks
operation-specific dimensions, dispatch limits and arena ranges; the planner
must also ensure non-overlapping output/input slices except supported in-place
elementwise and normalization operations. A device belongs to one sequential
graph recorder. Arena marks permit scratch reuse after dependent dispatches
have been recorded. The default path is standard Vulkan.

## Optional hardware-specific DMA-BUF matrix backend

On V3D, opt in with `(open-arena library shaders :shared-qpu t)`.
The device exports its Vulkan arena as a DMA-BUF and imports it on the
user-authorized V3D render node. The direct QPU microkernel and its uniforms
live in a separate bounded BO. Explicit external queue-family ownership
transfers and completion waits surround each QPU submission; the next
Vulkan operation uses the same allocation. No intermediate host copies
and no new permission changes. If DMA-BUF export or direct QPU fails, the
context reports an error; it does not silently fall back or change access.
The generic Vulkan path does not require DMA-BUF or the Broadcom render node.

The two embedded QPU variants are derived from the pinned MIT
[Idein SGEMM example](https://github.com/Idein/py-videocore6/tree/175741a389348a739a7d2bf559b9d302d7e390a9)
and LispLighter's previously reviewed packed-A microkernel.
`generate-shared-kernels.py` reproducibly verifies both hashes.
See `../qpu-backend/KERNEL-LICENSE`. The overwrite variant removes reads of
old C and alpha/beta arithmetic (fixed alpha=1,beta=0), leaving the reviewed
output stores. The batch variant adds an outer loop over disjoint contiguous
matrices and distributes head sequences over eight QPUs. Smoke tests
deliberately initialize C to NaN and verify all output values. No model
weights, compiled binaries or generated SPIR-V are included in Git.

`arena-profile` reports GPU timestamp time per shader, submit/wait and
shared-QPU time separately. They are not all independent wall-clock stages.
The optional direct and register-tiled Vulkan GEMMs and first fused
attention shader are retained as research alternatives; on the measured
Pi they were slower than the selected batched-QPU and tiled fallback.

## Verified workload
Scruffy's pretrained 942,057-parameter Pawn (eight legal input fixtures,
128 repeated boards, FP32 checkpoint interpretation) gave:
- Vulkan-only resident graph 32.55 s;
- shared direct QPU linears 15.56 s;
- short-row normalization 10.11 s;
- GPU 2-D layout 9.72 s;
- overwrite QPU 9.11 s;
- batched direct QPU attention 7.40 s;
- packed-layout fusion 6.00/6.03 s.

No intermediate readback, policy/value errors below 3.9e-5/4e-6,
no thermal throttling. This is not a strength benchmark. The earlier
hybrid CPU/GPU pipeline is still faster (3.20 s), so the resident path is
an experimental basis for GPU architectural work.

### Adaptive partitioning
For 16-column-aligned tensors the same reviewed QPU microkernel can use
2×4, 4×2, or 8×1 row/column partitions (all eight QPUs). Use the first
valid grid in that order; alternatively preferring more row partitions
was slower on the tested Pawn workload. This permits widths 96 and 288
without rounding up to 128 and 320. Five shape tests, including 64×96×288
and 128×192×96, matched CPU within 1.91e-5.

### K-depth latency hiding and tall matrices
The reviewed microkernel can safely process 8192 rows in the shared arena;
large 8192×24×96, 8192×96×288 and 8192×192×96 tests matched reference within
1.79e-7 with scaled test inputs. This avoids splitting one projection into
four separate handoffs. For K≥2 a new reproducible prefetch variant issues
the next exact A/B TMU pair before consuming the previous pair, with at
most four outstanding reads and a final drain. It preserves accumulation
order and never reads past K. K=1 uses the previous exact overwrite
variant. Generator SHA256s for prefetch and batched-prefetch respectively:
`1dedb0e47b695d044aa8889ab9c615dec15d29b745d97dec6172fe3af4f6236d`,
`42060f18d3ebb283117e07e1c9be565df7eeddee14e01bd5cbae2452ea931d23`.
After adaptive narrow padding, the large-grid/prefetch combination reduced
the fully resident Pawn 128-board time from 5.816s to 4.984s and 384-visit
search from 19.296s to 16.516s. Same exact numerical reference tolerance,
legal move, batch occupancy, no thermal throttle. The simple 4× loop
unroll was marginal; tile-major B and more row partitions were slower
for a full batch. A 16-thread matrix variant and a more aggressive
pipeline variant failed small numerical tests and were discarded.

### Row reduction and layout address hoisting
Four independent partial sums for RMS variance and four-way max for
softmax shorten dependency chains. The packed row destination base and
stride are invariant and are now calculated outside the loops.
`normrow-smoke.py` tests 108 combinations of operator, layout and
odd/even widths against independent NumPy, including the duplicate
packed output. The actual 128-board Pawn graph dropped to 4.484s
(4.388s with the Scruffy equal-stride residual add shortcut), with
policy error 3.53e-5, value error 3.82e-6 and no thermal throttling.

The recurrent head layouts (four heads, 64 tokens, 24 channels) have
constant-divisor fast paths in the 4D strided shader; other shapes use
the original generic code. The new independent `strided-smoke.py` checks
exact transposes for batches 1–3 with both 288/320 padded projections.
Actual full Pawn batch improved from 4.388 to 4.208s in two runs,
384-visit search 14.788s, unchanged numerical parity and no throttle.

### Scheduling arithmetic in QPU branch delay slots
The prefetch kernel now computes its SIMD lane byte displacement once
per tile and fills the three K-loop branch delay slots with the final
rotate, multiply/add and accumulation. No new loads and no change to
accumulation order or K=1 fallback. The current reproducible hashes
supersede the earlier prefetch hashes above:
`6e52fdcdb703fb270931497c07d48f7a04904ae1043f37bf90005a5c6a8e7307`;
`09ef81ce3176bc14c289e001ad05ecd1753afdd051b70f9d6aae6068b1aa84f5`.
The independent softmax reduction additionally uses four partial sums.
All shape and batch tests, the three tall projections and all 108
normalization checks passed; actual 128-board Pawn batches 4.000/3.980s
(32.16 boards/s), 384-visit searches 13.788/13.904s, same move and
occupancy, max 3.53e-5 policy logit and 5.01e-6 value logit reference
difference, no throttle. The interleaved Q/K normalization and fused
scale/bias softmax prototypes were performance-neutral and not retained.

### Vulkan specialization constants and sub-operation profiling
The resident backend builds specialized element pipelines for each of the
eight operations and row-normalization pipelines for each operation/layout
pair. Vulkan's compile-time constants remove the inactive code paths,
while the existing general validation and arbitrary widths remain.
The new profile prints individual element and normalization costs.
Independent `element-smoke.py` validates all eight operations, odd/even
dimensions and packed outputs; all 108 normalization controls pass.
On a full 128-board Pawn batch, element time 1.081s -> 0.672s and
row normalization 0.789s -> 0.591s, latency 3.976 -> 3.372/3.368s
(38 boards/s). 384-visit real search 12.108s, same e2e4 and batch
occupancy, reference errors unchanged and no thermal throttle.

Packed/contiguous element output and layout operations are now specialized
too, as are the already-tested frequent head transpose paths (generic
arbitrary strided fallback remains). Exact transpose and matrix smoke
tests, independent element checks and the actual search all pass.
128-board measured 3.312/3.224s, 384-visit search 11.652s. Fixed-width
specialization was less compelling and is not required by the library.

### Shape-level QPU profile
The shared GPU profiler additionally reports aggregate wait time and calls
for each distinct matrix shape and batch size (bounded to 128 distinct
shapes). With the 128-board Pawn workload the dominant matrix wait times
were 8192×96×384 (0.448s), 8192×96×288 (0.334s), 8192×192×96 (0.219s), and
8192×96×96 (0.113s). A 32-row paired-panel alternative sharing one B vector
passed numerical checks but did not beat the existing kernel: 3.536s
without prefetch, 3.424s with a bounded triple, 3.236/3.248s with interleaved
loads, compared to 3.224s for the existing full graph. No paired kernel
is included. This profile is useful for prioritizing later GPU research.
