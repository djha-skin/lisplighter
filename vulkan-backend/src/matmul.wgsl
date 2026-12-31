// Portable scalar FP32 baseline; tiled kernels can follow after measurement.
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<storage, read> dims: array<u32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.y;
    let col = id.x;
    let m = dims[0];
    let k = dims[1];
    let n = dims[2];
    if (row >= m || col >= n) { return; }
    var value = 0.0;
    for (var i = 0u; i < k; i += 1u) {
        value += a[row * k + i] * b[i * n + col];
    }
    c[row * n + col] = value;
}
