// Shared workgroup 8x8 tiles; every invocation reaches both barriers even
// on partial edge tiles. Rows are batch samples, columns output features.
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<storage, read> dims: array<u32>;
var<workgroup> tile_a: array<array<f32, 8>, 8>;
var<workgroup> tile_b: array<array<f32, 8>, 8>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let m = dims[0];
    let k = dims[1];
    let n = dims[2];
    var sum = 0.0;
    for (var base = 0u; base < k; base += 8u) {
        var x = 0.0;
        var y = 0.0;
        if (id.y < m && base + lid.x < k) {
            x = a[id.y * k + base + lid.x];
        }
        if (id.x < n && base + lid.y < k) {
            y = b[(base + lid.y) * n + id.x];
        }
        tile_a[lid.y][lid.x] = x;
        tile_b[lid.y][lid.x] = y;
        workgroupBarrier();
        for (var q = 0u; q < 8u; q += 1u) {
            sum += tile_a[lid.y][q] * tile_b[q][lid.x];
        }
        workgroupBarrier();
    }
    if (id.y < m && id.x < n) {
        c[id.y*n + id.x] = sum;
    }
}
