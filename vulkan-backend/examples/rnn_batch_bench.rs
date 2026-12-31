//! RNN-friendly end-to-end host FP32 GEMM benchmark; all transfer included.
use lisplighter_vulkan::*;
use std::{
    ffi::{c_void, CStr},
    hint::black_box,
    ptr,
    time::Instant,
};
struct Context(*mut c_void);
impl Drop for Context {
    fn drop(&mut self) {
        unsafe { ll_vk_destroy(self.0) }
    }
}
fn check(status: i32) {
    if status != 0 {
        let mut e = vec![0; unsafe { ll_vk_last_error(ptr::null_mut(), 0) } + 1];
        unsafe {
            ll_vk_last_error(e.as_mut_ptr(), e.len());
        }
        panic!("{}", String::from_utf8_lossy(&e));
    }
}
fn cpu(a: &[f32], b: &[f32], out: &mut [f32], k: usize, n: usize) {
    out.fill(0.);
    for (ar, or) in a.chunks_exact(k).zip(out.chunks_exact_mut(n)) {
        for (x, br) in ar.iter().zip(b.chunks_exact(n)) {
            for (o, y) in or.iter_mut().zip(br) {
                *o += x * y;
            }
        }
    }
}
fn measure(mut f: impl FnMut(), batch: usize) -> f64 {
    f();
    f();
    let mut times = [0.; 5];
    for t in &mut times {
        let start = Instant::now();
        for _ in 0..batch {
            f();
        }
        *t = start.elapsed().as_secs_f64() * 1e6 / batch as f64;
    }
    times.sort_by(f64::total_cmp);
    times[2]
}
fn gpu(
    ctx: &Context,
    a: &[f32],
    b: &[f32],
    o: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    variant: usize,
) {
    let status = unsafe {
        if variant == 0 {
            ll_vk_matmul(
                ctx.0,
                a.as_ptr(),
                a.len(),
                b.as_ptr(),
                b.len(),
                o.as_mut_ptr(),
                o.len(),
                m as u32,
                k as u32,
                n as u32,
            )
        } else {
            ll_vk_matmul_prepared(
                ctx.0,
                a.as_ptr(),
                a.len(),
                b.as_ptr(),
                b.len(),
                o.as_mut_ptr(),
                o.len(),
                m as u32,
                k as u32,
                n as u32,
                (variant - 1) as u32,
            )
        }
    };
    check(status);
    black_box(o);
}
fn main() {
    let mut raw = ptr::null_mut();
    check(unsafe { ll_vk_create(&mut raw) });
    let ctx = Context(raw);
    let mut name = [0; 256];
    check(unsafe { ll_vk_name(ctx.0, name.as_mut_ptr(), name.len()) });
    println!("GPU: {:?}", unsafe { CStr::from_ptr(name.as_ptr().cast()) });
    println!("m,k,n,cpu_us,scalar_alloc_us,scalar_prepared_us,tiled_prepared_us,tiled_speedup,max_abs_error");
    for (m, k, n) in [
        (32, 4, 32),
        (256, 64, 4),
        (256, 64, 8),
        (64, 64, 16),
        (256, 64, 16),
        (256, 16, 16),
        (256, 64, 32),
        (256, 32, 32),
        (1024, 64, 32),
        (1024, 32, 32),
        (1024, 64, 64),
        (4096, 64, 64),
        (64, 1024, 64),
        (256, 256, 256),
    ] {
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 29) as f32 - 14.) / 15.).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i % 31) as f32 - 15.) / 16.).collect();
        let mut r = vec![0.; m * n];
        let mut o = vec![0.; m * n];
        let batch = (1_000_000 / (m * k * n)).clamp(1, 256);
        let cpu_us = measure(
            || {
                cpu(black_box(&a), black_box(&b), &mut r, k, n);
                black_box(&r);
            },
            batch,
        );
        let mut times = [0.; 3];
        let mut max = 0.0f32;
        for variant in 0..3 {
            times[variant] = measure(|| gpu(&ctx, &a, &b, &mut o, m, k, n, variant), 1);
            assert!(o.iter().all(|x| x.is_finite()));
            let err = o
                .iter()
                .zip(&r)
                .map(|(x, y)| (x - y).abs())
                .fold(0., f32::max);
            assert!(err < 2e-5 * k as f32);
            max = max.max(err);
        }
        println!(
            "{m},{k},{n},{cpu_us:.3},{:.3},{:.3},{:.3},{:.4},{max:.3e}",
            times[0],
            times[1],
            times[2],
            cpu_us / times[2]
        );
    }
}
