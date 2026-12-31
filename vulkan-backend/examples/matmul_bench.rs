//! End-to-end host FP32 -> Vulkan -> host vs allocation-free single-thread CPU.
//! Build with cargo rustc --release --example matmul_bench -- -C target-cpu=native.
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
fn check(code: i32) {
    if code != 0 {
        let mut buf = vec![0u8; unsafe { ll_vk_last_error(ptr::null_mut(), 0) } + 1];
        unsafe {
            ll_vk_last_error(buf.as_mut_ptr(), buf.len());
        }
        panic!("{}", String::from_utf8_lossy(&buf));
    }
}

// Row-major SAXPY with contiguous independent output columns;
// release native compiler can vectorize the inner loop, with no thread pool.
fn cpu(a: &[f32], b: &[f32], out: &mut [f32], k: usize, n: usize) {
    out.fill(0.0);
    for (ar, or) in a.chunks_exact(k).zip(out.chunks_exact_mut(n)) {
        for (x, br) in ar.iter().zip(b.chunks_exact(n)) {
            for (o, y) in or.iter_mut().zip(br) {
                *o += x * y;
            }
        }
    }
}
fn median_us(mut run: impl FnMut(), count: usize, batch: usize) -> f64 {
    let mut times = Vec::with_capacity(count);
    for _ in 0..count {
        let start = Instant::now();
        for _ in 0..batch {
            run();
        }
        times.push(start.elapsed().as_secs_f64() * 1e6 / batch as f64);
    }
    times.sort_by(f64::total_cmp);
    times[count / 2]
}
fn main() {
    let mut raw = ptr::null_mut();
    check(unsafe { ll_vk_create(&mut raw) });
    let ctx = Context(raw);
    let mut name = [0u8; 256];
    check(unsafe { ll_vk_name(ctx.0, name.as_mut_ptr(), name.len()) });
    println!(
        "GPU: {}",
        unsafe { CStr::from_ptr(name.as_ptr().cast()) }.to_string_lossy()
    );
    // Query hardware limits independently; do not attempt huge allocations.
    unsafe {
        let entry = ash::Entry::load().unwrap();
        let app = ash::vk::ApplicationInfo::default().api_version(ash::vk::API_VERSION_1_1);
        let instance = entry
            .create_instance(
                &ash::vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
            .unwrap();
        for physical in instance.enumerate_physical_devices().unwrap() {
            let props = instance.get_physical_device_properties(physical);
            if CStr::from_ptr(props.device_name.as_ptr()) == CStr::from_ptr(name.as_ptr().cast()) {
                println!(
                    "Max storage buffer bytes: {}; max dispatch groups: {:?}",
                    props.limits.max_storage_buffer_range,
                    props.limits.max_compute_work_group_count
                );
                let mem = instance.get_physical_device_memory_properties(physical);
                println!(
                    "Device memory heaps (bytes): {:?}",
                    mem.memory_heaps[..mem.memory_heap_count as usize]
                        .iter()
                        .map(|h| h.size)
                        .collect::<Vec<_>>()
                );
                break;
            }
        }
        instance.destroy_instance(None);
    }
    println!("m,k,n,cpu_us,gpu_us,gpu_speedup,host_matrix_bytes,max_abs_error");
    for (m, k, n) in [
        (32, 4, 32),
        (32, 32, 4),
        (64, 64, 64),
        (128, 128, 128),
        (256, 256, 256),
        (512, 512, 512),
    ] {
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 29) as f32 - 14.) / 15.).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i % 31) as f32 - 15.) / 16.).collect();
        let mut c = vec![0.; m * n];
        let mut g = vec![0.; m * n];
        let mut gpu = || {
            check(unsafe {
                ll_vk_matmul(
                    ctx.0,
                    a.as_ptr(),
                    a.len(),
                    b.as_ptr(),
                    b.len(),
                    g.as_mut_ptr(),
                    g.len(),
                    m as u32,
                    k as u32,
                    n as u32,
                )
            });
            black_box(&g);
        };
        cpu(&a, &b, &mut c, k, n);
        for _ in 0..3 {
            gpu();
        }
        let gpu_us = median_us(&mut gpu, 9, 1);
        let batch = (1_000_000 / (m * k * n)).clamp(1, 256);
        let cpu_us = median_us(
            || {
                cpu(black_box(&a), black_box(&b), &mut c, k, n);
                black_box(&c);
            },
            9,
            batch,
        );
        let err = c
            .iter()
            .zip(&g)
            .map(|(x, y)| (x - y).abs())
            .fold(0., f32::max);
        assert!(g.iter().all(|v| v.is_finite()));
        assert!(err < 2e-5 * k as f32);
        println!(
            "{m},{k},{n},{cpu_us:.3},{gpu_us:.3},{:.4},{},{err:.3e}",
            cpu_us / gpu_us,
            4 * (m * k + k * n + m * n)
        );
    }
}
