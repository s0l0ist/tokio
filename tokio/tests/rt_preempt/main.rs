#![cfg(all(
    tokio_unstable,
    any(unix, windows),
    feature = "full",
    feature = "preempt",
    not(loom)
))]

mod block_in_place;
mod budgets;
mod builder;
mod fair_groups;
mod metrics;
mod scheduling;
mod shutdown;

use std::hint::black_box;
use std::time::{Duration, Instant};

use tokio::runtime::{Builder, Runtime};

pub(crate) fn build_preempt_rt(workers: usize, slice: Duration, max_threads: usize) -> Runtime {
    Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_all()
        .enable_preempt(slice)
        .preempt_max_threads(max_threads)
        .build()
        .expect("build preemptive runtime")
}

pub(crate) fn spin_cpu(duration: Duration) -> u64 {
    let start = Instant::now();
    let mut acc = 0_u64;
    while start.elapsed() < duration {
        acc = acc.wrapping_add(black_box(1));
    }
    acc
}

#[inline(never)]
pub(crate) fn spin_work(iters: u64) -> u64 {
    let mut x = black_box(0x9e37_79b9_7f4a_7c15_u64);
    for _ in 0..iters {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    }
    black_box(x)
}

pub(crate) fn calibrate_chunk_iters(target_ms: f64) -> u64 {
    let _ = spin_work(200_000);
    let probe = 5_000_000_u64;
    let start = Instant::now();
    let _ = spin_work(probe);
    let elapsed_ms = (start.elapsed().as_secs_f64() * 1e3).max(0.01);
    ((probe as f64 / elapsed_ms) * target_ms).max(1_000.0) as u64
}
