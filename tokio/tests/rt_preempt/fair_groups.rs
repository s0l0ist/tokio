use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::runtime::Builder;

use crate::{build_preempt_rt, calibrate_chunk_iters, spin_cpu, spin_work};

/// Verifies `FairGroup` tasks wake parked workers when all workers are idle
/// and execute across multiple workers without missed wakeups.
#[test]
fn preempt_fair_group_wakes_idle_workers_in_parallel() {
    let workers = 4;
    let rt = build_preempt_rt(workers, Duration::from_millis(2), workers * 8);

    // Let all workers settle into idle parking before submitting group work.
    std::thread::sleep(Duration::from_millis(25));

    let group = rt.create_fair_group(200).expect("fair group");
    let peak = Arc::new(AtomicUsize::new(0));
    let in_flight = Arc::new(AtomicUsize::new(0));

    let started = Instant::now();
    let per_task = Duration::from_millis(100);
    let handles: Vec<_> = (0..workers)
        .map(|_| {
            let in_flight = Arc::clone(&in_flight);
            let peak = Arc::clone(&peak);
            group.spawn(async move {
                let current = in_flight.fetch_add(1, Ordering::AcqRel) + 1;
                peak.fetch_max(current, Ordering::AcqRel);
                let out = black_box(spin_cpu(per_task));
                in_flight.fetch_sub(1, Ordering::AcqRel);
                out
            })
        })
        .collect();

    rt.block_on(async {
        for handle in handles {
            handle.await.expect("fair group task completed");
        }
    });
    let wall = started.elapsed();

    assert!(
        peak.load(Ordering::Acquire) >= 2,
        "expected fair group tasks to fan out across parked workers, peak={}",
        peak.load(Ordering::Acquire)
    );
    assert!(
        wall < per_task * 3,
        "fair group tasks took too long (missed wakeup or 1-core serialization): wall={wall:?}"
    );
}

#[test]
fn preempt_fair_group_inherits_across_tokio_spawn_and_bills_group_usage() {
    let rt = build_preempt_rt(2, Duration::from_millis(2), 16);

    let group = rt.create_fair_group(100).expect("fair group available");
    let other = rt.create_fair_group(200).expect("fair group available");

    rt.block_on(async {
        let other_for_root = other.clone();
        let root = group.spawn(async move {
            // Explicit spawn into another group must override inheritance and
            // restore the parent group scope afterward.
            let explicit = other_for_root.spawn(async {
                for _ in 0..3 {
                    black_box(spin_cpu(Duration::from_millis(4)));
                    tokio::task::yield_now().await;
                }
            });
            let mut children = Vec::new();
            for _ in 0..4 {
                children.push(tokio::spawn(async {
                    black_box(spin_cpu(Duration::from_millis(12)));
                }));
            }
            explicit.await.expect("explicit group task completed");
            for child in children {
                child.await.expect("child task completed");
            }
        });
        root.await.expect("root group task completed");
    });

    assert!(
        group.usage() >= Duration::from_millis(10),
        "child tasks spawned via tokio::spawn must inherit parent FairGroup and bill usage, got {:?}",
        group.usage()
    );
    assert!(group.vruntime() > 0);
    assert!(
        other.usage() >= Duration::from_millis(2) && other.vruntime() > 0,
        "explicit cross-group spawn must bill target group, got usage={:?} vruntime={}",
        other.usage(),
        other.vruntime()
    );
}

#[test]
fn preempt_weighted_fair_groups_split_cpu_proportionally() {
    let rt = Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .enable_preempt(Duration::from_millis(2))
        .preempt_max_threads(16)
        .preempt_cpu_billing(true)
        .build()
        .expect("build fair-split rt");

    let low = rt.create_fair_group(100).expect("low group");
    let high = rt.create_fair_group(500).expect("high group");
    let chunk_iters = calibrate_chunk_iters(0.5);

    let stop = Arc::new(AtomicBool::new(false));
    let low_chunks = Arc::new(AtomicU64::new(0));
    let high_chunks = Arc::new(AtomicU64::new(0));

    let mut handles = Vec::with_capacity(4);
    for _ in 0..2 {
        let stop = Arc::clone(&stop);
        let count = Arc::clone(&low_chunks);
        handles.push(low.spawn(async move {
            let mut acc = 0_u64;
            while !stop.load(Ordering::Relaxed) {
                acc = acc.wrapping_add(spin_work(chunk_iters));
                count.fetch_add(1, Ordering::Relaxed);
            }
            acc
        }));
    }
    for _ in 0..2 {
        let stop = Arc::clone(&stop);
        let count = Arc::clone(&high_chunks);
        handles.push(high.spawn(async move {
            let mut acc = 0_u64;
            while !stop.load(Ordering::Relaxed) {
                acc = acc.wrapping_add(spin_work(chunk_iters));
                count.fetch_add(1, Ordering::Relaxed);
            }
            acc
        }));
    }

    std::thread::sleep(Duration::from_millis(500));
    stop.store(true, Ordering::Release);
    rt.block_on(async {
        for h in handles {
            let _ = h.await;
        }
    });

    let lo = low_chunks.load(Ordering::Acquire);
    let hi = high_chunks.load(Ordering::Acquire);
    assert!(lo > 0, "low-weight group was starved completely");
    let ratio = hi as f64 / lo as f64;
    assert!(
        ratio >= 2.0,
        "expected weight 500 group to receive >2x CPU share of weight 100 group, got low={lo} high={hi} ratio={ratio:.2}x (usage low={:?} high={:?})",
        low.usage(),
        high.usage()
    );
}

#[test]
fn preempt_fair_group_spawn_after_runtime_drop_cancels_cleanly() {
    let rt = build_preempt_rt(2, Duration::from_millis(2), 8);
    let group = rt.create_fair_group(200).expect("fair group");
    drop(rt);

    let jh = group.spawn(async { 1_usize });
    let driver = Builder::new_current_thread()
        .build()
        .expect("helper runtime");
    let err = driver
        .block_on(jh)
        .expect_err("spawn on dropped runtime should cancel");
    assert!(
        err.is_cancelled(),
        "expected cancelled JoinError, got {err:?}"
    );
}

#[test]
fn preempt_interactive_ungrouped_task_preempts_saturating_fair_group() {
    // No I/O or time driver so `driver_overdue` cannot mask missing
    // `should_preempt_worker_with_ready` preemption when a FairGroup saturates
    // every worker with unyielding CPU polls.
    let rt = Builder::new_multi_thread()
        .worker_threads(2)
        .enable_preempt(Duration::from_millis(2))
        .preempt_max_threads(16)
        .build()
        .expect("build no-driver preempt rt");

    let group = rt.create_fair_group(500).expect("fair group");
    let started = Arc::new(AtomicUsize::new(0));
    let finished = Arc::new(AtomicUsize::new(0));

    let mut group_handles = Vec::with_capacity(2);
    for _ in 0..2 {
        let started = Arc::clone(&started);
        let finished = Arc::clone(&finished);
        group_handles.push(group.spawn(async move {
            started.fetch_add(1, Ordering::Release);
            let _ = black_box(spin_cpu(Duration::from_millis(160)));
            finished.fetch_add(1, Ordering::Release);
        }));
    }

    while started.load(Ordering::Acquire) < 2 {
        std::thread::yield_now();
    }

    // Ungrouped interactive probes must preempt the saturating FairGroup
    // workers well before the 160ms spins finish.
    let mut probe_latencies = Vec::with_capacity(3);
    for _ in 0..3 {
        let t0 = Instant::now();
        let (lat, finished_before_probe) = rt.block_on(async {
            let finished = Arc::clone(&finished);
            tokio::spawn(async move { (t0.elapsed(), finished.load(Ordering::Acquire)) })
                .await
                .expect("interactive probe completed")
        });
        assert_eq!(
            finished_before_probe, 0,
            "interactive probe waited for FairGroup tasks to finish (lat={lat:?})"
        );
        assert!(
            lat < Duration::from_millis(80),
            "interactive probe starved behind saturating FairGroup: {lat:?}"
        );
        probe_latencies.push(lat);
    }

    rt.block_on(async move {
        for h in group_handles {
            h.await.expect("fair group task completed");
        }
    });

    let stats = rt.preempt_stats().expect("preempt stats");
    assert!(
        stats.switches() > 0,
        "expected preemption switches for interactive probes, stats={stats:?}, latencies={probe_latencies:?}"
    );
}
