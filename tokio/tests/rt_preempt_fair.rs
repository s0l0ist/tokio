#![warn(rust_2018_idioms)]
#![cfg(all(
    tokio_unstable,
    feature = "full",
    feature = "preempt-fair",
    not(loom),
    not(miri),
    not(target_os = "wasi")
))]

#[cfg(panic = "unwind")]
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::runtime::preempt::ClockMode;
use tokio::runtime::{Builder, PreemptionConfig, TaskGroup, TaskGroupConfig};
use tokio::sync::mpsc;
use tokio::task::{coop, JoinSet};

fn spin_for(dur: Duration) {
    let start = Instant::now();
    let mut acc = 0u64;
    while start.elapsed() < dur {
        for i in 0..256u64 {
            acc = acc.wrapping_add(std::hint::black_box(i));
        }
    }
    std::hint::black_box(acc);
}

fn soft_cfg(soft_ms: u64) -> PreemptionConfig {
    PreemptionConfig::soft(Duration::from_millis(soft_ms)).tick_interval(Duration::from_millis(1))
}

#[cfg(feature = "preempt-hard")]
fn hard_only_cfg(hard_ms: u64) -> PreemptionConfig {
    PreemptionConfig::hard(Duration::from_millis(hard_ms)).tick_interval(Duration::from_millis(1))
}

#[cfg(feature = "preempt-hard")]
fn staged_cfg(soft_ms: u64, hard_ms: u64) -> PreemptionConfig {
    PreemptionConfig::staged(
        Duration::from_millis(soft_ms),
        Duration::from_millis(hard_ms),
    )
    .tick_interval(Duration::from_millis(1))
}

fn build_rt(is_mt: bool, workers: usize, cfg: PreemptionConfig) -> tokio::runtime::Runtime {
    if is_mt {
        Builder::new_multi_thread()
            .worker_threads(workers)
            .enable_all()
            .preemption(cfg)
            .build()
            .unwrap()
    } else {
        Builder::new_current_thread()
            .enable_all()
            .preemption(cfg)
            .build()
            .unwrap()
    }
}

#[cfg(feature = "preempt-hard")]
#[test]
fn task_group_try_current_tls_and_explicit_spawn_boundary() {
    for is_mt in [false, true] {
        let rt = build_rt(is_mt, 2, hard_only_cfg(3));
        rt.block_on(async {
            assert!(TaskGroup::try_current().is_none());

            let handle = tokio::runtime::Handle::current();
            let group = handle.create_task_group(TaskGroupConfig::new().weight(250));
            assert_eq!(group.weight(), 250);
            assert_eq!(group.active_tasks(), 0);

            // Plain `group.spawn` sets `TaskGroup::try_current()`, survives hard
            // suspension, and does NOT implicitly inherit onto plain `tokio::spawn`.
            let sibling_ran = Arc::new(AtomicBool::new(false));
            let sibling_flag = Arc::clone(&sibling_ran);
            let group_ref = group.clone();

            let grouped = group.spawn(async move {
                let before = TaskGroup::try_current().expect("expected current group before spin");
                assert!(before.ptr_eq(&group_ref));

                // Spin until hard preemption lets the companion run.
                let start = Instant::now();
                while !sibling_flag.load(Ordering::SeqCst)
                    && start.elapsed() < Duration::from_millis(500)
                {
                    spin_for(Duration::from_millis(1));
                }

                let after = TaskGroup::try_current()
                    .expect("expected current group preserved across hard suspension");
                assert!(after.ptr_eq(&group_ref));

                // Explicit boundary: plain `tokio::spawn` inside a grouped task
                // must NOT implicitly inherit the caller's group.
                let ungrouped_child = tokio::spawn(async { TaskGroup::try_current().is_none() })
                    .await
                    .unwrap();
                assert!(ungrouped_child);

                // Nested ungrouped LocalSet task polled inside `block_in_place`
                // on the same runtime must not leak the outer task's group
                // through TLS, and the outer task's group must remain intact
                // afterward.
                if is_mt {
                    let h = tokio::runtime::Handle::current();
                    let local_ungrouped = tokio::task::block_in_place(|| {
                        let local = tokio::task::LocalSet::new();
                        h.block_on(local.run_until(async {
                            tokio::task::spawn_local(async { TaskGroup::try_current().is_none() })
                                .await
                                .unwrap()
                        }))
                    });
                    assert!(local_ungrouped);
                    assert!(TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&group_ref)));
                }

                // Explicit opt-in via `TaskGroup::try_current()` works cleanly.
                let current = TaskGroup::try_current().unwrap();
                let explicit_child =
                    current
                        .spawn(async move {
                            TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&group_ref))
                        })
                        .await
                        .unwrap();
                assert!(explicit_child);
            });

            let companion = tokio::spawn(async move {
                assert!(TaskGroup::try_current().is_none());
                sibling_ran.store(true, Ordering::SeqCst);
            });

            companion.await.unwrap();
            grouped.await.unwrap();

            // Verify `JoinSet::spawn_in_group` and `Handle::spawn_in_group`.
            let mut set = JoinSet::new();
            let g1 = group.clone();
            set.spawn_in_group(&group, async move {
                TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g1))
            });
            assert!(set.join_next().await.unwrap().unwrap());

            let g2 = group.clone();
            let via_handle = handle
                .spawn_in_group(&group, async move {
                    TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g2))
                })
                .await
                .unwrap();
            assert!(via_handle);

            // Verify `active_tasks()` drops back to 0 on normal completion, abort, and panic.
            let aborted = group.spawn(std::future::pending::<()>());
            assert!(group.active_tasks() >= 1);
            aborted.abort();
            let _ = aborted.await;

            #[cfg(panic = "unwind")]
            {
                let panicked = group.spawn(async { panic!("intentional panic") });
                let _ = panicked.await;
            }

            // Wait briefly for task headers to finish deallocating on multi-thread.
            let deadline = Instant::now() + Duration::from_millis(200);
            while group.active_tasks() != 0 && Instant::now() < deadline {
                tokio::task::yield_now().await;
            }
            assert_eq!(group.active_tasks(), 0, "is_mt={is_mt}");
            assert!(group.cpu_time() > Duration::ZERO, "is_mt={is_mt}");
            assert!(group.vruntime() > Duration::ZERO, "is_mt={is_mt}");
        });
    }
}

#[test]
fn task_group_soft_weighted_fairness_asymmetric_fanout() {
    // 16 tasks in Group A (weight 100) vs 2 tasks in Group B (weight 100):
    // Under flat FIFO, Group B would get 2/18 = 11% of CPU.
    // Under TaskGroup CFS WFQ (including the 4-worker low-fanout case where
    // Group B's queue empties whenever both of its tasks execute concurrently),
    // Group B should get ~50% (assert >= 30%).
    for (is_mt, workers) in [(false, 1), (true, 2), (true, 4)] {
        let rt = build_rt(is_mt, workers, soft_cfg(2));
        rt.block_on(async {
            let handle = tokio::runtime::Handle::current();
            let group_a = handle.create_task_group(TaskGroupConfig::new().weight(100));
            let group_b = handle.create_task_group(TaskGroupConfig::new().weight(100));

            let stop = Arc::new(AtomicBool::new(false));
            let work_a = Arc::new(AtomicU64::new(0));
            let work_b = Arc::new(AtomicU64::new(0));
            let mut tasks = Vec::new();

            for _ in 0..16 {
                let stop = Arc::clone(&stop);
                let work = Arc::clone(&work_a);
                tasks.push(group_a.spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        spin_for(Duration::from_micros(250));
                        work.fetch_add(1, Ordering::Relaxed);
                        coop::consume_budget().await;
                    }
                }));
            }
            for _ in 0..2 {
                let stop = Arc::clone(&stop);
                let work = Arc::clone(&work_b);
                tasks.push(group_b.spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        spin_for(Duration::from_micros(250));
                        work.fetch_add(1, Ordering::Relaxed);
                        coop::consume_budget().await;
                    }
                }));
            }

            tokio::time::sleep(Duration::from_millis(160)).await;
            stop.store(true, Ordering::Relaxed);
            for t in tasks {
                t.await.unwrap();
            }

            let a = work_a.load(Ordering::Relaxed) as f64;
            let b = work_b.load(Ordering::Relaxed) as f64;
            let share_b = b / (a + b);
            assert!(
                (0.30..=0.70).contains(&share_b),
                "expected ~50% share for 2-task Group B vs 16-task Group A, got {:.1}% (a={a}, b={b}, cpu_a={:?}, cpu_b={:?}, is_mt={is_mt}, workers={workers})",
                share_b * 100.0,
                group_a.cpu_time(),
                group_b.cpu_time(),
            );
        });
    }

    // Weighted 3:1 ratio: Group A (weight 100, 8 tasks) vs Group B (weight 300, 4 tasks).
    for is_mt in [false, true] {
        let workers = if is_mt { 2 } else { 1 };
        let rt = build_rt(is_mt, workers, soft_cfg(2));
        rt.block_on(async {
            let handle = tokio::runtime::Handle::current();
            let group_a = handle.create_task_group(TaskGroupConfig::new().weight(100));
            let group_b = handle.create_task_group(TaskGroupConfig::new().weight(300));

            let stop = Arc::new(AtomicBool::new(false));
            let mut tasks = Vec::new();

            for _ in 0..8 {
                let stop = Arc::clone(&stop);
                tasks.push(group_a.spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        spin_for(Duration::from_micros(250));
                        coop::consume_budget().await;
                    }
                }));
            }
            for _ in 0..4 {
                let stop = Arc::clone(&stop);
                tasks.push(group_b.spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        spin_for(Duration::from_micros(250));
                        coop::consume_budget().await;
                    }
                }));
            }

            tokio::time::sleep(Duration::from_millis(160)).await;
            stop.store(true, Ordering::Relaxed);
            for t in tasks {
                t.await.unwrap();
            }

            let cpu_a = group_a.cpu_time().as_secs_f64();
            let cpu_b = group_b.cpu_time().as_secs_f64();
            let ratio = cpu_b / cpu_a.max(1e-9);
            assert!(
                (1.8..=4.8).contains(&ratio),
                "expected ~3:1 CPU ratio for weight 300 vs 100, got {:.2}x (cpu_a={:?}, cpu_b={:?}, is_mt={is_mt})",
                ratio,
                group_a.cpu_time(),
                group_b.cpu_time(),
            );
        });
    }
}

#[cfg(feature = "preempt-hard")]
#[test]
fn task_group_hard_weighted_fairness_in_suspended_queue() {
    // Non-yielding CPU loops trapped in SuspendedQueue under Hard preemption.
    // Single worker ensures all suspended entries live in one SuspendedQueue
    // and directly exercises `SuspendedQueue::pop_for_resume_by`.
    for is_mt in [false, true] {
        let rt = build_rt(is_mt, 1, hard_only_cfg(3));
        rt.block_on(async {
            let handle = tokio::runtime::Handle::current();
            let group_a = handle.create_task_group(TaskGroupConfig::new().weight(100));
            let group_b = handle.create_task_group(TaskGroupConfig::new().weight(300));

            let stop = Arc::new(AtomicBool::new(false));
            let mut tasks = Vec::new();

            // 5 non-yielding tasks in Group A vs 1 non-yielding task in Group B.
            // Under FIFO SuspendedQueue, Group B would get 1/6 = 16.7% CPU.
            // Under weighted CFS SuspendedQueue (300 vs 100), Group B should get ~75%.
            for _ in 0..5 {
                let stop = Arc::clone(&stop);
                tasks.push(group_a.spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        spin_for(Duration::from_micros(200));
                    }
                }));
            }
            {
                let stop = Arc::clone(&stop);
                tasks.push(group_b.spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        spin_for(Duration::from_micros(200));
                    }
                }));
            }

            tokio::time::sleep(Duration::from_millis(180)).await;
            stop.store(true, Ordering::Relaxed);
            for t in tasks {
                t.await.unwrap();
            }

            let cpu_a = group_a.cpu_time().as_secs_f64();
            let cpu_b = group_b.cpu_time().as_secs_f64();
            let ratio = cpu_b / cpu_a.max(1e-9);
            assert!(
                ratio >= 1.6,
                "expected weighted Group B (300, 1 task) to significantly outrun Group A (100, 5 tasks) in Hard SuspendedQueue, got {:.2}x (cpu_a={:?}, cpu_b={:?}, is_mt={is_mt})",
                ratio,
                group_a.cpu_time(),
                group_b.cpu_time(),
            );
        });
    }
}

#[test]
fn task_group_wake_time_demoted_routing_when_over_vruntime() {
    for is_mt in [false, true] {
        let rt = build_rt(is_mt, 1, soft_cfg(2));
        rt.block_on(async {
            let handle = tokio::runtime::Handle::current();
            let metrics = handle.metrics();
            let heavy = handle.create_task_group(TaskGroupConfig::new().weight(100));
            let light = handle.create_task_group(TaskGroupConfig::new().weight(100));

            // Burn CPU in `heavy` without hitting a cooperative yield point
            // (`try_send` is synchronous), so `heavy.vruntime()` runs well
            // ahead of `min_vruntime + slack` while `light` stays at 0.
            let (tx, mut rx) = mpsc::channel::<()>(4);
            let (ack_tx, mut ack_rx) = mpsc::channel::<()>(4);
            let (done_tx, mut done_rx) = mpsc::channel::<()>(4);

            // Spawn the checker on the single worker BEFORE `worker` starts so
            // `ack_tx.try_send(())` wakes it onto the worker's ready queue
            // before `worker` finishes polling (avoiding a cross-thread race
            // where the worker pops `worker` back out of `DemotedQueue` and
            // advances `min_vruntime` before `block_on` spawns the checker).
            let checker_heavy = heavy.clone();
            let checker = tokio::spawn(async move {
                ack_rx.recv().await.unwrap();

                // Fresh task in `light` (vruntime == 0) must stay in the ready queue.
                let depth_before = metrics.demoted_queue_depth();
                let light_task = light.spawn(async {});
                assert_eq!(
                    metrics.demoted_queue_depth(),
                    depth_before,
                    "expected fresh under-budget group to stay in the ready queue (is_mt={is_mt})"
                );

                // Fresh sibling in over-vruntime `heavy` must route straight into
                // the demoted queue even though this new task has `preempt_cpu_score == 0`.
                let sibling_done = Arc::new(AtomicBool::new(false));
                let sf = Arc::clone(&sibling_done);
                let sibling = checker_heavy.spawn(async move {
                    sf.store(true, Ordering::SeqCst);
                });
                assert!(
                    metrics.demoted_queue_depth() > depth_before,
                    "expected over-vruntime group spawn to route directly to the demoted queue (is_mt={is_mt}, vr={:?})",
                    checker_heavy.vruntime(),
                );
                (light_task, sibling, sibling_done)
            });

            // Let `checker` park on `ack_rx`.
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }

            let worker = heavy.spawn(async move {
                spin_for(Duration::from_millis(15));
                ack_tx.try_send(()).unwrap();
                rx.recv().await.unwrap();
                done_tx.try_send(()).unwrap();
            });

            let (light_task, sibling, sibling_done) = checker.await.unwrap();

            tx.send(()).await.unwrap();
            done_rx.recv().await.unwrap();
            worker.await.unwrap();
            light_task.await.unwrap();
            sibling.await.unwrap();
            assert!(sibling_done.load(Ordering::SeqCst));
        });
    }
}

#[test]
fn task_group_cfs_sleeper_clamping_prevents_credit_hoarding() {
    #[cfg(feature = "preempt-hard")]
    let modes: &[bool] = &[false, true];
    #[cfg(not(feature = "preempt-hard"))]
    let modes: &[bool] = &[false];

    for &is_hard in modes {
        #[cfg(feature = "preempt-hard")]
        let cfg = if is_hard {
            hard_only_cfg(3)
        } else {
            soft_cfg(2)
        };
        #[cfg(not(feature = "preempt-hard"))]
        let cfg = soft_cfg(2);
        let rt = build_rt(true, 1, cfg);
        rt.block_on(async {
            let handle = tokio::runtime::Handle::current();
            let group_a = handle.create_task_group(TaskGroupConfig::new().weight(100));
            let group_b = handle.create_task_group(TaskGroupConfig::new().weight(100));

            let stop = Arc::new(AtomicBool::new(false));
            let ticks_a = Arc::new(AtomicU64::new(0));
            let ticks_b = Arc::new(AtomicU64::new(0));

            // Phase 1: Group A runs heavily for 80ms while Group B is idle.
            let mut tasks = Vec::new();
            for _ in 0..3 {
                let stop = Arc::clone(&stop);
                let ticks = Arc::clone(&ticks_a);
                tasks.push(group_a.spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        spin_for(Duration::from_micros(200));
                        ticks.fetch_add(1, Ordering::Relaxed);
                        if !is_hard {
                            coop::consume_budget().await;
                        }
                    }
                }));
            }

            tokio::time::sleep(Duration::from_millis(80)).await;
            let a_before_b = ticks_a.load(Ordering::Relaxed);

            // Phase 2: Group B wakes up after being idle for 80ms.
            // Without CFS sleeper clamping, Group B (vruntime=0 vs A's 80ms)
            // would starve Group A for the entire next 80ms!
            // With sleeper clamping, both A and B share CPU fairly (~50/50).
            for _ in 0..2 {
                let stop = Arc::clone(&stop);
                let ticks = Arc::clone(&ticks_b);
                tasks.push(group_b.spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        spin_for(Duration::from_micros(200));
                        ticks.fetch_add(1, Ordering::Relaxed);
                        if !is_hard {
                            coop::consume_budget().await;
                        }
                    }
                }));
            }

            tokio::time::sleep(Duration::from_millis(120)).await;
            stop.store(true, Ordering::Relaxed);
            for t in tasks {
                t.await.unwrap();
            }

            let a_during_contention = ticks_a.load(Ordering::Relaxed).saturating_sub(a_before_b);
            let b_during_contention = ticks_b.load(Ordering::Relaxed);
            let total = (a_during_contention + b_during_contention).max(1) as f64;
            let share_a = a_during_contention as f64 / total;
            let share_b = b_during_contention as f64 / total;

            assert!(
                share_a >= 0.20 && share_b >= 0.20,
                "expected CFS sleeper clamping to prevent Group B from starving Group A (is_hard={is_hard}, share_a={:.1}%, share_b={:.1}%, a={a_during_contention}, b={b_during_contention})",
                share_a * 100.0,
                share_b * 100.0,
            );
        });
    }
}

#[test]
fn task_group_thread_cpu_accounting_clock() {
    for is_mt in [false, true] {
        #[cfg(feature = "preempt-hard")]
        let cfg = staged_cfg(2, 5).clock_mode(ClockMode::ThreadCpu);
        #[cfg(not(feature = "preempt-hard"))]
        let cfg = soft_cfg(2).clock_mode(ClockMode::ThreadCpu);
        let rt = build_rt(is_mt, 2, cfg);
        rt.block_on(async {
            let handle = tokio::runtime::Handle::current();
            let g_low = handle.create_task_group(TaskGroupConfig::new().weight(100));
            let g_high = handle.create_task_group(TaskGroupConfig::new().weight(200));

            let stop = Arc::new(AtomicBool::new(false));
            let mut tasks = Vec::new();
            for _ in 0..4 {
                let stop = Arc::clone(&stop);
                tasks.push(g_low.spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        spin_for(Duration::from_micros(250));
                        coop::consume_budget().await;
                    }
                }));
            }
            for _ in 0..4 {
                let stop = Arc::clone(&stop);
                tasks.push(g_high.spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        spin_for(Duration::from_micros(250));
                        coop::consume_budget().await;
                    }
                }));
            }

            tokio::time::sleep(Duration::from_millis(120)).await;
            stop.store(true, Ordering::Relaxed);
            for t in tasks {
                t.await.unwrap();
            }

            assert!(g_low.cpu_time() > Duration::ZERO, "is_mt={is_mt}");
            assert!(g_high.cpu_time() > Duration::ZERO, "is_mt={is_mt}");
            assert!(g_low.vruntime() > Duration::ZERO, "is_mt={is_mt}");
            assert!(g_high.vruntime() > Duration::ZERO, "is_mt={is_mt}");

            // Dynamically change weight and verify getter reflects it.
            g_low.set_weight(400);
            assert_eq!(g_low.weight(), 400);
        });
    }
}

#[test]
fn task_group_high_cardinality_lifecycle_and_shutdown_drain() {
    for is_mt in [false, true] {
        // 1. High-cardinality short-lived groups: create 400 groups, run work,
        //    drop handles, and verify clean completion.
        let rt = build_rt(is_mt, 2, soft_cfg(2));
        rt.block_on(async {
            let handle = tokio::runtime::Handle::current();
            let completed = Arc::new(AtomicUsize::new(0));
            let mut joins = Vec::with_capacity(400);
            for i in 0..400u32 {
                let g = handle.create_task_group(TaskGroupConfig::new().weight(50 + (i % 200)));
                let done = Arc::clone(&completed);
                joins.push(g.spawn(async move {
                    if i % 10 == 0 {
                        tokio::task::yield_now().await;
                    }
                    done.fetch_add(1, Ordering::Relaxed);
                }));
            }
            for j in joins {
                j.await.unwrap();
            }
            assert_eq!(completed.load(Ordering::Relaxed), 400);
        });
        drop(rt);

        // 2. Shutdown drain with queued grouped demoted tasks across 50 groups.
        #[cfg(feature = "preempt-hard")]
        let drain_cfg = staged_cfg(1, 3);
        #[cfg(not(feature = "preempt-hard"))]
        let drain_cfg = soft_cfg(1);
        let rt = build_rt(is_mt, 2, drain_cfg);
        rt.block_on(async {
            let handle = tokio::runtime::Handle::current();
            for _ in 0..50 {
                let g = handle.create_task_group(TaskGroupConfig::new());
                g.spawn(async {
                    loop {
                        spin_for(Duration::from_millis(2));
                        coop::consume_budget().await;
                    }
                });
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        });
        rt.shutdown_timeout(Duration::from_secs(2));
    }
}

#[cfg(panic = "unwind")]
#[test]
fn task_group_cross_runtime_spawn_panics() {
    let rt_a = build_rt(true, 1, soft_cfg(2));
    let rt_b = build_rt(true, 1, soft_cfg(2));
    let group_a = rt_a.handle().create_task_group(TaskGroupConfig::new());

    let res = catch_unwind(AssertUnwindSafe(|| {
        drop(rt_b.handle().spawn_in_group(&group_a, async {}));
    }));
    assert!(
        res.is_err(),
        "expected spawning into a TaskGroup from another runtime to panic"
    );
}

#[cfg(feature = "preempt-hard")]
#[test]
fn hard_mlfq_sticky_demotion_routes_rewoken_hog_to_demoted_and_promotes_after_fast_polls() {
    for is_mt in [false, true] {
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .preemption(staged_cfg(1, 3))
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .preemption(staged_cfg(1, 3))
                .build()
                .unwrap()
        };

        let metrics = rt.metrics();
        rt.block_on(async {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<()>(8);
            let (done_tx, mut done_rx) = tokio::sync::mpsc::channel::<usize>(8);
            let phase1_done = Arc::new(AtomicBool::new(false));
            let sibling_preempted_hog = Arc::new(AtomicBool::new(false));

            // Spawn a task that starts as a CPU hog (gets hard-preempted while
            // a companion task is pending), then awaits channel messages with
            // fast polls so we can observe:
            // 1. Immediately after preemption, waking it via `mpsc` routes it
            //    straight into the demoted queue (`demoted_queue_depth() > 0`) rather than
            //    re-polluting ready queues.
            // 2. After 4 fast polls (< slice / 4), its sticky MLFQ score decays
            //    back to 0 and subsequent wakes route back to the ready queue.
            let p1 = Arc::clone(&phase1_done);
            let companion_ran = Arc::clone(&sibling_preempted_hog);
            let hog = tokio::spawn(async move {
                // Phase 1: spin until hard preemption lets `companion` run
                // (bounded so a failure surfaces cleanly instead of hanging).
                let start = Instant::now();
                while !companion_ran.load(Ordering::SeqCst)
                    && start.elapsed() < Duration::from_millis(500)
                {
                    spin_for(Duration::from_millis(1));
                }
                p1.store(true, Ordering::SeqCst);
                done_tx.send(0).await.unwrap();

                // Phase 2: receive 6 fast wakeups.
                for i in 1..=6 {
                    rx.recv().await.unwrap();
                    done_tx.send(i).await.unwrap();
                }
            });

            // Companion task so work-aware `hard_cfg` sees pending work and
            // preempts `hog` during Phase 1.
            let p1_check = Arc::clone(&phase1_done);
            let preempted_flag = Arc::clone(&sibling_preempted_hog);
            let companion = tokio::spawn(async move {
                if !p1_check.load(Ordering::SeqCst) {
                    preempted_flag.store(true, Ordering::SeqCst);
                }
            });

            companion.await.unwrap();
            assert_eq!(done_rx.recv().await, Some(0));
            assert!(
                sibling_preempted_hog.load(Ordering::SeqCst),
                "expected initial spin to hard-preempt while companion was pending (is_mt={is_mt})"
            );

            // First channel wake after hard preemption must route to the demoted queue.
            tx.send(()).await.unwrap();
            assert!(
                metrics.demoted_queue_depth() >= 1,
                "expected sticky CPU-bound task to route straight to the demoted queue on channel wake (is_mt={is_mt})"
            );
            assert_eq!(done_rx.recv().await, Some(1));

            // Drain enough fast polls (4 decays total: 4 -> 3 -> 2 -> 1 -> 0)
            // for the task to promote back to the ready queue.
            for i in 2..=5 {
                tx.send(()).await.unwrap();
                assert_eq!(done_rx.recv().await, Some(i));
            }

            // Now score == 0: waking it must route to the ready queue (not `demoted`).
            tx.send(()).await.unwrap();
            assert_eq!(
                metrics.demoted_queue_depth(),
                0,
                "expected promoted task to wake into the ready queue after fast polls (is_mt={is_mt})"
            );
            assert_eq!(done_rx.recv().await, Some(6));

            hog.await.unwrap();
        });
    }
}

#[cfg(feature = "preempt-hard")]
#[test]
fn hard_mlfq_rewoken_hogs_do_not_starve_freshly_woken_tcp_rpcs() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .preemption(staged_cfg(1, 3))
        .build()
        .unwrap();

    rt.block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4];
            while sock.read_exact(&mut buf).await.is_ok() {
                sock.write_all(&buf).await.unwrap();
            }
        });

        let mut client = TcpStream::connect(addr).await.unwrap();
        client.set_nodelay(true).unwrap();

        // Spawn 16 CPU hogs that repeatedly spin and yield across an internal
        // channel (mimicking pipelined compute partitions). Sticky MLFQ keeps
        // them in the stealable demoted queue across wakes so ready queues stay clean for RPCs.
        let hogs_done = Arc::new(AtomicUsize::new(0));
        let mut hogs = Vec::with_capacity(16);
        for _ in 0..16 {
            let done = Arc::clone(&hogs_done);
            hogs.push(tokio::spawn(async move {
                for _ in 0..3 {
                    spin_for(Duration::from_millis(10));
                    tokio::task::yield_now().await;
                }
                done.fetch_add(1, Ordering::SeqCst);
            }));
        }

        let mut buf = [0u8; 4];
        for i in 0u32..8 {
            let payload = i.to_le_bytes();
            client.write_all(&payload).await.unwrap();
            client.read_exact(&mut buf).await.unwrap();
            assert_eq!(buf, payload);
        }

        let completed_before_rpcs = hogs_done.load(Ordering::SeqCst);
        assert!(
            completed_before_rpcs < 16,
            "expected TCP RPCs to complete well before all 16 CPU hogs finished (hogs_done={completed_before_rpcs})"
        );

        drop(client);
        let _ = server.await;
        for h in hogs {
            h.await.unwrap();
        }
    });
}

#[test]
fn task_group_block_in_place_handoff_does_not_pin_min_vruntime() {
    #[cfg(feature = "preempt-hard")]
    let modes: &[bool] = &[false, true];
    #[cfg(not(feature = "preempt-hard"))]
    let modes: &[bool] = &[false];

    for &is_hard in modes {
        #[cfg(feature = "preempt-hard")]
        let cfg = if is_hard {
            hard_only_cfg(3)
        } else {
            soft_cfg(2)
        };
        #[cfg(not(feature = "preempt-hard"))]
        let cfg = soft_cfg(2);

        // 1 worker guarantees the `block_in_place` replacement thread reuses
        // `worker_index == 0` while Thread 1's `FairRunGuard` is still live.
        let rt = build_rt(true, 1, cfg);
        rt.block_on(async {
            let handle = tokio::runtime::Handle::current();
            let group_a = handle.create_task_group(TaskGroupConfig::new().weight(100));
            let group_b = handle.create_task_group(TaskGroupConfig::new().weight(100));
            let group_c = handle.create_task_group(TaskGroupConfig::new().weight(100));

            let a_in_blocking = Arc::new(AtomicBool::new(false));
            let b_running = Arc::new(AtomicBool::new(false));
            let stop = Arc::new(AtomicBool::new(false));
            let ticks_b = Arc::new(AtomicU64::new(0));
            let ticks_c = Arc::new(AtomicU64::new(0));

            // Phase 1: Group A burns ~1ms then calls `block_in_place`, handing
            // worker 0 off to a replacement thread and exiting *while* Group B
            // is actively running on worker 0 (non-LIFO guard drop order).
            let a_flag = Arc::clone(&a_in_blocking);
            let b_flag = Arc::clone(&b_running);
            let task_a = group_a.spawn(async move {
                spin_for(Duration::from_millis(1));
                tokio::task::block_in_place(move || {
                    a_flag.store(true, Ordering::Release);
                    let deadline = Instant::now() + Duration::from_secs(2);
                    while !b_flag.load(Ordering::Acquire) && Instant::now() < deadline {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    // Exit `block_in_place` while Group B is executing on worker 0.
                    std::thread::sleep(Duration::from_millis(5));
                });
            });

            while !a_in_blocking.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }

            // Phase 2: Group B runs on the replacement worker 0 for ~80ms.
            let mut tasks = Vec::new();
            for _ in 0..2 {
                let stop = Arc::clone(&stop);
                let ticks = Arc::clone(&ticks_b);
                let b_flag = Arc::clone(&b_running);
                tasks.push(group_b.spawn(async move {
                    b_flag.store(true, Ordering::Release);
                    while !stop.load(Ordering::Relaxed) {
                        spin_for(Duration::from_micros(200));
                        ticks.fetch_add(1, Ordering::Relaxed);
                        if !is_hard {
                            coop::consume_budget().await;
                        }
                    }
                }));
            }

            task_a.await.unwrap();
            tokio::time::sleep(Duration::from_millis(80)).await;
            let b_before_c = ticks_b.load(Ordering::Relaxed);

            // Phase 3: Group C wakes up after being idle since t=0.
            // If `block_in_place` had corrupted `worker_running[0]` with Group A's
            // stale 1ms floor, `min_vruntime` would remain pinned near 1ms and
            // Group C would hoard ~80ms of credit, starving Group B.
            for _ in 0..2 {
                let stop = Arc::clone(&stop);
                let ticks = Arc::clone(&ticks_c);
                tasks.push(group_c.spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        spin_for(Duration::from_micros(200));
                        ticks.fetch_add(1, Ordering::Relaxed);
                        if !is_hard {
                            coop::consume_budget().await;
                        }
                    }
                }));
            }

            tokio::time::sleep(Duration::from_millis(120)).await;
            stop.store(true, Ordering::Relaxed);
            for t in tasks {
                t.await.unwrap();
            }

            let b_during = ticks_b.load(Ordering::Relaxed).saturating_sub(b_before_c);
            let c_during = ticks_c.load(Ordering::Relaxed);
            let total = (b_during + c_during).max(1) as f64;
            let share_b = b_during as f64 / total;
            let share_c = c_during as f64 / total;

            assert!(
                share_b >= 0.20 && share_c >= 0.20,
                "expected `block_in_place` handoff not to pin `min_vruntime` and starve Group B (is_hard={is_hard}, share_b={:.1}%, share_c={:.1}%, b={b_during}, c={c_during})",
                share_b * 100.0,
                share_c * 100.0,
            );
        });
    }
}

#[cfg(feature = "preempt-hard")]
#[test]
fn task_group_hard_weighted_fairness_against_ungrouped() {
    // Verify hard-suspended ungrouped tasks respect `default_vruntime` against
    // both higher-weight (1000) and lower-weight (10) `TaskGroup`s rather than
    // collapsing to a 50/50 split.
    for is_mt in [false, true] {
        for (weight, expect_group_dominant) in [(1_000_u32, true), (10_u32, false)] {
            let rt = build_rt(is_mt, 1, hard_only_cfg(3));
            rt.block_on(async {
                let handle = tokio::runtime::Handle::current();
                let group = handle.create_task_group(TaskGroupConfig::new().weight(weight));
                let stop = Arc::new(AtomicBool::new(false));
                let group_ticks = Arc::new(AtomicU64::new(0));
                let ungrouped_ticks = Arc::new(AtomicU64::new(0));

                let stop_g = Arc::clone(&stop);
                let ticks_g = Arc::clone(&group_ticks);
                let grouped_task = group.spawn(async move {
                    while !stop_g.load(Ordering::Relaxed) {
                        spin_for(Duration::from_micros(200));
                        ticks_g.fetch_add(1, Ordering::Relaxed);
                    }
                });

                let stop_u = Arc::clone(&stop);
                let ticks_u = Arc::clone(&ungrouped_ticks);
                let ungrouped_task = tokio::spawn(async move {
                    while !stop_u.load(Ordering::Relaxed) {
                        spin_for(Duration::from_micros(200));
                        ticks_u.fetch_add(1, Ordering::Relaxed);
                    }
                });

                tokio::time::sleep(Duration::from_millis(250)).await;
                stop.store(true, Ordering::Relaxed);

                grouped_task.await.unwrap();
                ungrouped_task.await.unwrap();

                let g = group_ticks.load(Ordering::Relaxed);
                let u = ungrouped_ticks.load(Ordering::Relaxed);
                let total = (g + u).max(1) as f64;
                let g_share = g as f64 / total;
                let u_share = u as f64 / total;

                if expect_group_dominant {
                    assert!(
                        g_share >= 0.65 && u > 0,
                        "expected weight({weight}) group to dominate hard-suspended ungrouped task (is_mt={is_mt}, g_share={:.1}%, g={g}, u={u})",
                        g_share * 100.0
                    );
                } else {
                    assert!(
                        u_share >= 0.65 && g > 0,
                        "expected ungrouped task to dominate hard-suspended weight({weight}) group (is_mt={is_mt}, u_share={:.1}%, g={g}, u={u})",
                        u_share * 100.0
                    );
                }
            });
        }
    }
}

#[test]
fn task_group_thread_cpu_accounting_bills_demoted_ungrouped_cpu_not_wall() {
    // Under `ClockMode::ThreadCpu`, demoted ungrouped polls must bill
    // thread CPU time (not wall time) into `default_vruntime` / `min_vruntime`.
    for is_mt in [false, true] {
        let cfg = soft_cfg(2).clock_mode(ClockMode::ThreadCpu);
        let rt = build_rt(is_mt, 1, cfg);
        rt.block_on(async {
            let handle = tokio::runtime::Handle::current();
            let h = handle.clone();
            let v_before = tokio::spawn(async move {
                // Spin until soft preemption fires so `consume_budget().await`
                // demotes this ungrouped task into the default WFQ queue.
                let start = Instant::now();
                while coop::has_budget_remaining() && start.elapsed() < Duration::from_millis(200) {
                    spin_for(Duration::from_millis(1));
                }
                coop::consume_budget().await;

                // Now running as a demoted ungrouped poll (`is_demoted == true`).
                // Record `min_vruntime` before sleeping off-CPU for 50 ms.
                let probe = h.create_task_group(TaskGroupConfig::new()).vruntime();
                std::thread::sleep(Duration::from_millis(50));
                probe
            })
            .await
            .unwrap();

            let v_after = handle.create_task_group(TaskGroupConfig::new()).vruntime();
            let delta = v_after.saturating_sub(v_before);
            assert!(
                v_before > Duration::ZERO,
                "expected initial demoted ungrouped slice to advance min_vruntime (is_mt={is_mt}, v_before={v_before:?})"
            );
            assert!(
                delta < Duration::from_millis(25),
                "expected 50ms off-CPU sleep in demoted ungrouped poll to bill ThreadCpu (<< 25ms) rather than wall time (is_mt={is_mt}, v_before={v_before:?}, v_after={v_after:?}, delta={delta:?})"
            );
        });
    }
}

#[test]
fn sticky_over_budget_demotion_does_not_starve_ready_polls_before_first_preemption() {
    // Reproduces the exact zero-cost bootstrap bug with ZERO preemptions
    // recorded (`PreemptionConfig::unmonitored(12ms)`):
    // - Worker 1 anchors `min_vruntime` at 0 by running `light`.
    // - Worker 0 burns 25 ms in `heavy` without any preemption occurring
    //   (`last_preempt_ns == 0`).
    // - A fresh `heavy` sibling enters `DemotedQueue` solely via WFQ
    //   `try_demote_sticky` while worker 1 remains occupied in `light`.
    // - Worker 0 must run all 4 x 1 ms = 4 ms of ready tasks within the 12 ms
    //   configured slice floor BEFORE running the sticky-demoted sibling
    //   (instead of yielding after 1 poll on `Duration::ZERO`).
    let cfg = PreemptionConfig::unmonitored(Duration::from_millis(12));
    let rt = build_rt(true, 2, cfg);
    let metrics = rt.metrics();

    rt.block_on(async {
        let handle = tokio::runtime::Handle::current();
        let heavy = handle.create_task_group(TaskGroupConfig::new().weight(100));
        let light = handle.create_task_group(TaskGroupConfig::new().weight(100));

        let anchor_started = Arc::new(AtomicBool::new(false));
        let release_anchor = Arc::new(AtomicBool::new(false));

        // Occupy one worker with `light` (vruntime == 0) so `min_vruntime`
        // remains anchored at 0 and the other worker exclusively runs the test
        // sequence below.
        let started_c = Arc::clone(&anchor_started);
        let release_c = Arc::clone(&release_anchor);
        let anchor = light.spawn(async move {
            started_c.store(true, Ordering::Release);
            let start = Instant::now();
            while !release_c.load(Ordering::Acquire) && start.elapsed() < Duration::from_secs(2) {
                std::thread::sleep(Duration::from_millis(1));
            }
        });

        while !anchor_started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }

        // Burn 25 ms in `heavy` on the remaining worker with zero preemptions.
        heavy
            .spawn(async move {
                spin_for(Duration::from_millis(25));
            })
            .await
            .unwrap();
        assert_eq!(metrics.worker_soft_preempt_count(0), 0);
        assert_eq!(metrics.worker_soft_preempt_count(1), 0);

        let short_completed = Arc::new(AtomicUsize::new(0));
        let completed_before_demoted = Arc::new(AtomicUsize::new(0));

        // Spawn the ready chain and sticky-demoted sibling from the free worker
        // so both are enqueued before that worker picks its next turn.
        let (ready_handles, demoted_sibling, last_rx) = tokio::spawn({
            let short_completed = Arc::clone(&short_completed);
            let completed_before_demoted = Arc::clone(&completed_before_demoted);
            let heavy = heavy.clone();
            let metrics = metrics.clone();
            let release_anchor = Arc::clone(&release_anchor);
            async move {
                let (start_tx, start_rx) = tokio::sync::oneshot::channel::<()>();
                let mut prev_rx = start_rx;
                let mut handles = Vec::new();
                for _ in 0..4 {
                    let (next_tx, next_rx) = tokio::sync::oneshot::channel::<()>();
                    let done = Arc::clone(&short_completed);
                    let rx = prev_rx;
                    handles.push(tokio::spawn(async move {
                        let _ = rx.await;
                        spin_for(Duration::from_millis(1));
                        done.fetch_add(1, Ordering::SeqCst);
                        let _ = next_tx.send(());
                    }));
                    prev_rx = next_rx;
                }
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                }

                // Enqueue the ready chain AND a sticky-demoted `heavy` sibling.
                let _ = start_tx.send(());
                let done_probe = Arc::clone(&short_completed);
                let before_probe = Arc::clone(&completed_before_demoted);
                let release_on_run = Arc::clone(&release_anchor);
                let demoted_sibling = heavy.spawn(async move {
                    before_probe.store(done_probe.load(Ordering::SeqCst), Ordering::SeqCst);
                    release_on_run.store(true, Ordering::Release);
                });
                assert!(
                    metrics.demoted_queue_depth() >= 1,
                    "expected sticky over-budget sibling to enter DemotedQueue before any preemption"
                );

                (handles, demoted_sibling, prev_rx)
            }
        })
        .await
        .unwrap();

        let _ = last_rx.await;
        for h in ready_handles {
            h.await.unwrap();
        }
        demoted_sibling.await.unwrap();
        release_anchor.store(true, Ordering::Release);
        anchor.await.unwrap();

        assert_eq!(
            completed_before_demoted.load(Ordering::SeqCst),
            4,
            "expected all 4 x 1ms ready tasks to finish within 12ms slice floor before sticky-demoted sibling ran"
        );
    });
}

#[test]
fn soft_yield_now_and_signaled_pending_classify_sticky_mlfq_and_promote_on_fast_polls() {
    for is_mt in [false, true] {
        let rt = build_rt(is_mt, 1, soft_cfg(4));
        let metrics = rt.metrics();
        rt.block_on(async {
            // 1. Soft-preempted `yield_now()` marks the task sticky `cpu_bound`
            // and promotes it back to ready after 4 fast polls (< slice / 4).
            let (tx, mut rx) = mpsc::channel::<()>(8);
            let (done_tx, mut done_rx) = mpsc::channel::<usize>(8);
            let (go_tx, go_rx) = tokio::sync::oneshot::channel::<()>();

            let hog = tokio::spawn(async move {
                let _ = go_tx.send(());
                let start = Instant::now();
                while coop::has_budget_remaining() && start.elapsed() < Duration::from_secs(2) {
                    spin_for(Duration::from_millis(1));
                }
                tokio::task::yield_now().await;
                done_tx.send(0).await.unwrap();

                for i in 1..=6 {
                    rx.recv().await.unwrap();
                    done_tx.send(i).await.unwrap();
                }
            });

            // Companion task so work-aware Sysmon sees pending work and signals `hog`.
            let companion = tokio::spawn(async move {
                let _ = go_rx.await;
            });
            companion.await.unwrap();
            assert_eq!(done_rx.recv().await, Some(0));

            // Subsequent channel wake must route straight into `DemotedQueue`.
            tx.send(()).await.unwrap();
            assert!(
                metrics.demoted_queue_depth() >= 1,
                "expected yield_now()-preempted task to be sticky cpu_bound on channel wake (is_mt={is_mt})"
            );
            assert_eq!(done_rx.recv().await, Some(1));

            // 4 fast polls decay score 4 -> 3 -> 2 -> 1 -> 0 using the configured
            // 4 ms slice quantum (threshold = 1 ms).
            for i in 2..=5 {
                tx.send(()).await.unwrap();
                assert_eq!(done_rx.recv().await, Some(i));
            }
            tx.send(()).await.unwrap();
            assert_eq!(
                metrics.demoted_queue_depth(),
                0,
                "expected task to promote back to ready queue after fast polls (is_mt={is_mt})"
            );
            assert_eq!(done_rx.recv().await, Some(6));
            hog.await.unwrap();

            // 2. A task that burns past the soft slice and awaits a channel
            // (`Poll::Pending`) without calling `yield_now()` or `poll_proceed()`
            // is also marked sticky `cpu_bound` by `on_pending`.
            let (tx2, mut rx2) = mpsc::channel::<()>(4);
            let (ack_tx, mut ack_rx) = mpsc::channel::<()>(4);
            let (go2_tx, go2_rx) = tokio::sync::oneshot::channel::<()>();

            let io_hog = tokio::spawn(async move {
                let _ = go2_tx.send(());
                let start = Instant::now();
                while coop::has_budget_remaining() && start.elapsed() < Duration::from_secs(2) {
                    spin_for(Duration::from_millis(1));
                }
                ack_tx.try_send(()).unwrap();
                rx2.recv().await.unwrap();
                ack_tx.try_send(()).unwrap();
            });
            let companion2 = tokio::spawn(async move {
                let _ = go2_rx.await;
            });
            companion2.await.unwrap();
            ack_rx.recv().await.unwrap();

            tx2.send(()).await.unwrap();
            assert!(
                metrics.demoted_queue_depth() >= 1,
                "expected soft-signaled Poll::Pending task to route to demoted queue on next wake (is_mt={is_mt})"
            );
            ack_rx.recv().await.unwrap();
            io_hog.await.unwrap();
        });
    }
}

#[test]
fn long_demoted_turn_without_yield_now_earns_proportional_ready_budget() {
    // A demoted task that burns ~50 ms synchronously and exits via channel
    // `Poll::Pending` (never hitting `yield_now` or `poll_proceed`) must earn
    // ~50 ms of ready-work budget on this worker via `on_preempted_turn`,
    // allowing 10 x 2 ms = 20 ms of ready work (4x the 5 ms configured slice)
    // to finish before the re-woken hog runs again.
    for is_mt in [false, true] {
        let rt = build_rt(is_mt, 1, soft_cfg(5));
        rt.block_on(async {
            let (go_tx, go_rx) = tokio::sync::oneshot::channel::<()>();
            let (start_chain_tx, start_chain_rx) = tokio::sync::oneshot::channel::<()>();
            let (resume_hog_tx, mut resume_hog_rx) = mpsc::channel::<()>(4);

            let ready_completed = Arc::new(AtomicUsize::new(0));
            let completed_before_hog = Arc::new(AtomicUsize::new(0));

            let mut prev_rx = start_chain_rx;
            let mut ready_handles = Vec::new();
            for idx in 0..10 {
                let (next_tx, next_rx) = tokio::sync::oneshot::channel::<()>();
                let done = Arc::clone(&ready_completed);
                let wake_hog = if idx == 0 {
                    Some(resume_hog_tx.clone())
                } else {
                    None
                };
                let rx = prev_rx;
                ready_handles.push(tokio::spawn(async move {
                    let _ = rx.await;
                    if let Some(tx) = wake_hog {
                        // Re-wake sticky `cpu_bound` hog straight into
                        // `DemotedQueue` while the ready chain still has ~20 ms
                        // of work remaining.
                        let _ = tx.try_send(());
                    }
                    spin_for(Duration::from_millis(2));
                    done.fetch_add(1, Ordering::SeqCst);
                    let _ = next_tx.send(());
                }));
                prev_rx = next_rx;
            }

            // Park all ready-chain tasks before starting the hog.
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }

            let done_for_hog = Arc::clone(&ready_completed);
            let before_for_hog = Arc::clone(&completed_before_hog);
            let hog = tokio::spawn(async move {
                // Phase 1: enter `DemotedQueue` and acquire sticky `cpu_bound`.
                let _ = go_tx.send(());
                let start = Instant::now();
                while coop::has_budget_remaining() && start.elapsed() < Duration::from_secs(2) {
                    spin_for(Duration::from_millis(1));
                }
                tokio::task::yield_now().await;

                // Phase 2: running from `DemotedQueue` (`from_preempted == true`).
                // Burn 50 ms synchronously, wake the ready chain, and park on a
                // channel (`Poll::Pending`, `yielded_demoted == false`).
                spin_for(Duration::from_millis(50));
                let _ = start_chain_tx.send(());
                resume_hog_rx.recv().await.unwrap();

                before_for_hog.store(done_for_hog.load(Ordering::SeqCst), Ordering::SeqCst);
            });

            // Companion task so Sysmon sees pending work in Phase 1, then exits
            // so the worker immediately runs Phase 2 from `DemotedQueue`.
            let companion = tokio::spawn(async move {
                let _ = go_rx.await;
            });
            companion.await.unwrap();

            let _ = prev_rx.await;
            for h in ready_handles {
                h.await.unwrap();
            }
            hog.await.unwrap();

            assert_eq!(
                completed_before_hog.load(Ordering::SeqCst),
                10,
                "expected 50ms demoted turn to earn enough ready budget for all 10 x 2ms ready tasks ahead of re-woken hog (is_mt={is_mt})"
            );
        });
    }
}

#[test]
fn task_group_inherit_on_spawn_opt_in_and_escape_hatches() {
    #[cfg(feature = "preempt-hard")]
    let modes: &[bool] = &[false, true];
    #[cfg(not(feature = "preempt-hard"))]
    let modes: &[bool] = &[false];

    for &is_hard in modes {
        for is_mt in [false, true] {
            #[cfg(feature = "preempt-hard")]
            let cfg = if is_hard {
                hard_only_cfg(3)
            } else {
                soft_cfg(2)
            };
            #[cfg(not(feature = "preempt-hard"))]
            let cfg = soft_cfg(2);

            let rt = build_rt(is_mt, 2, cfg);
            rt.block_on(async {
                let handle = tokio::runtime::Handle::current();

                // 1. Default `TaskGroupConfig::new()` does NOT inherit on plain spawns.
                let non_inheriting = handle.create_task_group(TaskGroupConfig::new().weight(150));
                assert!(!non_inheriting.inherits_on_spawn());
                assert!(format!("{non_inheriting:?}").contains("inherit_on_spawn: false"));

                non_inheriting
                    .spawn({
                        let h = handle.clone();
                        let g_ref = non_inheriting.clone();
                        async move {
                            assert!(TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g_ref)));

                            assert!(tokio::spawn(async { TaskGroup::try_current().is_none() })
                                .await
                                .unwrap());
                            assert!(h
                                .spawn(async { TaskGroup::try_current().is_none() })
                                .await
                                .unwrap());

                            let mut set = JoinSet::new();
                            set.spawn(async { TaskGroup::try_current().is_none() });
                            set.spawn_on(async { TaskGroup::try_current().is_none() }, &h);
                            while let Some(res) = set.join_next().await {
                                assert!(res.unwrap());
                            }

                            #[cfg(feature = "tracing")]
                            {
                                let b1 = tokio::task::Builder::new()
                                    .name("non-inh-1")
                                    .spawn(async { TaskGroup::try_current().is_none() })
                                    .unwrap()
                                    .await
                                    .unwrap();
                                assert!(b1);

                                let b2 = tokio::task::Builder::new()
                                    .name("non-inh-2")
                                    .spawn_on(async { TaskGroup::try_current().is_none() }, &h)
                                    .unwrap()
                                    .await
                                    .unwrap();
                                assert!(b2);

                                let mut bset = JoinSet::new();
                                bset.build_task()
                                    .name("non-inh-js-1")
                                    .spawn(async { TaskGroup::try_current().is_none() })
                                    .unwrap();
                                bset.build_task()
                                    .name("non-inh-js-2")
                                    .spawn_on(async { TaskGroup::try_current().is_none() }, &h)
                                    .unwrap();
                                while let Some(res) = bset.join_next().await {
                                    assert!(res.unwrap());
                                }
                            }
                        }
                    })
                    .await
                    .unwrap();

                // 2. Opt-in `inherit_on_spawn(true)` propagates transitively across
                //    every plain `Send` spawn entry point, including after hard suspension.
                let inheriting = handle.create_task_group(
                    TaskGroupConfig::new()
                        .weight(250)
                        .inherit_on_spawn(true),
                );
                assert!(inheriting.inherits_on_spawn());
                assert!(format!("{inheriting:?}").contains("inherit_on_spawn: true"));

                let sibling_ran = Arc::new(AtomicBool::new(false));
                let sibling_flag = Arc::clone(&sibling_ran);
                let explicit_other = handle.create_task_group(TaskGroupConfig::new().weight(100));

                let inheriting_task = inheriting.spawn({
                        let h = handle.clone();
                        let g_ref = inheriting.clone();
                        let other_ref = explicit_other.clone();
                        async move {
                            if is_hard {
                                // Spin until hard preemption lets `companion` run.
                                let start = Instant::now();
                                while !sibling_flag.load(Ordering::SeqCst)
                                    && start.elapsed() < Duration::from_millis(500)
                                {
                                    spin_for(Duration::from_millis(1));
                                }
                                assert!(
                                    sibling_flag.load(Ordering::SeqCst),
                                    "expected companion to run via hard preemption (is_mt={is_mt})"
                                );
                            }

                            assert!(TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g_ref)));

                            // Transitive inheritance: parent -> child -> grandchild via `tokio::spawn`.
                            let g_c = g_ref.clone();
                            let grandchild_ok = tokio::spawn(async move {
                                assert!(TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g_c)));
                                tokio::spawn(async move {
                                    TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g_c))
                                })
                                .await
                                .unwrap()
                            })
                            .await
                            .unwrap();
                            assert!(grandchild_ok);

                            // `Handle::spawn` on same runtime inherits.
                            let g_h = g_ref.clone();
                            assert!(h
                                .spawn(async move {
                                    TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g_h))
                                })
                                .await
                                .unwrap());

                            // `JoinSet::spawn` and `JoinSet::spawn_on` (same runtime) inherit.
                            let mut set = JoinSet::new();
                            let g_j1 = g_ref.clone();
                            set.spawn(async move {
                                TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g_j1))
                            });
                            let g_j2 = g_ref.clone();
                            set.spawn_on(
                                async move {
                                    TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g_j2))
                                },
                                &h,
                            );
                            while let Some(res) = set.join_next().await {
                                assert!(res.unwrap());
                            }

                            // `task::Builder` and `JoinSet::build_task` inherit.
                            #[cfg(feature = "tracing")]
                            {
                                let g_b1 = g_ref.clone();
                                let ok1 = tokio::task::Builder::new()
                                    .name("inh-1")
                                    .spawn(async move {
                                        TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g_b1))
                                    })
                                    .unwrap()
                                    .await
                                    .unwrap();
                                assert!(ok1);

                                let g_b2 = g_ref.clone();
                                let ok2 = tokio::task::Builder::new()
                                    .name("inh-2")
                                    .spawn_on(
                                        async move {
                                            TaskGroup::try_current()
                                                .is_some_and(|g| g.ptr_eq(&g_b2))
                                        },
                                        &h,
                                    )
                                    .unwrap()
                                    .await
                                    .unwrap();
                                assert!(ok2);

                                let mut bset = JoinSet::new();
                                let g_bj1 = g_ref.clone();
                                bset.build_task()
                                    .name("inh-js-1")
                                    .spawn(async move {
                                        TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g_bj1))
                                    })
                                    .unwrap();
                                let g_bj2 = g_ref.clone();
                                bset.build_task()
                                    .name("inh-js-2")
                                    .spawn_on(
                                        async move {
                                            TaskGroup::try_current()
                                                .is_some_and(|g| g.ptr_eq(&g_bj2))
                                        },
                                        &h,
                                    )
                                    .unwrap();
                                while let Some(res) = bset.join_next().await {
                                    assert!(res.unwrap());
                                }
                            }

                            // Explicit group spawn overrides inheritance cleanly.
                            let o1 = other_ref.clone();
                            let override_ok = h
                                .spawn_in_group(&other_ref, async move {
                                    assert!(
                                        TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&o1))
                                    );
                                    // `other_ref` is non-inheriting, so its plain child is ungrouped.
                                    tokio::spawn(async { TaskGroup::try_current().is_none() })
                                        .await
                                        .unwrap()
                                })
                                .await
                                .unwrap();
                            assert!(override_ok);

                            // 3. Explicit escape hatches break inheritance cleanly.
                            let ungrouped_h = h
                                .spawn_ungrouped(async {
                                    assert!(TaskGroup::try_current().is_none());
                                    tokio::spawn(async { TaskGroup::try_current().is_none() })
                                        .await
                                        .unwrap()
                                })
                                .await
                                .unwrap();
                            assert!(ungrouped_h);

                            let mut uset = JoinSet::new();
                            uset.spawn_ungrouped(async { TaskGroup::try_current().is_none() });
                            uset.spawn_ungrouped_on(
                                async { TaskGroup::try_current().is_none() },
                                &h,
                            );
                            while let Some(res) = uset.join_next().await {
                                assert!(res.unwrap());
                            }

                            // Synchronous scoped escape hatch `TaskGroup::without_current`.
                            let (scoped_task, mut scoped_set) = TaskGroup::without_current(|| {
                                assert!(TaskGroup::try_current().is_none());
                                // Nested `without_current` stays clean.
                                TaskGroup::without_current(|| {
                                    assert!(TaskGroup::try_current().is_none());
                                });
                                assert!(TaskGroup::try_current().is_none());
                                let jh = tokio::spawn(async { TaskGroup::try_current().is_none() });
                                let mut s = JoinSet::new();
                                s.spawn(async { TaskGroup::try_current().is_none() });
                                (jh, s)
                            });
                            // Outer task's group is restored immediately.
                            assert!(TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g_ref)));
                            assert!(scoped_task.await.unwrap());
                            assert!(scoped_set.join_next().await.unwrap().unwrap());

                            // Panic inside `without_current` still restores the outer group.
                            #[cfg(panic = "unwind")]
                            {
                                let panicked = catch_unwind(AssertUnwindSafe(|| {
                                    TaskGroup::without_current(|| {
                                        assert!(TaskGroup::try_current().is_none());
                                        panic!("unwind inside without_current");
                                    });
                                }));
                                assert!(panicked.is_err());
                                assert!(
                                    TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g_ref))
                                );
                            }

                            // Nested `LocalSet::spawn_local` inside `block_in_place`
                            // stays ungrouped and preserves the outer task's group.
                            if is_mt {
                                let local_ok = tokio::task::block_in_place(|| {
                                    let local = tokio::task::LocalSet::new();
                                    h.block_on(local.run_until(async {
                                        tokio::task::spawn_local(async {
                                            TaskGroup::try_current().is_none()
                                        })
                                        .await
                                        .unwrap()
                                    }))
                                });
                                assert!(local_ok);
                                assert!(
                                    TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g_ref))
                                );
                            }
                        }
                    });

                // Spawn `companion` *after* `inheriting_task` so on
                // `current_thread`, `inheriting_task` runs first and genuinely
                // hard-preempts to let `companion` execute.
                if is_hard {
                    let flag = Arc::clone(&sibling_ran);
                    let companion = tokio::spawn(async move {
                        assert!(TaskGroup::try_current().is_none());
                        flag.store(true, Ordering::SeqCst);
                    });
                    companion.await.unwrap();
                }
                inheriting_task.await.unwrap();

                // All task headers in `inheriting` deallocate cleanly (active_tasks -> 0).
                let deadline = Instant::now() + Duration::from_millis(200);
                while inheriting.active_tasks() != 0 && Instant::now() < deadline {
                    tokio::task::yield_now().await;
                }
                assert_eq!(inheriting.active_tasks(), 0, "is_mt={is_mt}, is_hard={is_hard}");
            });
        }
    }
}

#[test]
fn task_group_inherit_on_spawn_cross_runtime_isolation() {
    for is_mt in [false, true] {
        let rt_a = build_rt(is_mt, 2, soft_cfg(2));
        let rt_b = build_rt(is_mt, 2, soft_cfg(2));
        let handle_b = rt_b.handle().clone();

        // Drive `rt_b` on a dedicated thread so `current_thread` runtimes poll
        // tasks spawned onto `handle_b` while `rt_a` is blocked in `block_on`.
        let (stop_b_tx, stop_b_rx) = tokio::sync::oneshot::channel::<()>();
        let rt_b_thread = std::thread::spawn(move || {
            rt_b.block_on(async {
                let _ = stop_b_rx.await;
            });
            drop(rt_b);
        });

        rt_a.block_on(async {
            let handle_a = tokio::runtime::Handle::current();
            let group_a = handle_a.create_task_group(
                TaskGroupConfig::new()
                    .weight(200)
                    .inherit_on_spawn(true),
            );

            let hb = handle_b.clone();
            let g_ref = group_a.clone();
            group_a
                .spawn(async move {
                    assert!(TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g_ref)));

                    // `other_rt_handle.spawn(...)` stays ungrouped on `rt_b`.
                    let via_handle = hb
                        .spawn(async { TaskGroup::try_current().is_none() })
                        .await
                        .unwrap();
                    assert!(via_handle);

                    // `JoinSet::spawn_on(..., &other_rt_handle)` stays ungrouped on `rt_b`.
                    let mut set = JoinSet::new();
                    set.spawn_on(async { TaskGroup::try_current().is_none() }, &hb);
                    assert!(set.join_next().await.unwrap().unwrap());

                    // `other_rt_handle.enter()` + plain `tokio::spawn` stays ungrouped on `rt_b`.
                    let via_enter = {
                        let _enter = hb.enter();
                        assert!(TaskGroup::try_current().is_none());
                        tokio::spawn(async { TaskGroup::try_current().is_none() })
                    }
                    .await
                    .unwrap();
                    assert!(via_enter);
                    assert!(TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g_ref)));

                    // `task::Builder::spawn_on` onto `rt_b` stays ungrouped on `rt_b`.
                    #[cfg(feature = "tracing")]
                    {
                        let via_builder = tokio::task::Builder::new()
                            .name("cross-rt")
                            .spawn_on(async { TaskGroup::try_current().is_none() }, &hb)
                            .unwrap()
                            .await
                            .unwrap();
                        assert!(via_builder);
                    }
                })
                .await
                .unwrap();

            let deadline = Instant::now() + Duration::from_millis(200);
            while group_a.active_tasks() != 0 && Instant::now() < deadline {
                tokio::task::yield_now().await;
            }
            assert_eq!(group_a.active_tasks(), 0, "is_mt={is_mt}");
        });

        let _ = stop_b_tx.send(());
        rt_b_thread.join().unwrap();
        drop(rt_a);
    }
}

#[cfg(feature = "preempt-hard")]
#[test]
fn task_group_without_current_preserves_hard_preemption_sticky_demotion() {
    for is_mt in [false, true] {
        let rt = build_rt(is_mt, 1, staged_cfg(1, 3));
        let metrics = rt.metrics();

        rt.block_on(async {
            let handle = tokio::runtime::Handle::current();
            let group = handle.create_task_group(
                TaskGroupConfig::new()
                    .weight(100)
                    .inherit_on_spawn(true),
            );

            let (tx, mut rx) = mpsc::channel::<()>(4);
            let (done_tx, mut done_rx) = mpsc::channel::<()>(4);
            let companion_ran = Arc::new(AtomicBool::new(false));
            let companion_flag = Arc::clone(&companion_ran);
            let g_ref = group.clone();

            let worker = group.spawn(async move {
                let child = TaskGroup::without_current(|| {
                    // Hard-preempt while `without_current` is active so the
                    // RAII drop guard runs after resume and must preserve
                    // `FairPollTls::hard_suspended`.
                    let start = Instant::now();
                    while !companion_flag.load(Ordering::SeqCst)
                        && start.elapsed() < Duration::from_millis(500)
                    {
                        spin_for(Duration::from_millis(1));
                    }
                    assert!(
                        TaskGroup::try_current().is_none(),
                        "expected `without_current` to survive hard suspension (is_mt={is_mt})"
                    );
                    tokio::spawn(async { TaskGroup::try_current().is_none() })
                });
                // Outer group restored immediately after `without_current`.
                assert!(TaskGroup::try_current().is_some_and(|g| g.ptr_eq(&g_ref)));
                assert!(
                    companion_flag.load(Ordering::SeqCst),
                    "expected companion to run via hard preemption (is_mt={is_mt})"
                );

                // Park on channel so `exit_task_poll` observes `hard_suspended == true`
                // and marks this task sticky `cpu_bound`.
                done_tx.try_send(()).unwrap();
                rx.recv().await.unwrap();
                assert!(child.await.unwrap());
                done_tx.try_send(()).unwrap();
            });

            let companion = tokio::spawn(async move {
                assert!(TaskGroup::try_current().is_none());
                companion_ran.store(true, Ordering::SeqCst);
            });

            companion.await.unwrap();
            done_rx.recv().await.unwrap();

            // Next channel wake must route straight into `DemotedQueue`,
            // proving `without_current`'s drop guard did not clobber
            // `hard_suspended`.
            tx.send(()).await.unwrap();
            assert!(
                metrics.demoted_queue_depth() >= 1,
                "expected hard suspension inside `without_current` to retain sticky MLFQ demotion (is_mt={is_mt})"
            );
            done_rx.recv().await.unwrap();
            worker.await.unwrap();
        });
    }
}

#[test]
fn task_group_inherit_on_spawn_wfq_fairness_via_plain_join_set() {
    // Soft preemption: an inheriting heavy group fanning out 16 children via
    // plain `JoinSet::spawn` (modeling an opaque third-party library) must
    // share CPU proportionally with a competing light group.
    for is_mt in [false, true] {
        let workers = if is_mt { 2 } else { 1 };
        let rt = build_rt(is_mt, workers, soft_cfg(2));
        rt.block_on(async {
            let handle = tokio::runtime::Handle::current();
            let heavy = handle.create_task_group(
                TaskGroupConfig::new()
                    .weight(100)
                    .inherit_on_spawn(true),
            );
            let light = handle.create_task_group(
                TaskGroupConfig::new()
                    .weight(300)
                    .inherit_on_spawn(true),
            );

            let stop = Arc::new(AtomicBool::new(false));
            let heavy_work = Arc::new(AtomicU64::new(0));
            let light_work = Arc::new(AtomicU64::new(0));

            let heavy_driver = heavy.spawn({
                let stop = Arc::clone(&stop);
                let work = Arc::clone(&heavy_work);
                async move {
                    let mut set = JoinSet::new();
                    for _ in 0..16 {
                        let stop = Arc::clone(&stop);
                        let work = Arc::clone(&work);
                        set.spawn(async move {
                            while !stop.load(Ordering::Relaxed) {
                                spin_for(Duration::from_micros(250));
                                work.fetch_add(1, Ordering::Relaxed);
                                coop::consume_budget().await;
                            }
                        });
                    }
                    while let Some(res) = set.join_next().await {
                        res.unwrap();
                    }
                }
            });

            let light_driver = light.spawn({
                let stop = Arc::clone(&stop);
                let work = Arc::clone(&light_work);
                async move {
                    let mut set = JoinSet::new();
                    for _ in 0..2 {
                        let stop = Arc::clone(&stop);
                        let work = Arc::clone(&work);
                        set.spawn(async move {
                            while !stop.load(Ordering::Relaxed) {
                                spin_for(Duration::from_micros(250));
                                work.fetch_add(1, Ordering::Relaxed);
                                coop::consume_budget().await;
                            }
                        });
                    }
                    while let Some(res) = set.join_next().await {
                        res.unwrap();
                    }
                }
            });

            tokio::time::sleep(Duration::from_millis(180)).await;
            stop.store(true, Ordering::Relaxed);
            heavy_driver.await.unwrap();
            light_driver.await.unwrap();

            let cpu_h = heavy.cpu_time().as_secs_f64();
            let cpu_l = light.cpu_time().as_secs_f64();
            let ratio = cpu_l / cpu_h.max(1e-9);
            assert!(
                heavy.cpu_time() > Duration::from_millis(10) && light.cpu_time() > Duration::from_millis(10),
                "expected plain JoinSet children to bill CPU to their inherited groups (cpu_h={:?}, cpu_l={:?}, is_mt={is_mt})",
                heavy.cpu_time(),
                light.cpu_time(),
            );
            assert!(
                (1.6..=5.0).contains(&ratio),
                "expected ~3:1 CPU ratio for inheriting light (w=300, 2 JoinSet tasks) vs heavy (w=100, 16 JoinSet tasks), got {:.2}x (cpu_h={:?}, cpu_l={:?}, work_h={}, work_l={}, is_mt={is_mt})",
                ratio,
                heavy.cpu_time(),
                light.cpu_time(),
                heavy_work.load(Ordering::Relaxed),
                light_work.load(Ordering::Relaxed),
            );
        });
    }

    // Hard preemption: 5 non-yielding children fanned out via plain
    // `JoinSet::spawn` inside an inheriting heavy group (w=100) must not starve
    // 1 non-yielding child in a competing light group (w=300).
    #[cfg(feature = "preempt-hard")]
    for is_mt in [false, true] {
        let rt = build_rt(is_mt, 1, hard_only_cfg(3));
        rt.block_on(async {
            let handle = tokio::runtime::Handle::current();
            let heavy = handle.create_task_group(
                TaskGroupConfig::new()
                    .weight(100)
                    .inherit_on_spawn(true),
            );
            let light = handle.create_task_group(
                TaskGroupConfig::new()
                    .weight(300)
                    .inherit_on_spawn(true),
            );

            let stop = Arc::new(AtomicBool::new(false));
            let heavy_driver = heavy.spawn({
                let stop = Arc::clone(&stop);
                async move {
                    let mut set = JoinSet::new();
                    for _ in 0..5 {
                        let stop = Arc::clone(&stop);
                        set.spawn(async move {
                            while !stop.load(Ordering::Relaxed) {
                                spin_for(Duration::from_micros(200));
                            }
                        });
                    }
                    while let Some(res) = set.join_next().await {
                        res.unwrap();
                    }
                }
            });

            let light_driver = light.spawn({
                let stop = Arc::clone(&stop);
                async move {
                    let mut set = JoinSet::new();
                    set.spawn(async move {
                        while !stop.load(Ordering::Relaxed) {
                            spin_for(Duration::from_micros(200));
                        }
                    });
                    while let Some(res) = set.join_next().await {
                        res.unwrap();
                    }
                }
            });

            tokio::time::sleep(Duration::from_millis(200)).await;
            stop.store(true, Ordering::Relaxed);
            heavy_driver.await.unwrap();
            light_driver.await.unwrap();

            let cpu_h = heavy.cpu_time().as_secs_f64();
            let cpu_l = light.cpu_time().as_secs_f64();
            let ratio = cpu_l / cpu_h.max(1e-9);
            assert!(
                ratio >= 1.6,
                "expected inheriting light (w=300, 1 JoinSet child) to outrun heavy (w=100, 5 JoinSet children) under Hard preemption, got {:.2}x (cpu_h={:?}, cpu_l={:?}, is_mt={is_mt})",
                ratio,
                heavy.cpu_time(),
                light.cpu_time(),
            );
        });
    }
}
