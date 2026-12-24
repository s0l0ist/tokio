#![cfg(all(
    tokio_unstable,
    feature = "full",
    feature = "preempt",
    not(loom),
    not(miri),
    not(target_os = "wasi")
))]
#![warn(rust_2018_idioms)]

use std::cell::Cell;
use std::future::Future;
#[cfg(feature = "preempt-hard")]
use std::io::ErrorKind;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::runtime::preempt::{
    clock::WallClock,
    exempt, exempt_guard,
    gate::Gate,
    meter::{Meter, SumMeter},
    monitor::{deliver, deliver_fn, once, Monitor, Stage},
    policy::{Action, Controller, Policy, Threshold},
    protocol::{Signal, Soft},
    CurrentSlot, DemotionContext, PreemptContext, PreemptionConfig, ReadyPollSample, SlotRegistry,
    WorkerSample,
};
use tokio::runtime::{Builder, LocalOptions};
use tokio::sync::mpsc;
use tokio::task::{self, coop, JoinSet};

fn spin_for(dur: Duration) {
    let start = Instant::now();
    let mut acc = 0u64;
    while start.elapsed() < dur {
        acc = acc.wrapping_add(1);
        std::hint::black_box(acc);
    }
}

fn soft_cfg(quantum_ms: u64) -> PreemptionConfig {
    PreemptionConfig::new(Soft)
        .with_monitor(
            WallClock,
            SumMeter::<Duration>::new(),
            once(
                Threshold::fixed(Duration::from_millis(quantum_ms), Action::Yield)
                    .when(PreemptContext::has_pending_work),
                deliver(Soft),
            ),
        )
        .tick_interval(Duration::from_millis(1))
}

#[test]
fn soft_preempts_consume_budget_multi_thread() {
    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(soft_cfg(5))
        .build()
        .unwrap();

    let b_ran_before_a_finished = Arc::new(AtomicBool::new(false));
    let a_finished = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let a_finished_for_a = Arc::clone(&a_finished);
        let a_finished_for_b = Arc::clone(&a_finished);
        let b_flag = Arc::clone(&b_ran_before_a_finished);

        let a = tokio::spawn(async move {
            // 30 iterations << Tokio's 128 cooperative budget, so without soft
            // preemption this loop would hold the single worker for ~60ms
            // without ever yielding to `b`.
            for _ in 0..30 {
                spin_for(Duration::from_millis(2));
                coop::consume_budget().await;
            }
            a_finished_for_a.store(true, Ordering::SeqCst);
        });

        let b = tokio::spawn(async move {
            if !a_finished_for_b.load(Ordering::SeqCst) {
                b_flag.store(true, Ordering::SeqCst);
            }
        });

        a.await.unwrap();
        b.await.unwrap();
    });

    assert!(
        b_ran_before_a_finished.load(Ordering::SeqCst),
        "soft preemption should yield task A at consume_budget before 128 budget is exhausted"
    );
}

#[test]
fn soft_preempts_ready_mpsc_recv_current_thread() {
    let rt = Builder::new_current_thread()
        .preemption(soft_cfg(5))
        .build()
        .unwrap();

    let b_ran_before_a_finished = Arc::new(AtomicBool::new(false));
    let a_finished = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let (tx, mut rx) = mpsc::unbounded_channel();
        for i in 0..30usize {
            tx.send(i).unwrap();
        }
        drop(tx);

        let a_finished_for_a = Arc::clone(&a_finished);
        let a_finished_for_b = Arc::clone(&a_finished);
        let b_flag = Arc::clone(&b_ran_before_a_finished);

        let a = tokio::spawn(async move {
            while let Some(_item) = rx.recv().await {
                spin_for(Duration::from_millis(2));
            }
            a_finished_for_a.store(true, Ordering::SeqCst);
        });

        let b = tokio::spawn(async move {
            if !a_finished_for_b.load(Ordering::SeqCst) {
                b_flag.store(true, Ordering::SeqCst);
            }
        });

        a.await.unwrap();
        b.await.unwrap();
    });

    assert!(
        b_ran_before_a_finished.load(Ordering::SeqCst),
        "soft preemption should yield an always-ready mpsc::recv loop on current_thread"
    );
}

#[test]
fn soft_preempts_current_slot_checkpoint() {
    let rt = Builder::new_current_thread()
        .preemption(soft_cfg(5))
        .build()
        .unwrap();

    let b_ran_before_a_finished = Arc::new(AtomicBool::new(false));
    let a_finished = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let a_finished_for_a = Arc::clone(&a_finished);
        let a_finished_for_b = Arc::clone(&a_finished);
        let b_flag = Arc::clone(&b_ran_before_a_finished);

        let a = tokio::spawn(async move {
            for _ in 0..30 {
                spin_for(Duration::from_millis(2));
                CurrentSlot.checkpoint().await;
            }
            a_finished_for_a.store(true, Ordering::SeqCst);
        });

        let b = tokio::spawn(async move {
            if !a_finished_for_b.load(Ordering::SeqCst) {
                b_flag.store(true, Ordering::SeqCst);
            }
        });

        a.await.unwrap();
        b.await.unwrap();
    });

    assert!(
        b_ran_before_a_finished.load(Ordering::SeqCst),
        "CurrentSlot.checkpoint().await should yield when soft preemption fires"
    );
}

#[test]
fn soft_preempts_root_future_on_current_thread() {
    let rt = Builder::new_current_thread()
        .preemption(soft_cfg(5))
        .build()
        .unwrap();

    let spawned_ran_mid_root = Arc::new(AtomicBool::new(false));
    let root_finished = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let root_finished_for_b = Arc::clone(&root_finished);
        let flag = Arc::clone(&spawned_ran_mid_root);

        let handle = tokio::spawn(async move {
            if !root_finished_for_b.load(Ordering::SeqCst) {
                flag.store(true, Ordering::SeqCst);
            }
        });

        for _ in 0..30 {
            spin_for(Duration::from_millis(2));
            coop::consume_budget().await;
        }
        root_finished.store(true, Ordering::SeqCst);

        handle.await.unwrap();
    });

    assert!(
        spawned_ran_mid_root.load(Ordering::SeqCst),
        "soft preemption should also preempt the current_thread block_on root future"
    );
}

#[test]
fn soft_preempts_local_runtime() {
    let rt = Builder::new_current_thread()
        .preemption(soft_cfg(5))
        .build_local(LocalOptions::default())
        .unwrap();

    let b_ran_before_a_finished = Rc::new(Cell::new(false));
    let a_finished = Rc::new(Cell::new(false));

    rt.block_on(async {
        let a_finished_for_a = Rc::clone(&a_finished);
        let a_finished_for_b = Rc::clone(&a_finished);
        let b_flag = Rc::clone(&b_ran_before_a_finished);

        let a = task::spawn_local(async move {
            for _ in 0..30 {
                spin_for(Duration::from_millis(2));
                coop::consume_budget().await;
            }
            a_finished_for_a.set(true);
        });

        let b = task::spawn_local(async move {
            if !a_finished_for_b.get() {
                b_flag.set(true);
            }
        });

        a.await.unwrap();
        b.await.unwrap();
    });

    assert!(
        b_ran_before_a_finished.get(),
        "LocalRuntime should support work-aware soft preemption for !Send tasks"
    );
}

#[test]
fn work_aware_detects_lifo_slot_task_without_drivers() {
    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(soft_cfg(5))
        .build()
        .unwrap();

    let b_ran_before_a_finished = Arc::new(AtomicBool::new(false));
    let a_finished = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let a_finished_for_a = Arc::clone(&a_finished);
        let a_finished_for_b = Arc::clone(&a_finished);
        let b_flag = Arc::clone(&b_ran_before_a_finished);

        let a = tokio::spawn(async move {
            // Spawn `b` from inside worker 0 so it lands in `core.lifo_slot`
            // (with empty inject and steal queues and no I/O or time driver).
            let b = tokio::spawn(async move {
                if !a_finished_for_b.load(Ordering::SeqCst) {
                    b_flag.store(true, Ordering::SeqCst);
                }
            });

            for _ in 0..30 {
                spin_for(Duration::from_millis(2));
                coop::consume_budget().await;
            }
            a_finished_for_a.store(true, Ordering::SeqCst);
            b.await.unwrap();
        });

        a.await.unwrap();
    });

    assert!(
        b_ran_before_a_finished.load(Ordering::SeqCst),
        "work-aware policy must detect queued tasks residing in a worker's LIFO slot"
    );
}

#[test]
fn work_aware_does_not_preempt_uncontended_task_with_idle_worker() {
    // 2 workers, no I/O or time drivers enabled. A single task leaves 1 worker
    // parked idle with 0 queued tasks, so `has_pending_work()` is false.
    let rt = Builder::new_multi_thread()
        .worker_threads(2)
        .preemption(soft_cfg(5))
        .build()
        .unwrap();

    let ever_requested = Arc::new(AtomicBool::new(false));
    let budget_dropped = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let ever_requested = Arc::clone(&ever_requested);
        let budget_dropped = Arc::clone(&budget_dropped);

        // Give the sibling worker a brief moment to settle into its parked state.
        std::thread::sleep(Duration::from_millis(15));

        tokio::spawn(async move {
            for _ in 0..15 {
                spin_for(Duration::from_millis(2));
                if CurrentSlot.is_requested() {
                    ever_requested.store(true, Ordering::SeqCst);
                }
                if !coop::has_budget_remaining() {
                    budget_dropped.store(true, Ordering::SeqCst);
                }
                coop::consume_budget().await;
            }
        })
        .await
        .unwrap();
    });

    assert!(
        !ever_requested.load(Ordering::SeqCst),
        "uncontended task with an idle sibling worker and no drivers should not be preempted"
    );
    assert!(
        !budget_dropped.load(Ordering::SeqCst),
        "cooperative budget should remain available when work-aware guard suppresses preemption"
    );
}

#[test]
fn work_aware_preempts_for_driver_when_all_workers_busy() {
    // 1 worker + time driver enabled: `all_workers_busy() && driver_enabled()`
    // is true even with no sibling tasks queued, preventing driver starvation.
    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .enable_time()
        .preemption(soft_cfg(5))
        .build()
        .unwrap();

    let saw_preempt = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let saw_preempt = Arc::clone(&saw_preempt);
        tokio::spawn(async move {
            let start = Instant::now();
            while start.elapsed() < Duration::from_millis(200) {
                if CurrentSlot.is_requested() {
                    saw_preempt.store(true, Ordering::SeqCst);
                    break;
                }
                spin_for(Duration::from_millis(1));
            }
        })
        .await
        .unwrap();
    });

    assert!(
        saw_preempt.load(Ordering::SeqCst),
        "work-aware policy should preempt when all workers are busy and a driver is enabled"
    );
}

#[test]
fn unconstrained_ignores_soft_preemption_and_preserves_timeout_and_joinset() {
    // Unconditional soft preemption (no `.when(...)` guard).
    let unconditional_soft = PreemptionConfig::new(Soft)
        .with_monitor(
            WallClock,
            SumMeter::<Duration>::new(),
            once(
                Threshold::fixed(Duration::from_millis(2), Action::Yield),
                deliver(Soft),
            ),
        )
        .tick_interval(Duration::from_millis(1));

    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .enable_time()
        .preemption(unconditional_soft)
        .build()
        .unwrap();

    rt.block_on(async {
        tokio::spawn(async {
            // Prepare a completed task inside JoinSet before entering the
            // unconstrained section.
            let mut join_set = JoinSet::new();
            join_set.spawn(async { 7usize });
            // Yield once so the spawned JoinSet task finishes.
            task::yield_now().await;

            // 1. Inside `task::unconstrained`, soft preemption must not hide
            //    cooperative budget or force `consume_budget` to yield.
            task::unconstrained(async {
                // Spin inside a single poll until Sysmon sets the soft request.
                let start = Instant::now();
                while !CurrentSlot.is_requested() && start.elapsed() < Duration::from_millis(200) {
                    spin_for(Duration::from_millis(1));
                }
                assert!(
                    CurrentSlot.is_requested(),
                    "precondition: Sysmon should have flagged CurrentSlot"
                );

                // `unconstrained` must hide soft preemption from coop checks.
                assert!(
                    coop::has_budget_remaining(),
                    "has_budget_remaining must stay true inside unconstrained"
                );

                // `consume_budget().await` must not yield inside unconstrained.
                {
                    let consume = coop::consume_budget();
                    tokio::pin!(consume);
                    let waker = std::task::Waker::noop();
                    let mut cx = std::task::Context::from_waker(waker);
                    assert!(
                        consume.as_mut().poll(&mut cx).is_ready(),
                        "consume_budget must remain Ready inside unconstrained even when soft-preempted"
                    );
                }
            })
            .await;

            // 2. Outside `task::unconstrained` (normal constrained poll) with
            //    soft preemption actively signaled:
            //    - `JoinSet::try_join_next` uses `unconstrained` internally and
            //      must still observe the finished task immediately.
            let start = Instant::now();
            while !CurrentSlot.is_requested() && start.elapsed() < Duration::from_millis(200) {
                spin_for(Duration::from_millis(1));
            }
            assert!(CurrentSlot.is_requested());
            assert!(
                !coop::has_budget_remaining(),
                "constrained task must observe soft preemption via has_budget_remaining"
            );
            let joined = join_set.try_join_next();
            assert_eq!(joined.unwrap().unwrap(), 7);

            //    - `tokio::time::timeout` polls its deadline under `unconstrained`
            //      when the inner future exhausts budget (here via soft preemption),
            //      so an already-elapsed deadline must still fire on the same poll.
            let past_deadline = tokio::time::Instant::now();
            tokio::time::sleep(Duration::from_millis(5)).await;
            assert!(
                coop::has_budget_remaining(),
                "fresh poll after sleep should have budget remaining"
            );
            let spin_until_preempted = std::future::poll_fn(|_cx| {
                let start = Instant::now();
                while !CurrentSlot.is_requested() && start.elapsed() < Duration::from_millis(200) {
                    spin_for(Duration::from_millis(1));
                }
                assert!(CurrentSlot.is_requested());
                std::task::Poll::<()>::Pending
            });
            let timed = tokio::time::timeout_at(past_deadline, spin_until_preempted);
            tokio::pin!(timed);
            let waker = std::task::Waker::noop();
            let mut cx = std::task::Context::from_waker(waker);
            assert!(
                matches!(timed.as_mut().poll(&mut cx), std::task::Poll::Ready(Err(_))),
                "elapsed timeout must still fire when inner future triggers soft preemption"
            );
        })
        .await
        .unwrap();
    });
}

#[test]
fn composable_custom_monitor_and_deliver_telemetry() {
    let telemetry_hits = Arc::new(AtomicUsize::new(0));
    let hits_for_hook = Arc::clone(&telemetry_hits);

    let meter = SumMeter::<Duration>::new().tee(SumMeter::<u64>::new().with_sample(1));
    let policy = Threshold::fixed(Duration::from_millis(4), Action::Yield)
        .map_reading(|(elapsed, _ticks)| elapsed)
        .and(Threshold::fixed(2_u64, ()).map_reading(|(_elapsed, ticks)| ticks))
        .when(|ctx: &PreemptContext| ctx.has_queued_tasks());

    let delivery = (
        deliver(Soft),
        deliver_fn(move |_target, _action: &Action| {
            hits_for_hook.fetch_add(1, Ordering::Relaxed);
        }),
    );

    let cfg = PreemptionConfig::new(Soft)
        .with_monitor(WallClock, meter, once(policy, delivery))
        .tick_interval(Duration::from_millis(1));

    let rt = Builder::new_current_thread()
        .preemption(cfg)
        .build()
        .unwrap();

    let b_ran_before_a_finished = Arc::new(AtomicBool::new(false));
    let a_finished = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let a_finished_for_a = Arc::clone(&a_finished);
        let a_finished_for_b = Arc::clone(&a_finished);
        let b_flag = Arc::clone(&b_ran_before_a_finished);

        let a = tokio::spawn(async move {
            for _ in 0..30 {
                spin_for(Duration::from_millis(2));
                coop::consume_budget().await;
            }
            a_finished_for_a.store(true, Ordering::SeqCst);
        });

        let b = tokio::spawn(async move {
            if !a_finished_for_b.load(Ordering::SeqCst) {
                b_flag.store(true, Ordering::SeqCst);
            }
        });

        a.await.unwrap();
        b.await.unwrap();
    });

    assert!(b_ran_before_a_finished.load(Ordering::SeqCst));
    assert!(
        telemetry_hits.load(Ordering::Relaxed) >= 1,
        "custom deliver_fn telemetry hook should fire on preemption"
    );
}

#[test]
fn composable_cpu_monitor_and_worker_sample_monitor() {
    // 1. Per-worker ThreadCpuClock monitor
    let cpu_hits = Arc::new(AtomicUsize::new(0));
    let cpu_hits_hook = Arc::clone(&cpu_hits);

    let cpu_cfg = PreemptionConfig::new(Soft)
        .with_cpu_monitor(
            SumMeter::<Duration>::new(),
            once(
                Threshold::fixed(Duration::from_millis(5), Action::Yield)
                    .when(PreemptContext::has_pending_work),
                (
                    deliver(Soft),
                    deliver_fn(move |_, _| {
                        cpu_hits_hook.fetch_add(1, Ordering::Relaxed);
                    }),
                ),
            ),
        )
        .tick_interval(Duration::from_millis(1));

    let rt_cpu = Builder::new_current_thread()
        .preemption(cpu_cfg)
        .build()
        .unwrap();

    let cpu_interleaved = Arc::new(AtomicBool::new(false));
    let cpu_a_done = Arc::new(AtomicBool::new(false));

    rt_cpu.block_on(async {
        let done_a = Arc::clone(&cpu_a_done);
        let done_b = Arc::clone(&cpu_a_done);
        let flag = Arc::clone(&cpu_interleaved);

        let a = tokio::spawn(async move {
            for _ in 0..30 {
                spin_for(Duration::from_millis(2));
                coop::consume_budget().await;
            }
            done_a.store(true, Ordering::SeqCst);
        });
        let b = tokio::spawn(async move {
            if !done_b.load(Ordering::SeqCst) {
                flag.store(true, Ordering::SeqCst);
            }
        });
        a.await.unwrap();
        b.await.unwrap();
    });

    assert!(cpu_interleaved.load(Ordering::SeqCst));
    assert!(cpu_hits.load(Ordering::Relaxed) >= 1);

    // 2. Dual Wall + CPU WorkerSample monitor (`wall >= 10s OR cpu >= 5ms`)
    let sample_hits = Arc::new(AtomicUsize::new(0));
    let sample_hits_hook = Arc::clone(&sample_hits);

    let sample_meter = SumMeter::<Duration>::new()
        .map_sample(WorkerSample::wall)
        .tee(SumMeter::<Duration>::new().map_sample(WorkerSample::cpu));
    let sample_policy = Threshold::fixed(Duration::from_secs(10), Action::Yield)
        .zip_or(Threshold::fixed(Duration::from_millis(5), Action::Yield))
        .when(PreemptContext::has_pending_work);

    let sample_cfg = PreemptionConfig::new(Soft)
        .with_worker_sample_monitor(
            sample_meter,
            once(
                sample_policy,
                (
                    deliver(Soft),
                    deliver_fn(move |_, _| {
                        sample_hits_hook.fetch_add(1, Ordering::Relaxed);
                    }),
                ),
            ),
        )
        .tick_interval(Duration::from_millis(1));

    let rt_sample = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(sample_cfg)
        .build()
        .unwrap();

    let sample_interleaved = Arc::new(AtomicBool::new(false));
    let sample_a_done = Arc::new(AtomicBool::new(false));

    rt_sample.block_on(async {
        let done_a = Arc::clone(&sample_a_done);
        let done_b = Arc::clone(&sample_a_done);
        let flag = Arc::clone(&sample_interleaved);

        let a = tokio::spawn(async move {
            for _ in 0..30 {
                spin_for(Duration::from_millis(2));
                coop::consume_budget().await;
            }
            done_a.store(true, Ordering::SeqCst);
        });
        let b = tokio::spawn(async move {
            if !done_b.load(Ordering::SeqCst) {
                flag.store(true, Ordering::SeqCst);
            }
        });
        a.await.unwrap();
        b.await.unwrap();
    });

    assert!(sample_interleaved.load(Ordering::SeqCst));
    assert!(sample_hits.load(Ordering::Relaxed) >= 1);
}

#[test]
fn block_in_place_is_exempt_from_preemption() {
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_hook = Arc::clone(&hits);

    let cfg = PreemptionConfig::new(Soft)
        .with_monitor(
            WallClock,
            SumMeter::<Duration>::new(),
            once(
                Threshold::fixed(Duration::from_millis(3), Action::Yield),
                (
                    deliver(Soft),
                    deliver_fn(move |_, _| {
                        hits_hook.fetch_add(1, Ordering::Relaxed);
                    }),
                ),
            ),
        )
        .tick_interval(Duration::from_millis(1));

    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(cfg)
        .build()
        .unwrap();

    rt.block_on(async {
        tokio::spawn(async {
            task::block_in_place(|| {
                std::thread::sleep(Duration::from_millis(35));
                assert!(
                    !CurrentSlot.is_requested(),
                    "block_in_place must exempt the worker slot from preemption"
                );
            });
        })
        .await
        .unwrap();
    });

    assert_eq!(
        hits.load(Ordering::Relaxed),
        0,
        "Sysmon must not fire preemption requests while worker is inside block_in_place"
    );
}

#[cfg(feature = "preempt-hard")]
#[test]
fn hard_preemption_rejected_on_local_runtime() {
    let hard_cfg = PreemptionConfig::new(tokio::runtime::preempt::protocol::Hard);

    // LocalRuntime always rejects Hard with InvalidInput because !Send tasks
    // sharing Rc/Cell/RefCell are unsound under asynchronous preemption.
    let err = Builder::new_current_thread()
        .preemption(hard_cfg)
        .build_local(LocalOptions::default())
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
}

#[test]
fn multiple_runtimes_share_sysmon_and_respawn_after_teardown() {
    let make_cfg = || soft_cfg(5);

    let rt1 = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(make_cfg())
        .build()
        .unwrap();
    let rt2 = Builder::new_current_thread()
        .preemption(make_cfg())
        .build()
        .unwrap();

    // Both runtimes work concurrently on the shared Sysmon.
    let verify = |rt: &tokio::runtime::Runtime| {
        let interleaved = Arc::new(AtomicBool::new(false));
        let a_done = Arc::new(AtomicBool::new(false));
        rt.block_on(async {
            let done_a = Arc::clone(&a_done);
            let done_b = Arc::clone(&a_done);
            let flag = Arc::clone(&interleaved);
            let a = tokio::spawn(async move {
                for _ in 0..30 {
                    spin_for(Duration::from_millis(2));
                    coop::consume_budget().await;
                }
                done_a.store(true, Ordering::SeqCst);
            });
            let b = tokio::spawn(async move {
                if !done_b.load(Ordering::SeqCst) {
                    flag.store(true, Ordering::SeqCst);
                }
            });
            a.await.unwrap();
            b.await.unwrap();
        });
        assert!(interleaved.load(Ordering::SeqCst));
    };

    verify(&rt1);
    verify(&rt2);

    // Drop rt1; rt2 must keep working.
    drop(rt1);
    verify(&rt2);

    // Drop rt2 (last live runtime -> shared Sysmon shuts down cleanly).
    drop(rt2);

    // Re-creating a fresh runtime must spawn a fresh shared Sysmon and work.
    let rt3 = Builder::new_current_thread()
        .preemption(make_cfg())
        .build()
        .unwrap();
    verify(&rt3);
}

#[test]
fn stage_combinators_when_and_map_context() {
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_hook = Arc::clone(&hits);

    // Gate at the Stage layer with `Stage::when` and `Stage::map_context` /
    // `Stage::map_reading`.
    let stage = once(
        Threshold::fixed(Duration::from_millis(4), Action::Yield),
        (
            deliver(Soft),
            deliver_fn(move |_, _| {
                hits_hook.fetch_add(1, Ordering::Relaxed);
            }),
        ),
    )
    .map_context(|_ctx: PreemptContext| ())
    .when(PreemptContext::has_queued_tasks);

    let cfg = PreemptionConfig::new(Soft)
        .with_monitor(WallClock, SumMeter::<Duration>::new(), stage)
        .tick_interval(Duration::from_millis(1));

    let rt = Builder::new_current_thread()
        .preemption(cfg)
        .build()
        .unwrap();

    let b_ran_before_a_finished = Arc::new(AtomicBool::new(false));
    let a_finished = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let done_a = Arc::clone(&a_finished);
        let done_b = Arc::clone(&a_finished);
        let flag = Arc::clone(&b_ran_before_a_finished);

        let a = tokio::spawn(async move {
            for _ in 0..30 {
                spin_for(Duration::from_millis(2));
                coop::consume_budget().await;
            }
            done_a.store(true, Ordering::SeqCst);
        });
        let b = tokio::spawn(async move {
            if !done_b.load(Ordering::SeqCst) {
                flag.store(true, Ordering::SeqCst);
            }
        });
        a.await.unwrap();
        b.await.unwrap();
    });

    assert!(b_ran_before_a_finished.load(Ordering::SeqCst));
    assert!(hits.load(Ordering::Relaxed) >= 1);
}

#[test]
fn nested_exempt_guards_preserve_outer_exemption() {
    let cfg = PreemptionConfig::new(Soft)
        .with_monitor(
            WallClock,
            SumMeter::<Duration>::new(),
            once(
                Threshold::fixed(Duration::from_millis(3), Action::Yield),
                deliver(Soft),
            ),
        )
        .tick_interval(Duration::from_millis(1));

    let rt = Builder::new_current_thread()
        .preemption(cfg)
        .build()
        .unwrap();

    rt.block_on(async {
        // Outer exemption remains active across inner `exempt(...)` exit.
        let outer = exempt_guard();
        exempt(|| {
            spin_for(Duration::from_millis(15));
            assert!(!CurrentSlot.is_requested());
        });
        // Inner exited, outer still held -> still exempt.
        spin_for(Duration::from_millis(15));
        assert!(
            !CurrentSlot.is_requested(),
            "outer exempt_guard must stay active after inner exempt finishes"
        );
        drop(outer);

        // Once outermost exemption drops, Sysmon fires soft preemption normally.
        let start = Instant::now();
        while !CurrentSlot.is_requested() && start.elapsed() < Duration::from_millis(200) {
            spin_for(Duration::from_millis(1));
        }
        assert!(
            CurrentSlot.is_requested(),
            "soft preemption should resume after outermost exempt_guard drops"
        );
    });
}

fn assert_two_tasks_alternate(rt: &tokio::runtime::Runtime) {
    let last_runner = Arc::new(AtomicUsize::new(0));
    let switches = Arc::new(AtomicUsize::new(0));

    rt.block_on(async {
        let spawn_worker = |id: usize| {
            let last_runner = Arc::clone(&last_runner);
            let switches = Arc::clone(&switches);
            tokio::spawn(async move {
                // 30 iterations << 128 coop budget; without Defer visibility in
                // PreemptContext, once task 1 yields into Defer, task 2 would
                // see 0 queued tasks and run straight to completion with <= 2
                // switches.
                for _ in 0..30 {
                    let prev = last_runner.swap(id, Ordering::SeqCst);
                    if prev != 0 && prev != id {
                        switches.fetch_add(1, Ordering::SeqCst);
                    }
                    spin_for(Duration::from_millis(2));
                    coop::consume_budget().await;
                }
            })
        };

        let a = spawn_worker(1);
        let b = spawn_worker(2);
        a.await.unwrap();
        b.await.unwrap();
    });

    assert!(
        switches.load(Ordering::SeqCst) >= 4,
        "two heavy tasks should alternate multiple times across deferred yields, got {} switches",
        switches.load(Ordering::SeqCst)
    );
}

#[test]
fn work_aware_ping_pong_sees_deferred_tasks_multi_thread() {
    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(soft_cfg(5))
        .build()
        .unwrap();

    assert_two_tasks_alternate(&rt);
}

#[test]
fn work_aware_ping_pong_sees_deferred_tasks_current_thread() {
    let rt = Builder::new_current_thread()
        .preemption(soft_cfg(5))
        .build()
        .unwrap();

    assert_two_tasks_alternate(&rt);
}

#[test]
fn work_aware_preempts_driver_starvation_with_idle_condvar_worker() {
    // 2 workers with time driver enabled and default eager_driver_handoff=false.
    // When a timer fires, the worker that held `shared.driver` wakes up to poll
    // the task while the sibling stays asleep on its condvar (`driver_parked == false`).
    let rt = Builder::new_multi_thread()
        .worker_threads(2)
        .enable_time()
        .preemption(soft_cfg(5))
        .build()
        .unwrap();

    let saw_preempt = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let saw_preempt = Arc::clone(&saw_preempt);
        tokio::spawn(async move {
            // Sleep briefly so both workers park (one on the driver, one on condvar),
            // and the timer wakeup resumes this task on the driver-holding worker.
            tokio::time::sleep(Duration::from_millis(15)).await;

            let start = Instant::now();
            while start.elapsed() < Duration::from_millis(200) {
                if CurrentSlot.is_requested() {
                    saw_preempt.store(true, Ordering::SeqCst);
                    break;
                }
                spin_for(Duration::from_millis(1));
            }
        })
        .await
        .unwrap();
    });

    assert!(
        saw_preempt.load(Ordering::SeqCst),
        "work-aware policy should preempt when no worker is parked on the enabled driver"
    );
}

#[test]
fn nested_block_in_place_with_block_on_does_not_starve_sysmon() {
    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(soft_cfg(5))
        .build()
        .unwrap();

    let handle = rt.handle().clone();
    let b_ran_before_a_finished = Arc::new(AtomicBool::new(false));
    let a_finished = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let handle = handle.clone();
        let b_flag = Arc::clone(&b_ran_before_a_finished);
        let a_done = Arc::clone(&a_finished);

        tokio::spawn(async move {
            task::block_in_place(move || {
                // Re-enter runtime on the same thread via `block_on` and nest a
                // second `block_in_place`. This must not double-decrement
                // `Activity` and put Sysmon to sleep while the replacement
                // worker runs tasks A and B.
                let inner_handle = handle.clone();
                handle.block_on(async move {
                    task::block_in_place(move || {
                        let done_a = Arc::clone(&a_done);
                        let done_b = Arc::clone(&a_done);

                        let a = inner_handle.spawn(async move {
                            for _ in 0..30 {
                                spin_for(Duration::from_millis(2));
                                coop::consume_budget().await;
                            }
                            done_a.store(true, Ordering::SeqCst);
                        });
                        let b = inner_handle.spawn(async move {
                            if !done_b.load(Ordering::SeqCst) {
                                b_flag.store(true, Ordering::SeqCst);
                            }
                        });

                        inner_handle.block_on(async {
                            a.await.unwrap();
                            b.await.unwrap();
                        });
                    });
                });
            });
        })
        .await
        .unwrap();
    });

    assert!(
        b_ran_before_a_finished.load(Ordering::SeqCst),
        "Sysmon must stay active for replacement worker during nested block_in_place"
    );
}

#[test]
#[cfg(target_has_atomic = "64")]
fn soft_runtime_metrics_count_soft_and_not_hard_preemptions() {
    for is_mt in [true, false] {
        let cfg = soft_cfg(3);
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .preemption(cfg)
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .preemption(cfg)
                .build()
                .unwrap()
        };
        let metrics = rt.metrics();

        rt.block_on(async {
            let a = tokio::spawn(async {
                for _ in 0..30 {
                    spin_for(Duration::from_millis(2));
                    coop::consume_budget().await;
                }
            });
            let b = tokio::spawn(async {
                task::yield_now().await;
            });
            a.await.unwrap();
            b.await.unwrap();
        });

        drop(rt);
        assert!(
            metrics.worker_soft_preempt_count(0) > 0,
            "worker_soft_preempt_count should be > 0 after soft preemption (is_mt={is_mt})"
        );
        #[cfg(feature = "preempt-hard")]
        assert_eq!(
            metrics.worker_hard_preempt_count(0),
            0,
            "worker_hard_preempt_count must remain 0 in soft-only mode (is_mt={is_mt})"
        );
    }
}

#[test]
fn soft_block_in_place_handle_block_on_does_not_deadlock_on_signaled_slot() {
    let (done_tx, done_rx) = std::sync::mpsc::channel();

    let worker = std::thread::spawn(move || {
        let rt = Builder::new_multi_thread()
            .worker_threads(1)
            .preemption(soft_cfg(2))
            .build()
            .unwrap();

        let handle = rt.handle().clone();
        let stop_sibling = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_sibling);

        let val = rt.block_on(async move {
            let sibling = tokio::spawn(async move {
                while !stop_clone.load(Ordering::Relaxed) {
                    task::yield_now().await;
                }
            });

            let main_task = tokio::spawn(async move {
                // Spin until soft preemption raises `CurrentSlot.is_requested()`
                // on this worker turn, then immediately enter `block_in_place`
                // + `Handle::block_on` with a cooperative budget check.
                let start = Instant::now();
                while !CurrentSlot.is_requested() {
                    assert!(
                        start.elapsed() < Duration::from_secs(3),
                        "soft preemption signal never arrived"
                    );
                    spin_for(Duration::from_millis(1));
                }

                task::block_in_place(move || {
                    handle.block_on(async {
                        coop::consume_budget().await;
                        42usize
                    })
                })
            });

            let val = main_task.await.unwrap();
            stop_sibling.store(true, Ordering::Relaxed);
            sibling.await.unwrap();
            val
        });

        drop(rt);
        let _ = done_tx.send(val);
    });

    let val = done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("block_in_place + Handle::block_on deadlocked under signaled soft slot");
    assert_eq!(val, 42);
    worker.join().unwrap();
}

#[test]
fn soft_multi_thread_drop_preempts_checkpoint_loop_to_exit() {
    let (done_tx, done_rx) = std::sync::mpsc::channel();

    let t = std::thread::spawn(move || {
        // Deliberately omit `.enable_all()` so shutdown cannot rely on driver
        // activity — `Sysmon` must remain registered until workers exit and
        // treat runtime shutdown as pending work.
        let rt = Builder::new_multi_thread()
            .worker_threads(1)
            .preemption(soft_cfg(3))
            .build()
            .unwrap();

        let started = Arc::new(AtomicBool::new(false));
        let started_clone = Arc::clone(&started);
        rt.spawn(async move {
            started_clone.store(true, Ordering::Release);
            loop {
                spin_for(Duration::from_millis(1));
                CurrentSlot.checkpoint().await;
            }
        });

        let wait_start = Instant::now();
        while !started.load(Ordering::Acquire) {
            assert!(wait_start.elapsed() < Duration::from_secs(2));
            std::thread::yield_now();
        }

        drop(rt);
        let _ = done_tx.send(());
    });

    done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("dropping multi_thread runtime hung waiting for checkpoint loop to yield");
    t.join().unwrap();
}

#[test]
fn composable_signal_gate_yields_without_sysmon() {
    for is_mt in [true, false] {
        let signal = Arc::new(Signal::new());
        let sig_for_gate = Arc::clone(&signal);

        // No `.with_monitor(...)` -> no Sysmon thread; cooperative preemption is
        // driven solely by the caller-supplied composable Signal gate.
        let cfg = PreemptionConfig::new(Soft).with_gate(sig_for_gate);
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .preemption(cfg)
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .preemption(cfg)
                .build()
                .unwrap()
        };
        #[cfg(target_has_atomic = "64")]
        let metrics = rt.metrics();

        // 1. Signal unset -> task A does not yield within Tokio's 128 budget.
        let b_ran_unset = Arc::new(AtomicBool::new(false));
        let a_done_unset = Arc::new(AtomicBool::new(false));
        rt.block_on(async {
            let done_a = Arc::clone(&a_done_unset);
            let done_b = Arc::clone(&a_done_unset);
            let flag = Arc::clone(&b_ran_unset);

            let a = tokio::spawn(async move {
                for _ in 0..30 {
                    coop::consume_budget().await;
                }
                done_a.store(true, Ordering::SeqCst);
            });
            let b = tokio::spawn(async move {
                if !done_b.load(Ordering::SeqCst) {
                    flag.store(true, Ordering::SeqCst);
                }
            });
            a.await.unwrap();
            b.await.unwrap();
        });
        assert!(
            !b_ran_unset.load(Ordering::SeqCst),
            "unset signal gate must not force yields (is_mt={is_mt})"
        );
        #[cfg(target_has_atomic = "64")]
        assert_eq!(metrics.worker_soft_preempt_count(0), 0);

        // 2. Signal raised -> yields at consume_budget and ready mpsc::recv,
        //    demotes LIFO, increments soft preempt metric, and respects
        //    `task::unconstrained` and `exempt`.
        signal.request();
        let b_ran_set = Arc::new(AtomicBool::new(false));
        let a_done_set = Arc::new(AtomicBool::new(false));
        let sig_for_task = Arc::clone(&signal);
        rt.block_on(async {
            let (tx, mut rx) = mpsc::unbounded_channel();
            for i in 0..16usize {
                tx.send(i).unwrap();
            }
            drop(tx);

            let done_a = Arc::clone(&a_done_set);
            let done_b = Arc::clone(&a_done_set);
            let flag = Arc::clone(&b_ran_set);
            let sig_for_b = Arc::clone(&sig_for_task);

            let a = tokio::spawn(async move {
                // Unconstrained ignores the custom gate.
                task::unconstrained(async {
                    assert!(coop::has_budget_remaining());
                    let consume = coop::consume_budget();
                    tokio::pin!(consume);
                    let waker = std::task::Waker::noop();
                    let mut cx = std::task::Context::from_waker(waker);
                    assert!(consume.as_mut().poll(&mut cx).is_ready());
                })
                .await;

                // First cooperative unit in a poll always succeeds so sticky
                // gates never livelock; once committed, `has_budget_remaining()`
                // accurately reflects the raised sticky signal gate read-only,
                // while `exempt(...)` suppresses the gate inside its scope.
                assert!(coop::has_budget_remaining());
                coop::consume_budget().await;
                assert!(!coop::has_budget_remaining());
                exempt(|| {
                    assert!(
                        coop::has_budget_remaining(),
                        "exempt() must suppress runtime Gate before latch"
                    );
                });
                {
                    let second = coop::consume_budget();
                    tokio::pin!(second);
                    let waker = std::task::Waker::noop();
                    let mut cx = std::task::Context::from_waker(waker);
                    assert!(second.as_mut().poll(&mut cx).is_pending());
                }
                assert!(!coop::has_budget_remaining());
                exempt(|| {
                    assert!(
                        coop::has_budget_remaining(),
                        "exempt() must suppress runtime Gate even after latch"
                    );
                });
                assert!(!coop::has_budget_remaining());

                while let Some(_item) = rx.recv().await {}
                done_a.store(true, Ordering::SeqCst);
            });
            let b = tokio::spawn(async move {
                if !done_b.load(Ordering::SeqCst) {
                    flag.store(true, Ordering::SeqCst);
                }
                // Clear signal once B has run so A finishes promptly.
                sig_for_b.clear();
            });
            a.await.unwrap();
            b.await.unwrap();
        });

        assert!(
            b_ran_set.load(Ordering::SeqCst),
            "raised signal gate must yield task A to sibling B (is_mt={is_mt})"
        );
        #[cfg(target_has_atomic = "64")]
        assert!(
            metrics.worker_soft_preempt_count(0) > 0,
            "custom Gate yield must increment worker_soft_preempt_count (is_mt={is_mt})"
        );
        drop(rt);
    }
}

#[test]
fn composable_controller_and_chained_gates() {
    static PRESSURE: Signal = Signal::new();
    PRESSURE.clear();

    // Chain `&'static Signal` and a stateful `Controller` gate via `.with_gate(...)`.
    let every_6_checks = Controller::new(
        SumMeter::new().with_sample(1_u32),
        Threshold::fixed(6, Action::Yield),
    );
    let cfg = PreemptionConfig::new(Soft)
        .with_gate(&PRESSURE)
        .with_gate(every_6_checks);

    let rt = Builder::new_current_thread()
        .enable_time()
        .preemption(cfg)
        .build()
        .unwrap();

    // 1. Stateful Controller forces alternation well below Tokio's 128 budget.
    let last_runner = Arc::new(AtomicUsize::new(0));
    let switches = Arc::new(AtomicUsize::new(0));
    rt.block_on(async {
        let spawn_task = |id: usize| {
            let last = Arc::clone(&last_runner);
            let sw = Arc::clone(&switches);
            tokio::spawn(async move {
                for _ in 0..24 {
                    let prev = last.swap(id, Ordering::SeqCst);
                    if prev != 0 && prev != id {
                        sw.fetch_add(1, Ordering::SeqCst);
                    }
                    coop::consume_budget().await;
                }
            })
        };
        let a = spawn_task(1);
        let b = spawn_task(2);
        a.await.unwrap();
        b.await.unwrap();
    });
    assert!(
        switches.load(Ordering::SeqCst) >= 4,
        "stateful Controller gate should force multiple yields within 24 checks, got {}",
        switches.load(Ordering::SeqCst)
    );

    // 2. When Controller trips mid-poll, `ActiveGate`'s per-poll latch keeps
    //    `coop::has_budget_remaining() == false` so `tokio::time::timeout_at`
    //    evaluates its elapsed deadline under `unconstrained` immediately.
    rt.block_on(async {
        tokio::spawn(async {
            // Drain to a fresh controller reset on poll boundary.
            for _ in 0..6 {
                coop::consume_budget().await;
            }
            let past_deadline = tokio::time::Instant::now();
            tokio::time::sleep(Duration::from_millis(5)).await;

            // Advance until the Controller triggers in the middle of this poll.
            let trip_controller = std::future::poll_fn(|cx| {
                for _ in 0..16 {
                    match coop::poll_proceed(cx) {
                        std::task::Poll::Ready(restore) => restore.made_progress(),
                        std::task::Poll::Pending => {
                            assert!(
                                !coop::has_budget_remaining(),
                                "latched Controller trigger must keep has_budget_remaining() false"
                            );
                            return std::task::Poll::<()>::Pending;
                        }
                    }
                }
                panic!("Controller gate should have tripped within 16 checks");
            });

            let timed = tokio::time::timeout_at(past_deadline, trip_controller);
            tokio::pin!(timed);
            let waker = std::task::Waker::noop();
            let mut cx = std::task::Context::from_waker(waker);
            assert!(
                matches!(timed.as_mut().poll(&mut cx), std::task::Poll::Ready(Err(_))),
                "elapsed timeout must fire immediately when stateful Controller gate trips mid-poll"
            );
        })
        .await
        .unwrap();
    });

    // 3. Raising `&PRESSURE` short-circuits ahead of Controller while still
    //    guaranteeing forward progress (no livelock on JoinHandle::poll).
    PRESSURE.request();
    rt.block_on(async {
        tokio::spawn(async {
            // First coop op proceeds, then `has_budget_remaining()` immediately
            // reports `&PRESSURE` read-only and the second coop check latches
            // the gate without waiting for Controller's 6 checks.
            assert!(coop::has_budget_remaining());
            coop::consume_budget().await;
            assert!(!coop::has_budget_remaining());
            let second = coop::consume_budget();
            tokio::pin!(second);
            let waker = std::task::Waker::noop();
            let mut cx = std::task::Context::from_waker(waker);
            assert!(second.as_mut().poll(&mut cx).is_pending());
            assert!(!coop::has_budget_remaining());
        })
        .await
        .unwrap();
    });
    PRESSURE.clear();
    drop(rt);

    // 4. Tuple gate `(&PRESSURE, controller)` works on `LocalRuntime` too.
    let local_rt = Builder::new_current_thread()
        .preemption(PreemptionConfig::new(Soft).with_gate((&PRESSURE, every_6_checks)))
        .build_local(LocalOptions::default())
        .unwrap();

    let local_interleaved = Rc::new(Cell::new(false));
    let local_a_done = Rc::new(Cell::new(false));
    local_rt.block_on(async {
        let done_a = Rc::clone(&local_a_done);
        let done_b = Rc::clone(&local_a_done);
        let flag = Rc::clone(&local_interleaved);
        let a = task::spawn_local(async move {
            for _ in 0..24 {
                coop::consume_budget().await;
            }
            done_a.set(true);
        });
        let b = task::spawn_local(async move {
            if !done_b.get() {
                flag.set(true);
            }
        });
        a.await.unwrap();
        b.await.unwrap();
    });
    assert!(
        local_interleaved.get(),
        "tuple gate should cooperatively preempt LocalRuntime tasks"
    );
}

#[test]
fn external_slot_registry_drives_soft_preemption_without_tokio_sysmon() {
    let registry = SlotRegistry::with_capacity(2);
    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(PreemptionConfig::new(Soft).with_registry(registry.clone()))
        .build()
        .unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let stop_mon = Arc::clone(&stop);
    let mon_registry = registry.clone();
    let monitor_thread = std::thread::spawn(move || {
        let mut monitor = Monitor::dynamic(
            SumMeter::<Duration>::new(),
            once(
                Threshold::fixed(Duration::from_millis(4), Action::Yield),
                deliver(Soft),
            ),
        );
        let mut deliveries = 0usize;
        let mut last = Instant::now();
        while !stop_mon.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
            let now = Instant::now();
            let dt = now.saturating_duration_since(last);
            last = now;
            deliveries += monitor.tick(&mon_registry, dt, ());
        }
        deliveries
    });

    let b_ran_before_a = Arc::new(AtomicBool::new(false));
    let a_done = Arc::new(AtomicBool::new(false));
    rt.block_on(async {
        let done_a = Arc::clone(&a_done);
        let done_b = Arc::clone(&a_done);
        let flag = Arc::clone(&b_ran_before_a);
        let a = tokio::spawn(async move {
            for _ in 0..30 {
                spin_for(Duration::from_millis(2));
                coop::consume_budget().await;
            }
            done_a.store(true, Ordering::SeqCst);
        });
        let b = tokio::spawn(async move {
            if !done_b.load(Ordering::SeqCst) {
                flag.store(true, Ordering::SeqCst);
            }
        });
        a.await.unwrap();
        b.await.unwrap();
    });

    stop.store(true, Ordering::Release);
    let deliveries = monitor_thread.join().unwrap();
    drop(rt);

    assert!(
        b_ran_before_a.load(Ordering::SeqCst),
        "external SlotRegistry monitor should cooperatively preempt worker without Tokio Sysmon"
    );
    assert!(deliveries >= 1);
}

#[test]
fn gate_has_budget_remaining_is_read_only_and_timeout_fires_fairly() {
    #[derive(Clone)]
    struct CountingGate<G> {
        inner: G,
        calls: Arc<AtomicUsize>,
    }

    impl<G: Gate> Gate for CountingGate<G> {
        fn is_signaled(&self) -> bool {
            self.inner.is_signaled()
        }

        fn on_progress(&mut self) {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.inner.on_progress();
        }

        fn reset(&mut self) {
            self.inner.reset();
        }
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let gate = CountingGate {
        inner: Controller::new(
            SumMeter::new().with_sample(1_u32),
            Threshold::fixed(3, Action::Yield),
        ),
        calls: Arc::clone(&calls),
    };

    let rt = Builder::new_current_thread()
        .enable_time()
        .preemption(PreemptionConfig::new(Soft).with_gate(gate))
        .build()
        .unwrap();

    rt.block_on(async {
        let calls = Arc::clone(&calls);
        tokio::spawn(async move {
            // 1. `has_budget_remaining()` must be strictly read-only even after
            //    committed coop progress: it must NOT advance `Gate::on_progress`.
            coop::consume_budget().await;
            assert_eq!(calls.load(Ordering::SeqCst), 1);
            for _ in 0..10 {
                assert!(coop::has_budget_remaining());
            }
            assert_eq!(
                calls.load(Ordering::SeqCst),
                1,
                "has_budget_remaining() must never step a stateful Gate"
            );

            // 2. When an inner future inside `timeout_at` triggers the stateful
            //    `Controller(3)` gate and yields `Pending`, `Timeout::poll`
            //    observes `!has_budget_remaining()` via the latched `PollGate`
            //    and fires an already-elapsed deadline on the same poll.
            let past_deadline = tokio::time::Instant::now();
            tokio::time::sleep(Duration::from_millis(5)).await;
            let loop_until_gate = async {
                for _ in 0..10 {
                    coop::consume_budget().await;
                }
            };
            let timed = tokio::time::timeout_at(past_deadline, loop_until_gate);
            tokio::pin!(timed);
            let waker = std::task::Waker::noop();
            let mut cx = std::task::Context::from_waker(waker);
            assert!(
                matches!(timed.as_mut().poll(&mut cx), std::task::Poll::Ready(Err(_))),
                "elapsed timeout must fire on the same poll when inner future trips runtime Gate"
            );
        })
        .await
        .unwrap();
    });
}

#[test]
fn cooperative_wrapper_makes_progress_under_sticky_signal_gate() {
    for is_mt in [false, true] {
        let sig = Arc::new(Signal::new());
        sig.request();

        let cfg = PreemptionConfig::new(Soft).with_gate(Arc::clone(&sig));
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .enable_time()
                .preemption(cfg)
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .enable_time()
                .preemption(cfg)
                .build()
                .unwrap()
        };

        let received = rt.block_on(async {
            let (tx, mut rx) = mpsc::unbounded_channel();
            tx.send(42usize).unwrap();
            tx.send(43usize).unwrap();

            tokio::time::timeout(Duration::from_secs(2), async {
                let a = tokio::task::coop::cooperative(rx.recv()).await;
                let b = tokio::task::coop::cooperative(rx.recv()).await;
                (a, b)
            })
            .await
            .expect("coop::cooperative(rx.recv()) must not livelock under a sticky Signal gate")
        });

        assert_eq!(received, (Some(42), Some(43)));
    }
}

#[test]
fn multi_thread_lifo_handoff_respects_sticky_signal_gate() {
    let sig = Arc::new(Signal::new());
    sig.request();

    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .enable_time()
        .preemption(PreemptionConfig::new(Soft).with_gate(Arc::clone(&sig)))
        .build()
        .unwrap();

    rt.block_on(async {
        let (tx, rx) = tokio::sync::oneshot::channel::<usize>();
        let (mpsc_tx, mut mpsc_rx) = mpsc::unbounded_channel::<usize>();
        mpsc_tx.send(77).unwrap();

        // Task B awaits `rx`, then runs a `coop::cooperative` receive.
        let b = tokio::spawn(async move {
            let v = rx.await.unwrap();
            let got = tokio::task::coop::cooperative(mpsc_rx.recv()).await;
            (v, got)
        });

        // Let B park on `rx`.
        tokio::time::sleep(Duration::from_millis(5)).await;

        // Task A commits 1 coop unit, wakes B into the LIFO slot, and finishes.
        // Task C is queued alongside; neither B nor C may livelock or be polled
        // with a stale `made_progress` flag from A.
        let a = tokio::spawn(async move {
            coop::consume_budget().await;
            let _ = tx.send(99);
        });
        let c = tokio::spawn(async move {
            coop::consume_budget().await;
            123usize
        });

        let ((), res_b, res_c) = tokio::time::timeout(Duration::from_secs(2), async {
            (a.await.unwrap(), b.await.unwrap(), c.await.unwrap())
        })
        .await
        .expect("LIFO handoff under sticky Signal gate must complete promptly");
        assert_eq!(res_b, (99, Some(77)));
        assert_eq!(res_c, 123);
    });
}

#[test]
fn coop_budget_exhaustion_does_not_step_gate_or_inflate_soft_preempt_count() {
    #[derive(Clone)]
    struct CountingGate {
        calls: Arc<AtomicUsize>,
        resets: Arc<AtomicUsize>,
        trigger_at: usize,
    }

    impl Gate for CountingGate {
        fn is_signaled(&self) -> bool {
            self.calls.load(Ordering::SeqCst) >= self.trigger_at
        }

        fn on_progress(&mut self) {
            self.calls.fetch_add(1, Ordering::SeqCst);
        }

        fn reset(&mut self) {
            self.resets.fetch_add(1, Ordering::SeqCst);
            self.calls.store(0, Ordering::SeqCst);
        }
    }

    for is_mt in [false, true] {
        let calls = Arc::new(AtomicUsize::new(0));
        let resets = Arc::new(AtomicUsize::new(0));
        let gate = CountingGate {
            calls: Arc::clone(&calls),
            resets: Arc::clone(&resets),
            // Reaches 128 only after the 128th completed progress unit; would
            // trigger and inflate soft_preempt_count if the 129th (budget == 0)
            // check mistakenly queried the gate before checking budget exhaustion.
            trigger_at: 128,
        };
        let cfg = PreemptionConfig::new(Soft).with_gate(gate);
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .preemption(cfg)
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .preemption(cfg)
                .build()
                .unwrap()
        };

        let metrics = rt.metrics();
        let calls_in_task = Arc::clone(&calls);
        let calls_after_extra = rt.block_on(async {
            tokio::spawn(async move {
                // Consume all 128 cooperative budget units in one poll, then
                // probe one more `consume_budget()` (which hits budget == 0).
                for _ in 0..128 {
                    let fut = coop::consume_budget();
                    tokio::pin!(fut);
                    let waker = std::task::Waker::noop();
                    let mut cx = std::task::Context::from_waker(waker);
                    assert!(fut.as_mut().poll(&mut cx).is_ready());
                }
                let extra = coop::consume_budget();
                tokio::pin!(extra);
                let waker = std::task::Waker::noop();
                let mut cx = std::task::Context::from_waker(waker);
                assert!(extra.as_mut().poll(&mut cx).is_pending());
                calls_in_task.load(Ordering::SeqCst)
            })
            .await
            .unwrap()
        });

        assert_eq!(
            calls_after_extra, 128,
            "129th poll_proceed at budget == 0 must not step or reset Gate (is_mt={is_mt})"
        );
        assert_eq!(
            resets.load(Ordering::SeqCst),
            0,
            "129th poll_proceed at budget == 0 must not trigger Gate::reset (is_mt={is_mt})"
        );
        #[cfg(target_has_atomic = "64")]
        assert_eq!(
            metrics.worker_soft_preempt_count(0),
            0,
            "plain 128-unit coop exhaustion must not inflate worker_soft_preempt_count (is_mt={is_mt})"
        );
    }
}

#[test]
fn soft_sysmon_preemption_polls_driver_without_waiting_event_interval() {
    // Huge `event_interval` (1000 ticks * 4ms = ~4s if driver polling waited
    // for periodic maintenance) with 8 continuously busy cooperative tasks so
    // the local run queue never empties.
    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .enable_time()
        .event_interval(1000)
        .preemption(soft_cfg(4))
        .build()
        .unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let elapsed = rt.block_on(async {
        let mut bg = Vec::new();
        for _ in 0..8 {
            let stop = Arc::clone(&stop);
            bg.push(tokio::spawn(async move {
                while !stop.load(Ordering::Relaxed) {
                    spin_for(Duration::from_millis(2));
                    coop::consume_budget().await;
                }
            }));
        }

        let start = Instant::now();
        tokio::time::sleep(Duration::from_millis(15)).await;
        let elapsed = start.elapsed();

        stop.store(true, Ordering::Relaxed);
        for h in bg {
            h.await.unwrap();
        }
        elapsed
    });

    assert!(
        elapsed < Duration::from_millis(500),
        "15ms timer under Soft preemption should not wait event_interval(1000), took {elapsed:?}"
    );
}

fn with_poll_demotion(cfg: PreemptionConfig, polls: usize) -> PreemptionConfig {
    cfg.with_demotion(Controller::new(
        SumMeter::new().with_sample(1_usize),
        Threshold::fixed(polls, Action::Yield),
    ))
}

#[test]
fn soft_demotion_prioritizes_ready_tasks_over_demoted_hogs_multi_thread() {
    let sig = Arc::new(Signal::new());
    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(with_poll_demotion(
            PreemptionConfig::new(Soft).with_gate(Arc::clone(&sig)),
            32,
        ))
        .build()
        .unwrap();

    let order = Arc::new(std::sync::Mutex::new(Vec::<&'static str>::new()));

    rt.block_on(async {
        let (start_chain_tx, start_chain_rx) = tokio::sync::oneshot::channel::<()>();

        // Spawn a chain of 6 short ready tasks linked by oneshots. Without a
        // demoted queue, `short_2..short_6` would land behind the
        // soft-yielded hogs in the FIFO queue.
        let mut prev_rx = start_chain_rx;
        let mut chain_handles = Vec::new();
        for label in ["s1", "s2", "s3", "s4", "s5", "s6"] {
            let (next_tx, next_rx) = tokio::sync::oneshot::channel::<()>();
            let order = Arc::clone(&order);
            let rx = prev_rx;
            chain_handles.push(tokio::spawn(async move {
                let _ = rx.await;
                order.lock().unwrap().push(label);
                let _ = next_tx.send(());
            }));
            prev_rx = next_rx;
        }

        // Let the chain tasks park on their oneshots before raising `sig`.
        for _ in 0..8 {
            task::yield_now().await;
        }

        sig.request();

        let order_h1 = Arc::clone(&order);
        let order_h2 = Arc::clone(&order);
        let sig_h2 = Arc::clone(&sig);
        let h1 = tokio::spawn(async move {
            order_h1.lock().unwrap().push("h1_start");
            // 1st coop unit commits progress; 2nd observes `sig` and soft-demotes `h1`.
            coop::consume_budget().await;
            coop::consume_budget().await;
            order_h1.lock().unwrap().push("h1_resume");
        });
        let h2 = tokio::spawn(async move {
            order_h2.lock().unwrap().push("h2_start");
            // Wake the ready chain, then soft-demote `h2` as well.
            let _ = start_chain_tx.send(());
            coop::consume_budget().await;
            coop::consume_budget().await;
            sig_h2.clear();
            order_h2.lock().unwrap().push("h2_resume");
        });

        // Wait for the chain tail, clearing `sig` once the chain finishes so
        // `h1`/`h2` complete cleanly.
        let _ = prev_rx.await;
        sig.clear();
        for h in chain_handles {
            h.await.unwrap();
        }
        h1.await.unwrap();
        h2.await.unwrap();
    });

    let events = order.lock().unwrap();
    let last_short = events.iter().position(|&e| e == "s6").expect("s6 must run");
    let h1_resume = events
        .iter()
        .position(|&e| e == "h1_resume")
        .expect("h1_resume must run");
    let h2_resume = events
        .iter()
        .position(|&e| e == "h2_resume")
        .expect("h2_resume must run");
    assert!(
        last_short < h1_resume && last_short < h2_resume,
        "all ready chain tasks must finish before demoted hogs resume; order={events:?}"
    );
}

#[test]
fn soft_demotion_prioritizes_ready_tasks_and_respects_fairness_cap_current_thread() {
    // Part 1: ready wakeup chain runs completely ahead of soft-demoted tasks.
    let sig = Arc::new(Signal::new());
    let rt = Builder::new_current_thread()
        .preemption(with_poll_demotion(
            PreemptionConfig::new(Soft).with_gate(Arc::clone(&sig)),
            32,
        ))
        .build()
        .unwrap();

    let order = Arc::new(std::sync::Mutex::new(Vec::<&'static str>::new()));
    rt.block_on(async {
        let (start_chain_tx, start_chain_rx) = tokio::sync::oneshot::channel::<()>();
        let mut prev_rx = start_chain_rx;
        let mut chain_handles = Vec::new();
        for label in ["s1", "s2", "s3", "s4", "s5", "s6"] {
            let (next_tx, next_rx) = tokio::sync::oneshot::channel::<()>();
            let order = Arc::clone(&order);
            let rx = prev_rx;
            chain_handles.push(tokio::spawn(async move {
                let _ = rx.await;
                order.lock().unwrap().push(label);
                let _ = next_tx.send(());
            }));
            prev_rx = next_rx;
        }

        for _ in 0..8 {
            task::yield_now().await;
        }

        sig.request();
        let order_h1 = Arc::clone(&order);
        let order_h2 = Arc::clone(&order);
        let h1 = tokio::spawn(async move {
            order_h1.lock().unwrap().push("h1_start");
            coop::consume_budget().await;
            coop::consume_budget().await;
            order_h1.lock().unwrap().push("h1_resume");
        });
        let h2 = tokio::spawn(async move {
            order_h2.lock().unwrap().push("h2_start");
            let _ = start_chain_tx.send(());
            coop::consume_budget().await;
            coop::consume_budget().await;
            order_h2.lock().unwrap().push("h2_resume");
        });

        let _ = prev_rx.await;
        sig.clear();
        for h in chain_handles {
            h.await.unwrap();
        }
        h1.await.unwrap();
        h2.await.unwrap();
    });

    {
        let events = order.lock().unwrap();
        let last_short = events.iter().position(|&e| e == "s6").unwrap();
        let h1_resume = events.iter().position(|&e| e == "h1_resume").unwrap();
        let h2_resume = events.iter().position(|&e| e == "h2_resume").unwrap();
        assert!(
            last_short < h1_resume && last_short < h2_resume,
            "current_thread ready chain must beat demoted hogs; order={events:?}"
        );
    }

    // Part 2: a 2-poll demotion controller guarantees demoted spawned tasks AND
    // a demoted `block_on` root future are never starved by continuous ready
    // wakeups.
    let sig2 = Arc::new(Signal::new());
    let rt2 = Builder::new_current_thread()
        .preemption(with_poll_demotion(
            PreemptionConfig::new(Soft).with_gate(Arc::clone(&sig2)),
            2,
        ))
        .build()
        .unwrap();

    let hog_resumed = Arc::new(AtomicBool::new(false));
    let root_resumed = Arc::new(AtomicBool::new(false));
    let ping_turns = Arc::new(AtomicUsize::new(0));

    let hog_resumed_out = Arc::clone(&hog_resumed);
    let root_resumed_out = Arc::clone(&root_resumed);
    let ping_turns_out = Arc::clone(&ping_turns);

    rt2.block_on(async move {
        let (tx_a, mut rx_a) = mpsc::unbounded_channel::<()>();
        let (tx_b, mut rx_b) = mpsc::unbounded_channel::<()>();

        let hog_flag = Arc::clone(&hog_resumed);
        let root_flag = Arc::clone(&root_resumed);
        let turns_a = Arc::clone(&ping_turns);
        let sig_a = Arc::clone(&sig2);

        let p1 = tokio::spawn(async move {
            while rx_a.recv().await.is_some() {
                sig_a.clear();
                let n = turns_a.fetch_add(1, Ordering::SeqCst) + 1;
                if (hog_flag.load(Ordering::SeqCst) && root_flag.load(Ordering::SeqCst)) || n >= 100
                {
                    break;
                }
                let _ = tx_b.send(());
            }
        });
        let tx_a_p2 = tx_a.clone();
        let p2 = tokio::spawn(async move {
            while rx_b.recv().await.is_some() {
                let _ = tx_a_p2.send(());
            }
        });

        // Park p1/p2 on their channels.
        for _ in 0..4 {
            task::yield_now().await;
        }

        let hog_flag_h = Arc::clone(&hog_resumed);
        let hog = tokio::spawn(async move {
            coop::consume_budget().await;
            coop::consume_budget().await;
            hog_flag_h.store(true, Ordering::SeqCst);
        });

        // Raise signal so both the root future and `hog` soft-demote while
        // `p1` <-> `p2` continuously generate ready work.
        sig2.request();
        let _ = tx_a.send(());
        coop::consume_budget().await;
        coop::consume_budget().await;
        root_resumed.store(true, Ordering::SeqCst);

        hog.await.unwrap();
        p1.await.unwrap();
        p2.await.unwrap();
    });

    assert!(hog_resumed_out.load(Ordering::SeqCst));
    assert!(root_resumed_out.load(Ordering::SeqCst));
    let turns = ping_turns_out.load(Ordering::SeqCst);
    assert!(
        turns < 30,
        "2-poll demotion controller should resume demoted hog & root promptly, took {turns} turns"
    );
}

#[test]
fn soft_demotion_fairness_cap_prevents_starvation_multi_thread() {
    let sig = Arc::new(Signal::new());
    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(with_poll_demotion(
            PreemptionConfig::new(Soft).with_gate(Arc::clone(&sig)),
            2,
        ))
        .build()
        .unwrap();

    let hog_resumed = Arc::new(AtomicBool::new(false));
    let turns = Arc::new(AtomicUsize::new(0));

    let hog_resumed_out = Arc::clone(&hog_resumed);
    let turns_out = Arc::clone(&turns);

    rt.block_on(async move {
        let (tx_a, mut rx_a) = mpsc::unbounded_channel::<()>();
        let (tx_b, mut rx_b) = mpsc::unbounded_channel::<()>();

        let hog_flag = Arc::clone(&hog_resumed);
        let turns_a = Arc::clone(&turns);
        let sig_a = Arc::clone(&sig);
        let p1 = tokio::spawn(async move {
            while rx_a.recv().await.is_some() {
                sig_a.clear();
                let n = turns_a.fetch_add(1, Ordering::SeqCst) + 1;
                if hog_flag.load(Ordering::SeqCst) || n >= 100 {
                    break;
                }
                let _ = tx_b.send(());
            }
        });
        let tx_a_p2 = tx_a.clone();
        let p2 = tokio::spawn(async move {
            while rx_b.recv().await.is_some() {
                let _ = tx_a_p2.send(());
            }
        });

        for _ in 0..4 {
            task::yield_now().await;
        }

        sig.request();
        let hog_flag_h = Arc::clone(&hog_resumed);
        let hog = tokio::spawn(async move {
            let _ = tx_a.send(());
            coop::consume_budget().await;
            coop::consume_budget().await;
            hog_flag_h.store(true, Ordering::SeqCst);
        });

        hog.await.unwrap();
        p1.await.unwrap();
        p2.await.unwrap();
    });

    assert!(
        hog_resumed_out.load(Ordering::SeqCst),
        "demoted hog must resume under continuous ready load"
    );
    let t = turns_out.load(Ordering::SeqCst);
    assert!(
        t < 30,
        "2-poll demotion controller must bound ready streak before resuming demoted task, got {t}"
    );
}

#[test]
fn soft_demotion_tasks_are_stealable_by_idle_workers() {
    let sig = Arc::new(Signal::new());
    let rt = Builder::new_multi_thread()
        .worker_threads(2)
        .preemption(PreemptionConfig::new(Soft).with_gate(Arc::clone(&sig)))
        .build()
        .unwrap();

    #[cfg(target_has_atomic = "64")]
    let metrics = rt.metrics();

    let both_concurrent = Arc::new(AtomicBool::new(false));
    let both_concurrent_out = Arc::clone(&both_concurrent);

    rt.block_on(async move {
        sig.request();
        let active_after_demote = Arc::new(AtomicUsize::new(0));
        let demoted_both = Arc::new(AtomicUsize::new(0));

        let spawn_demoted = || {
            let active = Arc::clone(&active_after_demote);
            let demoted_both = Arc::clone(&demoted_both);
            let concurrent = Arc::clone(&both_concurrent);
            let sig = Arc::clone(&sig);
            tokio::spawn(async move {
                // Soft-demote into the shared `demoted` queue; only clear `sig`
                // once both tasks have recorded their soft preemption.
                coop::consume_budget().await;
                coop::consume_budget().await;
                if demoted_both.fetch_add(1, Ordering::SeqCst) + 1 >= 2 {
                    sig.clear();
                }

                // Both tasks must be picked up and run concurrently across the
                // 2 workers (proving demoted tasks remain stealable).
                active.fetch_add(1, Ordering::SeqCst);
                let deadline = Instant::now() + Duration::from_secs(2);
                while Instant::now() < deadline {
                    if active.load(Ordering::SeqCst) >= 2 {
                        concurrent.store(true, Ordering::SeqCst);
                        return;
                    }
                    std::thread::yield_now();
                }
            })
        };

        let t1 = spawn_demoted();
        let t2 = spawn_demoted();
        t1.await.unwrap();
        t2.await.unwrap();
    });

    assert!(
        both_concurrent_out.load(Ordering::SeqCst),
        "soft-demoted tasks must remain stealable and run concurrently on idle workers"
    );
    #[cfg(target_has_atomic = "64")]
    assert!(
        metrics.worker_soft_preempt_count(0) + metrics.worker_soft_preempt_count(1) >= 2,
        "both tasks should have recorded soft preemptions"
    );
}

#[test]
fn soft_demotion_drains_cleanly_on_shutdown() {
    struct DropGuard(Arc<AtomicUsize>);
    impl Drop for DropGuard {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    for is_mt in [false, true] {
        let (done_tx, done_rx) = std::sync::mpsc::channel();

        let handle = std::thread::spawn(move || {
            let sig = Arc::new(Signal::new());
            sig.request();
            let cfg = PreemptionConfig::new(Soft).with_gate(Arc::clone(&sig));
            let rt = if is_mt {
                Builder::new_multi_thread()
                    .worker_threads(1)
                    .preemption(cfg)
                    .build()
                    .unwrap()
            } else {
                Builder::new_current_thread()
                    .preemption(cfg)
                    .build()
                    .unwrap()
            };

            let drops = Arc::new(AtomicUsize::new(0));
            let demoted_count = Arc::new(AtomicUsize::new(0));

            for _ in 0..4 {
                let guard = DropGuard(Arc::clone(&drops));
                let demoted_count = Arc::clone(&demoted_count);
                rt.spawn(async move {
                    let _guard = guard;
                    // First pass enters `demoted`; loop indefinitely so tasks
                    // remain live in `demoted` / run queue until runtime drop.
                    let mut counted = false;
                    loop {
                        coop::consume_budget().await;
                        if !counted {
                            counted = true;
                            demoted_count.fetch_add(1, Ordering::SeqCst);
                        }
                        coop::consume_budget().await;
                    }
                });
            }

            if is_mt {
                let start = Instant::now();
                while demoted_count.load(Ordering::SeqCst) < 4 {
                    assert!(start.elapsed() < Duration::from_secs(2));
                    std::thread::yield_now();
                }
            } else {
                // Drive the current_thread runtime briefly so all 4 tasks hit
                // `demoted`, then return from `block_on` while they sit queued.
                rt.block_on(async {
                    for _ in 0..4 {
                        task::yield_now().await;
                    }
                });
            }

            drop(rt);
            let _ = done_tx.send(drops.load(Ordering::SeqCst));
        });

        let dropped = done_rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or_else(|_| panic!("runtime drop hung with demoted tasks (is_mt={is_mt})"));
        assert_eq!(
            dropped, 4,
            "all soft-demoted tasks must be drained and dropped on shutdown (is_mt={is_mt})"
        );
        handle.join().unwrap();
    }
}

#[test]
fn soft_default_time_share_demotion_drains_many_short_tasks_ahead_of_hog() {
    // Default demotion controller (self-calibrating 1:1 time share, no
    // `.with_demotion(...)` call): once a CPU hog is soft-preempted after an
    // ~8ms slice, a chain of 64 tiny ready tasks (well above the old 32-poll
    // cap) completes before the demoted hog resumes.
    for is_mt in [false, true] {
        let cfg = soft_cfg(6);
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .preemption(cfg)
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .preemption(cfg)
                .build()
                .unwrap()
        };

        let short_completed = Arc::new(AtomicUsize::new(0));
        let short_before_hog_resume = Arc::new(AtomicUsize::new(0));

        let short_before_out = Arc::clone(&short_before_hog_resume);
        rt.block_on(async move {
            let (start_tx, start_rx) = tokio::sync::oneshot::channel::<()>();
            let mut prev_rx = start_rx;
            let mut handles = Vec::new();
            for _ in 0..64 {
                let (next_tx, next_rx) = tokio::sync::oneshot::channel::<()>();
                let done = Arc::clone(&short_completed);
                let rx = prev_rx;
                handles.push(tokio::spawn(async move {
                    let _ = rx.await;
                    done.fetch_add(1, Ordering::SeqCst);
                    let _ = next_tx.send(());
                }));
                prev_rx = next_rx;
            }

            // Park all 64 chain tasks on their oneshots.
            for _ in 0..8 {
                task::yield_now().await;
            }

            let done_for_hog = Arc::clone(&short_completed);
            let before_for_hog = Arc::clone(&short_before_hog_resume);
            let hog = tokio::spawn(async move {
                // Wake the first task of the 64-task ready chain so work-aware
                // Sysmon sees pending work, then spin until Sysmon signals soft
                // preemption (~6-8ms) and soft-demote.
                let _ = start_tx.send(());
                let start = Instant::now();
                while !CurrentSlot.is_requested() && start.elapsed() < Duration::from_secs(2) {
                    spin_for(Duration::from_millis(1));
                }
                assert!(
                    CurrentSlot.is_requested(),
                    "expected Sysmon soft preemption"
                );
                CurrentSlot.checkpoint().await;
                before_for_hog.store(done_for_hog.load(Ordering::SeqCst), Ordering::SeqCst);
            });

            let _ = prev_rx.await;
            for h in handles {
                h.await.unwrap();
            }
            hog.await.unwrap();
        });

        assert_eq!(
            short_before_out.load(Ordering::SeqCst),
            64,
            "default 1:1 time-share demotion should drain all 64 tiny ready tasks before resuming ~6ms hog (is_mt={is_mt})"
        );
    }
}

#[test]
fn soft_demotion_composable_or_controller_and_context() {
    let saw_context = Arc::new(AtomicBool::new(false));
    let saw_ctx_probe = Arc::clone(&saw_context);

    let by_time = Controller::new(
        SumMeter::new().map_sample(ReadyPollSample::elapsed),
        Threshold::fixed(Duration::from_secs(10), Action::Yield),
    );
    let by_polls = Controller::new(
        SumMeter::new().with_sample(1_usize),
        Threshold::fixed(3, Action::Yield),
    )
    .when(move |ctx: &DemotionContext| {
        if ctx.has_preempted() && ctx.demoted() >= 1 && ctx.total() >= 1 {
            saw_ctx_probe.store(true, Ordering::SeqCst);
        }
        true
    });

    let sig = Arc::new(Signal::new());
    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(
            PreemptionConfig::new(Soft)
                .with_gate(Arc::clone(&sig))
                .with_demotion(by_time.or(by_polls)),
        )
        .build()
        .unwrap();

    let hog_resumed = Arc::new(AtomicBool::new(false));
    let turns = Arc::new(AtomicUsize::new(0));
    let hog_resumed_out = Arc::clone(&hog_resumed);
    let turns_out = Arc::clone(&turns);

    rt.block_on(async move {
        let (tx_a, mut rx_a) = mpsc::unbounded_channel::<()>();
        let (tx_b, mut rx_b) = mpsc::unbounded_channel::<()>();

        let hog_flag = Arc::clone(&hog_resumed);
        let turns_a = Arc::clone(&turns);
        let sig_a = Arc::clone(&sig);
        let p1 = tokio::spawn(async move {
            while rx_a.recv().await.is_some() {
                sig_a.clear();
                let n = turns_a.fetch_add(1, Ordering::SeqCst) + 1;
                if hog_flag.load(Ordering::SeqCst) || n >= 100 {
                    break;
                }
                let _ = tx_b.send(());
            }
        });
        let tx_a_p2 = tx_a.clone();
        let p2 = tokio::spawn(async move {
            while rx_b.recv().await.is_some() {
                let _ = tx_a_p2.send(());
            }
        });

        for _ in 0..4 {
            task::yield_now().await;
        }

        sig.request();
        let hog_flag_h = Arc::clone(&hog_resumed);
        let hog = tokio::spawn(async move {
            let _ = tx_a.send(());
            coop::consume_budget().await;
            coop::consume_budget().await;
            hog_flag_h.store(true, Ordering::SeqCst);
        });

        hog.await.unwrap();
        p1.await.unwrap();
        p2.await.unwrap();
    });

    assert!(hog_resumed_out.load(Ordering::SeqCst));
    assert!(
        saw_context.load(Ordering::SeqCst),
        "DemotionContext should expose waiting demoted tasks"
    );
    assert!(
        turns_out.load(Ordering::SeqCst) < 30,
        "composed `by_time.or(by_polls(3))` should force demoted hog promptly, got {} turns",
        turns_out.load(Ordering::SeqCst)
    );
}

#[test]
fn soft_demoted_queue_depth_metric_tracks_demoted_backlog() {
    for is_mt in [false, true] {
        let sig = Arc::new(Signal::new());
        let cfg = with_poll_demotion(PreemptionConfig::new(Soft).with_gate(Arc::clone(&sig)), 8);
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .preemption(cfg)
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .preemption(cfg)
                .build()
                .unwrap()
        };
        let metrics = rt.metrics();
        assert_eq!(metrics.demoted_queue_depth(), 0);
        #[cfg(feature = "preempt-hard")]
        assert_eq!(metrics.worker_suspended_queue_depth(0), 0);

        let observed_demoted = Arc::new(AtomicUsize::new(0));
        let observed_clone = Arc::clone(&observed_demoted);
        let metrics_clone = metrics.clone();

        rt.block_on(async move {
            let (tx, rx) = tokio::sync::oneshot::channel::<()>();
            let sig_obs = Arc::clone(&sig);
            let observer = tokio::spawn(async move {
                let _ = rx.await;
                sig_obs.clear();
                let depth = metrics_clone.demoted_queue_depth();
                observed_clone.store(depth, Ordering::SeqCst);
            });

            // Let observer park on `rx` before raising `sig`.
            for _ in 0..4 {
                task::yield_now().await;
            }

            sig.request();
            let hog = tokio::spawn(async move {
                let _ = tx.send(());
                coop::consume_budget().await;
                coop::consume_budget().await;
            });

            observer.await.unwrap();
            hog.await.unwrap();
        });

        assert!(
            observed_demoted.load(Ordering::SeqCst) >= 1,
            "expected non-zero demoted_queue_depth while hog was demoted (is_mt={is_mt})"
        );
        assert_eq!(metrics.demoted_queue_depth(), 0);
        #[cfg(feature = "preempt-hard")]
        assert_eq!(metrics.worker_suspended_queue_depth(0), 0);
    }

    // Plain runtime without preemption always reports 0.
    let plain_rt = Builder::new_current_thread().build().unwrap();
    assert_eq!(plain_rt.metrics().demoted_queue_depth(), 0);
    #[cfg(feature = "preempt-hard")]
    assert_eq!(plain_rt.metrics().worker_suspended_queue_depth(0), 0);
}

#[test]
fn exempt_does_not_step_or_latch_stateful_gate() {
    let sig = Arc::new(Signal::new());
    let rt = Builder::new_current_thread()
        .preemption(PreemptionConfig::new(Soft).with_gate(Arc::clone(&sig)))
        .build()
        .unwrap();

    rt.block_on(async move {
        let sig_task = Arc::clone(&sig);
        tokio::spawn(async move {
            // Establish committed cooperative progress so `PollGate`'s
            // `after_progress` path is active.
            coop::consume_budget().await;

            // Raise the gate while exempt, run a cooperative checkpoint inside
            // the exempt region, then clear the gate before exiting exemption.
            // `PollGate` must NOT have been latched while exempt.
            tokio::runtime::preempt::exempt(|| {
                sig_task.request();
                assert!(coop::has_budget_remaining());
                let waker = std::task::Waker::noop();
                let mut cx = std::task::Context::from_waker(waker);
                let mut fut = std::pin::pin!(coop::consume_budget());
                assert!(fut.as_mut().poll(&mut cx).is_ready());
                sig_task.clear();
            });

            assert!(
                coop::has_budget_remaining(),
                "exempt region must not latch PollGate"
            );
        })
        .await
        .unwrap();
    });
}

#[test]
fn accounting_clock_is_accessible_without_preempt_fair() {
    let cfg = PreemptionConfig::soft(Duration::from_millis(5))
        .with_accounting_clock(tokio::runtime::preempt::AccountingClock::ThreadCpu);
    let rt = Builder::new_current_thread()
        .preemption(cfg)
        .build()
        .unwrap();
    assert_eq!(rt.block_on(async { 42 }), 42);
}

#[test]
fn block_in_place_clears_stale_lifo_hint_on_handoff() {
    let registry = SlotRegistry::with_capacity(4);
    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(PreemptionConfig::new(Soft).with_registry(registry))
        .build()
        .unwrap();

    rt.block_on(async {
        tokio::spawn(async {
            let (tx, rx) = std::sync::mpsc::channel();
            let sibling = tokio::spawn(async move {
                let _ = tx.send(());
            });

            let hint_before = tokio::runtime::preempt::slot::with_current(|slot| {
                slot.expect("active worker slot").hint()
            });
            assert_ne!(
                hint_before, 0,
                "spawning sibling should populate LIFO hint bit before block_in_place"
            );

            let (hint_in_bip, hint_after_sibling) = task::block_in_place(|| {
                let immediately = tokio::runtime::preempt::slot::with_current(|slot| {
                    slot.expect("active worker slot").hint()
                });
                rx.recv_timeout(Duration::from_secs(2))
                    .expect("replacement worker should run LIFO sibling");
                let after = tokio::runtime::preempt::slot::with_current(|slot| {
                    slot.expect("active worker slot").hint()
                });
                (immediately, after)
            });

            assert_eq!(
                hint_in_bip, 0,
                "before_core_handoff must clear HINT_LIFO on exiting worker slot"
            );
            assert_eq!(
                hint_after_sibling, 0,
                "HINT_LIFO must stay clear after replacement worker drains LIFO slot"
            );
            sibling.await.unwrap();
        })
        .await
        .unwrap();
    });
}

#[test]
fn soft_preempted_yield_now_routes_to_demoted_queue_and_respects_unconstrained() {
    for is_mt in [false, true] {
        // 1. Sysmon soft-preemption + `tokio::task::yield_now()` routes the
        // hog straight into the demoted queue so a chain of short ready tasks
        // drains before the hog resumes.
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .preemption(soft_cfg(4))
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .preemption(soft_cfg(4))
                .build()
                .unwrap()
        };

        let metrics = rt.metrics();
        let short_completed = Arc::new(AtomicUsize::new(0));
        let observed_demoted = Arc::new(AtomicUsize::new(0));
        let completed_before_hog = Arc::new(AtomicUsize::new(0));

        let done_out = Arc::clone(&completed_before_hog);
        let depth_out = Arc::clone(&observed_demoted);
        rt.block_on(async move {
            let (start_tx, start_rx) = tokio::sync::oneshot::channel::<()>();
            let mut prev_rx = start_rx;
            let mut handles = Vec::new();
            for idx in 0..32 {
                let (next_tx, next_rx) = tokio::sync::oneshot::channel::<()>();
                let done = Arc::clone(&short_completed);
                let depth_probe = Arc::clone(&observed_demoted);
                let m = metrics.clone();
                let rx = prev_rx;
                handles.push(tokio::spawn(async move {
                    let _ = rx.await;
                    if idx == 0 {
                        depth_probe.store(m.demoted_queue_depth(), Ordering::SeqCst);
                    }
                    done.fetch_add(1, Ordering::SeqCst);
                    let _ = next_tx.send(());
                }));
                prev_rx = next_rx;
            }

            for _ in 0..8 {
                task::yield_now().await;
            }

            let done_for_hog = Arc::clone(&short_completed);
            let before_for_hog = Arc::clone(&completed_before_hog);
            let hog = tokio::spawn(async move {
                let _ = start_tx.send(());
                let start = Instant::now();
                while !CurrentSlot.is_requested() && start.elapsed() < Duration::from_secs(2) {
                    spin_for(Duration::from_millis(1));
                }
                assert!(
                    CurrentSlot.is_requested(),
                    "expected Sysmon soft preemption before yield_now (is_mt={is_mt})"
                );
                task::yield_now().await;
                before_for_hog.store(done_for_hog.load(Ordering::SeqCst), Ordering::SeqCst);
            });

            let _ = prev_rx.await;
            for h in handles {
                h.await.unwrap();
            }
            hog.await.unwrap();
        });

        assert!(
            depth_out.load(Ordering::SeqCst) >= 1,
            "expected soft-preempted yield_now() to enqueue into demoted queue (is_mt={is_mt})"
        );
        assert_eq!(
            done_out.load(Ordering::SeqCst),
            32,
            "expected all 32 ready tasks to drain ahead of yield_now()-demoted hog (is_mt={is_mt})"
        );

        // 2. Custom `Gate` (`Signal`) + `yield_now()` (without calling
        // `coop::poll_proceed`) must latch and demote, while `unconstrained`
        // must bypass demotion.
        let sig = Arc::new(Signal::new());
        let gate_rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .preemption(with_poll_demotion(
                    PreemptionConfig::new(Soft).with_gate(Arc::clone(&sig)),
                    8,
                ))
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .preemption(with_poll_demotion(
                    PreemptionConfig::new(Soft).with_gate(Arc::clone(&sig)),
                    8,
                ))
                .build()
                .unwrap()
        };
        let gate_metrics = gate_rt.metrics();
        let gate_depth = Arc::new(AtomicUsize::new(0));
        let unconstrained_depth = Arc::new(AtomicUsize::new(usize::MAX));
        let gd_out = Arc::clone(&gate_depth);
        let ud_out = Arc::clone(&unconstrained_depth);

        gate_rt.block_on(async move {
            let (tx, rx) = tokio::sync::oneshot::channel::<()>();
            let m = gate_metrics.clone();
            let sig_obs = Arc::clone(&sig);
            let obs = tokio::spawn(async move {
                let _ = rx.await;
                sig_obs.clear();
                gate_depth.store(m.demoted_queue_depth(), Ordering::SeqCst);
            });
            for _ in 0..4 {
                task::yield_now().await;
            }
            sig.request();
            let hog = tokio::spawn(async move {
                let _ = tx.send(());
                task::yield_now().await;
            });
            obs.await.unwrap();
            hog.await.unwrap();

            // `unconstrained` must NOT route `yield_now()` into `demoted`.
            let (tx2, rx2) = tokio::sync::oneshot::channel::<()>();
            let m2 = gate_metrics.clone();
            let sig_obs2 = Arc::clone(&sig);
            let obs2 = tokio::spawn(async move {
                let _ = rx2.await;
                sig_obs2.clear();
                unconstrained_depth.store(m2.demoted_queue_depth(), Ordering::SeqCst);
            });
            for _ in 0..4 {
                task::yield_now().await;
            }
            sig.request();
            let unc = tokio::spawn(async move {
                let _ = tx2.send(());
                task::unconstrained(task::yield_now()).await;
            });
            obs2.await.unwrap();
            unc.await.unwrap();
        });

        assert!(
            gd_out.load(Ordering::SeqCst) >= 1,
            "expected custom Signal gate to latch and demote yield_now() (is_mt={is_mt})"
        );
        assert_eq!(
            ud_out.load(Ordering::SeqCst),
            0,
            "expected unconstrained yield_now() to bypass demotion (is_mt={is_mt})"
        );
    }
}

#[test]
fn soft_preempted_root_future_yield_now_demotes_on_current_thread() {
    let rt = Builder::new_current_thread()
        .preemption(soft_cfg(4))
        .build()
        .unwrap();

    let completed = Arc::new(AtomicUsize::new(0));
    let completed_before_root = rt.block_on(async {
        let (start_tx, start_rx) = tokio::sync::oneshot::channel::<()>();
        let mut prev_rx = start_rx;
        let mut handles = Vec::new();
        for _ in 0..16 {
            let (next_tx, next_rx) = tokio::sync::oneshot::channel::<()>();
            let done = Arc::clone(&completed);
            let rx = prev_rx;
            handles.push(tokio::spawn(async move {
                let _ = rx.await;
                done.fetch_add(1, Ordering::SeqCst);
                let _ = next_tx.send(());
            }));
            prev_rx = next_rx;
        }
        for _ in 0..6 {
            task::yield_now().await;
        }

        let _ = start_tx.send(());
        let start = Instant::now();
        while !CurrentSlot.is_requested() && start.elapsed() < Duration::from_secs(2) {
            spin_for(Duration::from_millis(1));
        }
        assert!(CurrentSlot.is_requested(), "expected root soft preemption");
        task::yield_now().await;

        let before = completed.load(Ordering::SeqCst);
        let _ = prev_rx.await;
        for h in handles {
            h.await.unwrap();
        }
        before
    });

    assert_eq!(
        completed_before_root, 16,
        "expected soft-preempted root yield_now() to demote root and drain all 16 ready tasks first"
    );
}
