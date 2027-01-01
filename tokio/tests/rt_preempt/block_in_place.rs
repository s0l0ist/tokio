use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc as std_mpsc, Arc};
use std::time::{Duration, Instant};

use tokio::runtime::{Builder, Handle};

use crate::{build_preempt_rt, spin_cpu};

#[test]
fn preempt_block_in_place_allows_nested_handle_block_on() {
    let rt = build_preempt_rt(2, Duration::from_millis(2), 16);
    let val = rt.block_on(async {
        tokio::spawn(async {
            tokio::task::block_in_place(|| Handle::current().block_on(async { 42_usize }))
        })
        .await
        .expect("block_in_place task completed")
    });
    assert_eq!(val, 42);
}

#[test]
fn preempt_worker_index_tracks_workers_and_clears_in_block_in_place() {
    let workers = 3;
    let rt = build_preempt_rt(workers, Duration::from_millis(2), workers * 8);

    rt.block_on(async {
        assert_eq!(
            tokio::runtime::worker_index(),
            None,
            "block_on thread is not a worker thread"
        );

        let mut handles = Vec::with_capacity(workers + 2);
        for _ in 0..(workers + 2) {
            handles.push(tokio::spawn(async move {
                let before = tokio::runtime::worker_index();
                assert!(
                    before.is_some_and(|idx| idx < workers),
                    "expected worker_index in 0..{workers}, got {before:?}"
                );

                // Spin long enough with competing tasks to trigger preemption
                // and verify `worker_index()` remains valid after resumption.
                let _ = black_box(spin_cpu(Duration::from_millis(20)));
                let after_spin = tokio::runtime::worker_index();
                assert!(
                    after_spin.is_some_and(|idx| idx < workers),
                    "expected valid worker_index after spin, got {after_spin:?}"
                );

                let (in_bip, in_nested_block_on) = tokio::task::block_in_place(|| {
                    let direct = tokio::runtime::worker_index();
                    let nested =
                        Handle::current().block_on(async { tokio::runtime::worker_index() });
                    (direct, nested)
                });
                assert_eq!(
                    in_bip, None,
                    "worker_index should be None inside block_in_place"
                );
                assert_eq!(
                    in_nested_block_on, None,
                    "worker_index should be None inside nested Handle::block_on"
                );

                let after_bip = tokio::runtime::worker_index();
                assert!(
                    after_bip.is_some_and(|idx| idx < workers),
                    "expected valid worker_index after block_in_place, got {after_bip:?}"
                );
            }));
        }
        for handle in handles {
            handle.await.expect("worker_index task completed");
        }
    });

    let stats = rt.preempt_stats().expect("preempt stats");
    assert!(
        stats.switches() > 0,
        "expected preemption during worker_index test, stats={stats:?}"
    );
}

#[test]
fn preempt_block_in_place_disallowed_in_local_set_and_nested_current_thread() {
    struct BlockInPlaceOnDrop;
    impl std::future::Future for BlockInPlaceOnDrop {
        type Output = ();
        fn poll(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<()> {
            std::task::Poll::Pending
        }
    }
    impl Drop for BlockInPlaceOnDrop {
        fn drop(&mut self) {
            tokio::task::block_in_place(|| {});
        }
    }

    // Use max_threads == worker_threads so `block_in_place` exercises the
    // pool-saturated fallback where `is_active_worker()` remains true.
    let rt = build_preempt_rt(2, Duration::from_millis(2), 2);

    // 1. Inside `LocalSet::drop` on a preemptive worker thread.
    let local_err = rt.block_on(async {
        tokio::spawn(async {
            let jh = {
                let local = tokio::task::LocalSet::new();
                local.spawn_local(BlockInPlaceOnDrop)
            };
            jh.await
        })
        .await
        .expect("outer spawn should not panic")
        .expect_err("block_in_place inside LocalSet must panic")
    });
    let local_panic = local_err.into_panic();
    let local_msg = local_panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| local_panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("");
    assert!(
        local_msg.contains("cannot call `block_in_place` from a `current_thread` runtime or from within a `LocalSet`"),
        "unexpected LocalSet panic message: {local_msg:?}"
    );

    // 2. Inside a nested `current_thread` runtime launched from a saturated
    //    `block_in_place` on a preemptive worker thread.
    let ct_err = rt.block_on(async {
        tokio::spawn(async {
            tokio::task::block_in_place(|| {
                let ct = Builder::new_current_thread().build().expect("ct rt");
                ct.block_on(async {
                    tokio::task::block_in_place(|| {});
                });
            });
        })
        .await
        .expect_err("block_in_place inside nested current_thread runtime must panic")
    });
    let ct_panic = ct_err.into_panic();
    let ct_msg = ct_panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| ct_panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("");
    assert!(
        ct_msg.contains("cannot call `block_in_place` from a `current_thread` runtime or from within a `LocalSet`"),
        "unexpected nested current_thread panic message: {ct_msg:?}"
    );
}

#[test]
fn preempt_block_in_place_on_single_worker_allows_nested_runtime_work() {
    let rt = build_preempt_rt(1, Duration::from_millis(2), 8);

    // 1. Nested `Handle::block_on` waiting on spawned tasks on the SAME
    //    1-worker runtime must complete promptly without deadlocking.
    let sum = rt.block_on(async {
        tokio::spawn(async {
            tokio::task::block_in_place(|| {
                Handle::current().block_on(async {
                    let mut handles = Vec::with_capacity(20);
                    for i in 1..=20_usize {
                        handles.push(tokio::spawn(async move {
                            let _ = black_box(spin_cpu(Duration::from_millis(1)));
                            i
                        }));
                    }
                    let mut total = 0_usize;
                    for h in handles {
                        total += h.await.expect("nested spawned task");
                    }
                    total
                })
            })
        })
        .await
        .expect("block_in_place task completed")
    });
    assert_eq!(sum, 210);

    // 2. Blocking in `block_in_place` inside a `FairGroup` must keep the single
    //    logical worker serving other tasks (including a task that unblocks the
    //    blocking thread and concurrent probes during a sleep).
    let group = rt.create_fair_group(300).expect("fair group");
    let (tx, rx) = std_mpsc::channel::<usize>();
    let probe_lat = rt.block_on(async {
        let sleeping_started = Arc::new(AtomicBool::new(false));
        let sleeping_started_task = Arc::clone(&sleeping_started);

        let blocked = group.spawn(async move {
            tokio::task::block_in_place(move || {
                sleeping_started_task.store(true, Ordering::Release);
                let v = rx
                    .recv_timeout(Duration::from_secs(2))
                    .expect("unblocked by runtime task");
                std::thread::sleep(Duration::from_millis(120));
                v
            })
        });

        while !sleeping_started.load(Ordering::Acquire) {
            tokio::task::yield_now().await;
        }

        // Send via a spawned task on the same 1-worker runtime.
        let sender = tokio::spawn(async move {
            tx.send(123).expect("send to block_in_place");
        });
        sender.await.expect("sender completed");

        // While `blocked` sleeps for 120ms inside `block_in_place`, another task
        // on the 1-worker runtime must still run promptly.
        let t0 = Instant::now();
        let lat = tokio::spawn(async move { t0.elapsed() })
            .await
            .expect("concurrent probe completed");
        let val = blocked.await.expect("grouped block_in_place completed");
        assert_eq!(val, 123);
        lat
    });
    assert!(
        probe_lat < Duration::from_millis(80),
        "single logical worker stalled during block_in_place sleep: {probe_lat:?}"
    );
}

#[test]
fn preempt_block_in_place_after_resume_releases_fair_session() {
    let rt = build_preempt_rt(1, Duration::from_millis(2), 16);
    let group_a = rt.create_fair_group(200).expect("group_a");
    let group_b = rt.create_fair_group(200).expect("group_b");

    // 1. Consecutive `block_in_place` calls in the same poll of a `FairGroup`
    //    task: the second call runs after `Step::Resume` (without an open
    //    `start_poll`), so handoff must still release `group_a`'s fair session
    //    cleanly.
    let (tx1, rx1) = std_mpsc::channel::<()>();
    let (tx2, rx2) = std_mpsc::channel::<()>();
    let in_second_bip = Arc::new(AtomicBool::new(false));
    let in_second_bip_task = Arc::clone(&in_second_bip);

    rt.block_on(async {
        let task = group_a.spawn(async move {
            tokio::task::block_in_place(move || {
                rx1.recv_timeout(Duration::from_secs(2))
                    .expect("first block_in_place unblocked");
            });
            // Now running after `Step::Resume` from the first `block_in_place`.
            tokio::task::block_in_place(move || {
                in_second_bip_task.store(true, Ordering::Release);
                rx2.recv_timeout(Duration::from_secs(2))
                    .expect("second block_in_place unblocked");
            });
            11_usize
        });

        let unblocker1 = tokio::spawn(async move {
            tx1.send(()).expect("send tx1");
        });
        unblocker1.await.expect("unblocker1 completed");

        while !in_second_bip.load(Ordering::Acquire) {
            tokio::task::yield_now().await;
        }

        // While the resumed `group_a` task is blocked in its second
        // `block_in_place`, both `group_b` and ungrouped tasks must execute
        // cleanly on the single logical worker.
        let other_group_val = group_b
            .spawn(async {
                let _ = black_box(spin_cpu(Duration::from_millis(4)));
                22_usize
            })
            .await
            .expect("group_b task completed");
        assert_eq!(other_group_val, 22);

        tx2.send(()).expect("send tx2");
        assert_eq!(task.await.expect("double block_in_place task"), 11);
    });

    // 2. Preempted mid-poll (via competing task), resumed via `Step::Resume`,
    //    then immediately calling `block_in_place`.
    let spin_started = Arc::new(AtomicBool::new(false));
    let spin_started_task = Arc::clone(&spin_started);
    let preempted_then_bip = Arc::new(AtomicBool::new(false));
    let preempted_then_bip_task = Arc::clone(&preempted_then_bip);
    let (tx3, rx3) = std_mpsc::channel::<()>();

    rt.block_on(async {
        let grouped = group_a.spawn(async move {
            spin_started_task.store(true, Ordering::Release);
            let _ = black_box(spin_cpu(Duration::from_millis(25)));
            tokio::task::block_in_place(move || {
                preempted_then_bip_task.store(true, Ordering::Release);
                rx3.recv_timeout(Duration::from_secs(2))
                    .expect("post-preempt block_in_place unblocked");
            });
            33_usize
        });

        while !spin_started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let contender = tokio::spawn(async {
            let _ = black_box(spin_cpu(Duration::from_millis(2)));
            1_usize
        });

        assert_eq!(contender.await.expect("contender completed"), 1);
        while !preempted_then_bip.load(Ordering::Acquire) {
            tokio::task::yield_now().await;
        }

        let probe = group_b
            .spawn(async { 44_usize })
            .await
            .expect("group_b probe during post-preempt block_in_place");
        assert_eq!(probe, 44);

        tx3.send(()).expect("send tx3");
        assert_eq!(grouped.await.expect("post-preempt bip task"), 33);
    });

    let stats = rt.preempt_stats().expect("preempt stats");
    assert!(
        stats.block_in_place_handoffs() >= 3,
        "expected >= 3 block_in_place handoffs, stats={stats:?}"
    );
    assert!(
        stats.switches() > 0,
        "expected preemption switch before block_in_place, stats={stats:?}"
    );
    assert!(group_b.usage() > Duration::ZERO);
}
