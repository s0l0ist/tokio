#![warn(rust_2018_idioms)]
#![cfg(all(
    tokio_unstable,
    feature = "full",
    feature = "preempt-hard",
    not(loom),
    not(miri),
    not(target_os = "wasi")
))]

use std::cell::RefCell;
use std::io::ErrorKind;
#[cfg(panic = "unwind")]
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
#[cfg(unix)]
use tokio::runtime::preempt::PreemptSignal;
use tokio::runtime::preempt::{
    defer, slot, ClockMode, Monitor, PacerConfig, PcFilter, PreemptAction, Schedule, SlotRegistry,
    StackConfig, StackSize, WorkerSnapshot,
};
use tokio::runtime::{Builder, Handle, LocalOptions, PreemptionConfig};
use tokio::sync::{broadcast, mpsc, watch, Notify};
use tokio::task::{self, coop, LocalSet};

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

fn with_tight_demotion(cfg: PreemptionConfig) -> PreemptionConfig {
    cfg.pacer_config(
        PacerConfig::for_slice(Duration::from_millis(1))
            .with_min_budget(Duration::ZERO)
            .with_max_budget(Duration::ZERO),
    )
}

fn request_current_slot() {
    slot::with_current(|s| s.expect("active worker slot").request());
}

fn hard_cfg(soft_ms: u64, hard_ms: u64) -> PreemptionConfig {
    PreemptionConfig::staged(
        Duration::from_millis(soft_ms),
        Duration::from_millis(hard_ms),
    )
    .tick_interval(Duration::from_millis(1))
}

#[test]
fn hard_preempts_non_yielding_cpu_loop_multi_thread() {
    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(hard_cfg(3, 8))
        .build()
        .unwrap();

    let a_finished = Arc::new(AtomicBool::new(false));
    let b_ran_before_a_finished = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let done_a = Arc::clone(&a_finished);
        let done_b = Arc::clone(&a_finished);
        let flag = Arc::clone(&b_ran_before_a_finished);

        // Pure non-yielding CPU loop with zero `.await` points.
        let a = tokio::spawn(async move {
            spin_for(Duration::from_millis(120));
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
        b_ran_before_a_finished.load(Ordering::SeqCst),
        "sibling task B should hard-preempt non-yielding CPU loop A on MultiThread"
    );
}

#[test]
fn hard_preempts_non_yielding_cpu_loop_current_thread() {
    let rt = Builder::new_current_thread()
        .preemption(hard_cfg(3, 8))
        .build()
        .unwrap();

    let a_finished = Arc::new(AtomicBool::new(false));
    let b_ran_before_a_finished = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let done_a = Arc::clone(&a_finished);
        let done_b = Arc::clone(&a_finished);
        let flag = Arc::clone(&b_ran_before_a_finished);

        let a = tokio::spawn(async move {
            spin_for(Duration::from_millis(120));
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
        b_ran_before_a_finished.load(Ordering::SeqCst),
        "sibling task B should hard-preempt non-yielding CPU loop A on CurrentThread"
    );
}

#[test]
fn hard_preempts_root_future_on_current_thread() {
    let rt = Builder::new_current_thread()
        .preemption(hard_cfg(3, 8))
        .build()
        .unwrap();

    let root_finished = Arc::new(AtomicBool::new(false));
    let spawned_ran_before_root = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let root_done_for_spawned = Arc::clone(&root_finished);
        let flag = Arc::clone(&spawned_ran_before_root);

        let handle = tokio::spawn(async move {
            if !root_done_for_spawned.load(Ordering::SeqCst) {
                flag.store(true, Ordering::SeqCst);
            }
        });

        // Pure non-yielding CPU spin directly in the root `block_on` future.
        spin_for(Duration::from_millis(120));
        root_finished.store(true, Ordering::SeqCst);

        handle.await.unwrap();
    });

    assert!(
        spawned_ran_before_root.load(Ordering::SeqCst),
        "spawned task should run while root future is hard-suspended on CurrentThread"
    );
}

#[test]
fn hard_preempts_two_competing_cpu_loops_alternating() {
    for is_mt in [true, false] {
        // Deliberately no I/O or time driver enabled: tests that suspended
        // tasks are mirrored into `Slot::has_suspended()` so the second CPU
        // loop sees the first suspended loop as pending work and also gets
        // preempted.
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .preemption(hard_cfg(3, 8))
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .preemption(hard_cfg(3, 8))
                .build()
                .unwrap()
        };

        let a_ticks = Arc::new(AtomicUsize::new(0));
        let b_ticks = Arc::new(AtomicUsize::new(0));
        let saw_interleaving = Arc::new(AtomicBool::new(false));

        rt.block_on(async {
            let ta = Arc::clone(&a_ticks);
            let tb_for_a = Arc::clone(&b_ticks);
            let flag_a = Arc::clone(&saw_interleaving);

            let tb = Arc::clone(&b_ticks);
            let ta_for_b = Arc::clone(&a_ticks);
            let flag_b = Arc::clone(&saw_interleaving);

            let a = tokio::spawn(async move {
                let start = Instant::now();
                let mut seen_b = 0usize;
                while start.elapsed() < Duration::from_millis(120) {
                    spin_for(Duration::from_millis(2));
                    let a_now = ta.fetch_add(1, Ordering::Relaxed) + 1;
                    let b_now = tb_for_a.load(Ordering::Relaxed);
                    if b_now > seen_b && a_now > 1 {
                        flag_a.store(true, Ordering::SeqCst);
                    }
                    seen_b = b_now;
                }
            });

            let b = tokio::spawn(async move {
                let start = Instant::now();
                let mut seen_a = 0usize;
                while start.elapsed() < Duration::from_millis(120) {
                    spin_for(Duration::from_millis(2));
                    let b_now = tb.fetch_add(1, Ordering::Relaxed) + 1;
                    let a_now = ta_for_b.load(Ordering::Relaxed);
                    if a_now > seen_a && b_now > 1 {
                        flag_b.store(true, Ordering::SeqCst);
                    }
                    seen_a = a_now;
                }
            });

            a.await.unwrap();
            b.await.unwrap();
        });

        assert!(
            saw_interleaving.load(Ordering::SeqCst),
            "two pure CPU loops should interleave via hard preemption (is_mt={is_mt})"
        );
    }
}

#[test]
fn hard_preempts_unconstrained_cpu_loop() {
    for is_mt in [true, false] {
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .preemption(hard_cfg(3, 8))
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .preemption(hard_cfg(3, 8))
                .build()
                .unwrap()
        };

        let a_finished = Arc::new(AtomicBool::new(false));
        let b_ran_before_a = Arc::new(AtomicBool::new(false));

        rt.block_on(async {
            let done_a = Arc::clone(&a_finished);
            let done_b = Arc::clone(&a_finished);
            let flag = Arc::clone(&b_ran_before_a);

            // Hard preemption deliberately ignores `task::unconstrained` (which
            // only opts out of Tokio's cooperative budget).
            let a = tokio::spawn(task::unconstrained(async move {
                spin_for(Duration::from_millis(120));
                done_a.store(true, Ordering::SeqCst);
            }));

            let b = tokio::spawn(async move {
                if !done_b.load(Ordering::SeqCst) {
                    flag.store(true, Ordering::SeqCst);
                }
            });

            a.await.unwrap();
            b.await.unwrap();
        });

        assert!(
            b_ran_before_a.load(Ordering::SeqCst),
            "hard preemption must preempt `task::unconstrained` loops (is_mt={is_mt})"
        );
    }
}

#[test]
fn hard_prevents_timer_and_io_starvation() {
    for is_mt in [true, false] {
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .preemption(hard_cfg(3, 8))
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .enable_all()
                .preemption(hard_cfg(3, 8))
                .build()
                .unwrap()
        };

        let start = Instant::now();
        let stop = Arc::new(AtomicBool::new(false));

        rt.block_on(async {
            let stop_spin = Arc::clone(&stop);
            // Non-yielding CPU spinner that ONLY stops when timer + TCP I/O
            // task finishes!
            let spinner = tokio::spawn(async move {
                while !stop_spin.load(Ordering::Relaxed) {
                    spin_for(Duration::from_millis(2));
                }
            });

            let io_and_timer = tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(20)).await;

                let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let addr = listener.local_addr().unwrap();

                let server = tokio::spawn(async move {
                    let (mut sock, _) = listener.accept().await.unwrap();
                    let mut buf = [0u8; 4];
                    sock.read_exact(&mut buf).await.unwrap();
                    sock.write_all(&buf).await.unwrap();
                });

                let mut client = TcpStream::connect(addr).await.unwrap();
                client.write_all(b"ping").await.unwrap();
                let mut reply = [0u8; 4];
                client.read_exact(&mut reply).await.unwrap();
                assert_eq!(&reply, b"ping");

                server.await.unwrap();
            });

            io_and_timer.await.unwrap();
            stop.store(true, Ordering::SeqCst);
            spinner.await.unwrap();
        });

        assert!(
            start.elapsed() < Duration::from_secs(2),
            "timer and TCP I/O should not starve behind a non-yielding CPU loop (is_mt={is_mt}, elapsed={:?})",
            start.elapsed()
        );
    }
}

#[test]
fn hard_preserves_task_id_and_budget_across_suspensions() {
    for is_mt in [true, false] {
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .preemption(hard_cfg(2, 6))
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .preemption(hard_cfg(2, 6))
                .build()
                .unwrap()
        };

        rt.block_on(async {
            let mut handles = Vec::new();
            for idx in 0..4 {
                if idx % 2 == 0 {
                    // Constrained budget task verifying task ID persists across
                    // repeated hard suspensions.
                    handles.push(tokio::spawn(async move {
                        let expected_id = task::try_id().expect("must have task id");
                        let start = Instant::now();
                        while start.elapsed() < Duration::from_millis(60) {
                            assert_eq!(task::try_id(), Some(expected_id));
                            spin_for(Duration::from_millis(2));
                            assert_eq!(task::try_id(), Some(expected_id));
                        }
                    }));
                } else {
                    // Unconstrained task verifying both task ID AND unconstrained
                    // budget persist across hard suspensions alongside constrained
                    // tasks on the same worker.
                    handles.push(tokio::spawn(task::unconstrained(async move {
                        let expected_id = task::try_id().expect("must have task id");
                        let start = Instant::now();
                        while start.elapsed() < Duration::from_millis(60) {
                            assert_eq!(task::try_id(), Some(expected_id));
                            assert!(coop::has_budget_remaining());
                            spin_for(Duration::from_millis(2));
                            assert_eq!(task::try_id(), Some(expected_id));
                            assert!(coop::has_budget_remaining());
                        }
                    })));
                }
            }

            for h in handles {
                h.await.unwrap();
            }
        });
    }
}

#[test]
fn hard_demotion_poll_cap_fairness() {
    for is_mt in [true, false] {
        let cfg = with_tight_demotion(hard_cfg(2, 6));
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

        let heavy_started = Arc::new(AtomicBool::new(false));
        let heavy_done = Arc::new(AtomicBool::new(false));
        let polls_mid_heavy = Arc::new(AtomicUsize::new(0));

        rt.block_on(async {
            let started_heavy = Arc::clone(&heavy_started);
            let done_heavy = Arc::clone(&heavy_done);
            let heavy = tokio::spawn(async move {
                started_heavy.store(true, Ordering::SeqCst);
                spin_for(Duration::from_millis(60));
                done_heavy.store(true, Ordering::SeqCst);
            });

            // Flood ready tasks that constantly re-yield until `heavy` completes.
            let mut flood = Vec::new();
            let flood_start = Instant::now();
            for _ in 0..8 {
                let started = Arc::clone(&heavy_started);
                let done = Arc::clone(&heavy_done);
                let polls = Arc::clone(&polls_mid_heavy);
                flood.push(tokio::spawn(async move {
                    while !done.load(Ordering::Relaxed) {
                        assert!(
                            flood_start.elapsed() < Duration::from_secs(5),
                            "ready task flood starved hard-suspended task (is_mt={is_mt})"
                        );
                        if started.load(Ordering::SeqCst) && !done.load(Ordering::SeqCst) {
                            polls.fetch_add(1, Ordering::Relaxed);
                        }
                        task::yield_now().await;
                    }
                }));
            }

            heavy.await.unwrap();
            for f in flood {
                f.await.unwrap();
            }
        });

        assert!(heavy_done.load(Ordering::SeqCst));
        assert!(
            polls_mid_heavy.load(Ordering::Relaxed) > 0,
            "ready tasks should have run while heavy task was hard-suspended (is_mt={is_mt})"
        );
    }
}

#[test]
#[cfg(panic = "unwind")]
fn hard_task_panic_and_root_panic_unwind_cleanly() {
    // 1. MultiThread: panicking task while sibling is hard-suspended.
    {
        let rt = Builder::new_multi_thread()
            .worker_threads(1)
            .preemption(hard_cfg(2, 6))
            .build()
            .unwrap();

        rt.block_on(async {
            let spinner = tokio::spawn(async {
                spin_for(Duration::from_millis(80));
                42usize
            });
            let panicker = tokio::spawn(async {
                spin_for(Duration::from_millis(25));
                panic!("expected panic after hard suspension");
            });

            let err = panicker.await.unwrap_err();
            assert!(err.is_panic());
            assert_eq!(spinner.await.unwrap(), 42);
        });
    }

    // 2. CurrentThread: root future panics while a spawned task is hard-suspended.
    {
        let rt = Builder::new_current_thread()
            .preemption(hard_cfg(2, 6))
            .build()
            .unwrap();

        let spawned_finished = Arc::new(AtomicBool::new(false));
        let finished_clone = Arc::clone(&spawned_finished);

        let res = catch_unwind(AssertUnwindSafe(|| {
            rt.block_on(async move {
                let _bg = tokio::spawn(async move {
                    spin_for(Duration::from_millis(50));
                    finished_clone.store(true, Ordering::SeqCst);
                });

                // Yield once so `_bg` gets polled and hard-suspended.
                task::yield_now().await;
                panic!("root future panic while sibling is suspended");
            });
        }));
        assert!(res.is_err());
        assert!(
            spawned_finished.load(Ordering::SeqCst),
            "CurrentThread unwind must drain suspended tasks cleanly before returning"
        );

        // Runtime must still be completely healthy after root panic unwind.
        let val = rt.block_on(async { 99usize });
        assert_eq!(val, 99);
        drop(rt);
    }
}

#[test]
fn hard_abort_and_runtime_shutdown_with_suspended_tasks() {
    // 1. Aborting a suspended task completes cleanly.
    {
        let rt = Builder::new_multi_thread()
            .worker_threads(1)
            .enable_time()
            .preemption(hard_cfg(2, 6))
            .build()
            .unwrap();

        rt.block_on(async {
            let h = tokio::spawn(async {
                spin_for(Duration::from_millis(50));
                tokio::time::sleep(Duration::from_secs(60)).await;
            });

            // Wait long enough for `h` to start spinning and get suspended, then abort.
            tokio::time::sleep(Duration::from_millis(15)).await;
            h.abort();
            let err = h.await.unwrap_err();
            assert!(err.is_cancelled());
        });
    }

    // 2. Runtime::drop cleanly drains finite hard-suspended tasks.
    {
        let rt = Builder::new_multi_thread()
            .worker_threads(2)
            .preemption(hard_cfg(2, 6))
            .build()
            .unwrap();

        let started = Arc::new(AtomicBool::new(false));
        for _ in 0..4 {
            let s = Arc::clone(&started);
            rt.spawn(async move {
                s.store(true, Ordering::SeqCst);
                spin_for(Duration::from_millis(40));
            });
        }

        while !started.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(15));

        // Dropping runtime must cancel and drain all suspended tasks without hanging.
        drop(rt);
    }
}

#[test]
fn hard_block_in_place_with_suspended_sibling_and_post_block_spin() {
    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(hard_cfg(2, 6))
        .build()
        .unwrap();

    let blocking_was_deferred = Arc::new(AtomicBool::new(false));
    let sibling_completed = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let sib_done = Arc::clone(&sibling_completed);
        let deferred_flag = Arc::clone(&blocking_was_deferred);

        let a = tokio::spawn(async move {
            spin_for(Duration::from_millis(60));
            sib_done.store(true, Ordering::SeqCst);
        });

        let b = tokio::spawn(async move {
            task::block_in_place(|| {
                deferred_flag.store(defer::is_deferred(), Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(35));
            });
            // Spin AFTER `block_in_place` returns (when `self.core` may have
            // been stolen by the replacement thread) to verify `ControlFlow::Break`
            // still drains cleanly if hard-preempted.
            spin_for(Duration::from_millis(40));
        });

        a.await.unwrap();
        b.await.unwrap();
    });

    assert!(blocking_was_deferred.load(Ordering::SeqCst));
    assert!(sibling_completed.load(Ordering::SeqCst));
}

#[test]
fn hard_local_set_is_deferred_and_safe_on_current_thread() {
    let rt = Builder::new_current_thread()
        .enable_time()
        .preemption(hard_cfg(2, 6))
        .build()
        .unwrap();

    let local_saw_deferred = Arc::new(AtomicBool::new(false));
    let spawn_preempted = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let saw_deferred = Arc::clone(&local_saw_deferred);
        let local = LocalSet::new();

        // Keep a sibling task queued on the runtime while `LocalSet` holds
        // `RefCell::borrow_mut` across spins exceeding the 6ms hard quantum,
        // ensuring `has_pending_work()` is true and Sysmon actively attempts
        // hard preemption.
        let sibling_done = Arc::new(AtomicBool::new(false));
        let sibling_flag = Arc::clone(&sibling_done);
        let sibling = tokio::spawn(async move {
            sibling_flag.store(true, Ordering::SeqCst);
        });

        local
            .run_until(async move {
                let shared = Rc::new(RefCell::new(0usize));

                let mut handles = Vec::new();
                for _ in 0..3 {
                    let s = Rc::clone(&shared);
                    let d = Arc::clone(&saw_deferred);
                    handles.push(task::spawn_local(async move {
                        assert!(
                            defer::is_deferred(),
                            "LocalSet polls must defer hard preemption"
                        );
                        d.store(true, Ordering::SeqCst);

                        // Hold a RefCell mutable borrow across >15ms of spinning.
                        // Without LocalDataEnterGuard deferral, hard preemption
                        // could suspend the LocalSet poll while this borrow is
                        // active or switch to another task with LocalSet TLS
                        // still installed.
                        {
                            let mut guard = s.borrow_mut();
                            spin_for(Duration::from_millis(15));
                            *guard += 1;
                        }
                        task::yield_now().await;
                        *s.borrow_mut() += 1;
                    }));
                }

                for h in handles {
                    h.await.unwrap();
                }
                assert_eq!(*shared.borrow(), 6);
            })
            .await;

        sibling.await.unwrap();
        assert!(sibling_done.load(Ordering::SeqCst));

        // Outside LocalSet, regular `tokio::spawn` tasks on the same runtime
        // must STILL be hard-preempted normally.
        let a_done = Arc::new(AtomicBool::new(false));
        let done_a = Arc::clone(&a_done);
        let done_b = Arc::clone(&a_done);
        let flag = Arc::clone(&spawn_preempted);

        let a = tokio::spawn(async move {
            spin_for(Duration::from_millis(100));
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

    assert!(local_saw_deferred.load(Ordering::SeqCst));
    assert!(
        spawn_preempted.load(Ordering::SeqCst),
        "regular tasks outside LocalSet should still be hard-preempted"
    );
}

#[test]
fn hard_task_local_scope_is_hard_preemptible_and_isolated() {
    tokio::task_local! {
        static REQUEST_ID: usize;
        static LABEL: String;
    }

    for is_mt in [true, false] {
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .preemption(hard_cfg(2, 6))
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .preemption(hard_cfg(2, 6))
                .build()
                .unwrap()
        };

        let a_finished = Arc::new(AtomicBool::new(false));
        let b_interleaved = Arc::new(AtomicBool::new(false));
        let c_saw_neutral = Arc::new(AtomicBool::new(false));

        rt.block_on(async {
            let done_a = Arc::clone(&a_finished);
            let done_b = Arc::clone(&a_finished);
            let done_c = Arc::clone(&a_finished);
            let b_flag = Arc::clone(&b_interleaved);
            let c_flag = Arc::clone(&c_saw_neutral);

            // Task A: nested multi-key + same-key shadowing + sync_scope, with
            // non-yielding CPU spins that MUST be hard-preempted.
            let a = tokio::spawn(REQUEST_ID.scope(1, async move {
                assert!(
                    !defer::is_deferred(),
                    "task_local! scope must be hard-preemptible"
                );
                LABEL
                    .scope("task-a".to_string(), async move {
                        assert_eq!(REQUEST_ID.get(), 1);
                        assert_eq!(LABEL.get(), "task-a");

                        // `with` still defers while holding the RefCell borrow.
                        REQUEST_ID.with(|v| {
                            assert!(defer::is_deferred(), "LocalKey::with must defer");
                            assert_eq!(*v, 1);
                        });
                        assert!(!defer::is_deferred());

                        // Shadow REQUEST_ID with 100 and spin without yielding.
                        let fut = REQUEST_ID.scope(100, async move {
                            assert!(!defer::is_deferred());
                            REQUEST_ID.sync_scope(1000, || {
                                assert!(!defer::is_deferred());
                                let start = Instant::now();
                                while start.elapsed() < Duration::from_millis(90) {
                                    spin_for(Duration::from_millis(2));
                                    assert_eq!(REQUEST_ID.get(), 1000);
                                    assert_eq!(LABEL.get(), "task-a");
                                }
                            });
                            assert_eq!(REQUEST_ID.get(), 100);
                            assert_eq!(LABEL.get(), "task-a");
                        });
                        tokio::pin!(fut);
                        fut.as_mut().await;
                        assert_eq!(fut.as_mut().take_value(), Some(100));

                        // Outer shadowed value must be restored intact.
                        assert_eq!(REQUEST_ID.get(), 1);
                        assert_eq!(LABEL.get(), "task-a");
                        done_a.store(true, Ordering::SeqCst);
                    })
                    .await;
                REQUEST_ID.get()
            }));

            // Task B: conflicting values for the exact same keys on the same
            // worker; must interleave while Task A is hard-suspended.
            let b = tokio::spawn(REQUEST_ID.scope(2, async move {
                LABEL
                    .scope("task-b".to_string(), async move {
                        if !done_b.load(Ordering::SeqCst) {
                            b_flag.store(true, Ordering::SeqCst);
                        }
                        assert_eq!(REQUEST_ID.get(), 2);
                        assert_eq!(LABEL.get(), "task-b");
                        let start = Instant::now();
                        while start.elapsed() < Duration::from_millis(30) {
                            spin_for(Duration::from_millis(2));
                            assert_eq!(REQUEST_ID.get(), 2);
                            assert_eq!(LABEL.get(), "task-b");
                        }
                    })
                    .await;
                REQUEST_ID.get()
            }));

            // Task C: no task_locals set — must observe neutral None even while
            // Tasks A and B are hard-suspended.
            let c = tokio::spawn(async move {
                if !done_c.load(Ordering::SeqCst) {
                    assert!(REQUEST_ID.try_get().is_err());
                    assert!(LABEL.try_get().is_err());
                    c_flag.store(true, Ordering::SeqCst);
                }
            });

            assert_eq!(a.await.unwrap(), 1);
            assert_eq!(b.await.unwrap(), 2);
            c.await.unwrap();

            // Panic unwind inside a hard-preempted task_local! scope must
            // unlink its ScopeStack node and leave TLS neutral for later tasks.
            #[cfg(panic = "unwind")]
            {
                let panicker = tokio::spawn(REQUEST_ID.scope(555, async move {
                    let start = Instant::now();
                    while start.elapsed() < Duration::from_millis(40) {
                        spin_for(Duration::from_millis(2));
                        assert_eq!(REQUEST_ID.get(), 555);
                    }
                    panic!("expected panic after hard suspension in task_local scope");
                }));
                let witness = tokio::spawn(async {
                    assert!(REQUEST_ID.try_get().is_err());
                });
                assert!(panicker.await.unwrap_err().is_panic());
                witness.await.unwrap();

                // Verify worker TLS is completely neutral after the panic unwind.
                tokio::spawn(async {
                    assert!(REQUEST_ID.try_get().is_err());
                    assert!(LABEL.try_get().is_err());
                })
                .await
                .unwrap();
            }
        });

        assert!(
            b_interleaved.load(Ordering::SeqCst),
            "sibling task with conflicting task_local! must interleave while spinner is hard-suspended (is_mt={is_mt})"
        );
        assert!(
            c_saw_neutral.load(Ordering::SeqCst),
            "unscoped task must see neutral task_local! TLS while scoped task is suspended (is_mt={is_mt})"
        );
    }
}

#[test]
fn hard_current_thread_outer_sync_scope_does_not_corrupt_caller() {
    tokio::task_local! {
        static OUTER_KEY: usize;
    }

    let rt = Builder::new_current_thread()
        .enable_time()
        .preemption(hard_cfg(2, 6))
        .build()
        .unwrap();

    OUTER_KEY.sync_scope(777, || {
        rt.block_on(async {
            // Outer sync_scope stays visible and safely deferred for this block_on.
            assert!(defer::is_deferred());
            assert_eq!(OUTER_KEY.get(), 777);

            // Spawn two tasks so `has_pending_work()` is true throughout the
            // >6ms spins; hard preemption remains deferred so the outer caller's
            // task_local! frame is never disturbed.
            let h_finished = Arc::new(AtomicBool::new(false));
            let h_done_a = Arc::clone(&h_finished);
            let h_done_b = Arc::clone(&h_finished);
            let sib_interleaved = Arc::new(AtomicBool::new(false));
            let sib_flag = Arc::clone(&sib_interleaved);

            let h = tokio::spawn(OUTER_KEY.scope(888, async move {
                assert!(defer::is_deferred());
                spin_for(Duration::from_millis(25));
                assert_eq!(OUTER_KEY.get(), 888);
                h_done_a.store(true, Ordering::SeqCst);
                OUTER_KEY.get()
            }));
            let sib = tokio::spawn(async move {
                if !h_done_b.load(Ordering::SeqCst) {
                    sib_flag.store(true, Ordering::SeqCst);
                }
                assert_eq!(OUTER_KEY.get(), 777);
            });

            assert_eq!(h.await.unwrap(), 888);
            sib.await.unwrap();
            assert!(
                !sib_interleaved.load(Ordering::SeqCst),
                "outer sync_scope should keep hard preemption deferred across block_on"
            );
            assert_eq!(OUTER_KEY.get(), 777);
        });
        assert_eq!(OUTER_KEY.get(), 777);
    });
    assert!(OUTER_KEY.try_get().is_err());
}

#[test]
fn hard_nested_handle_enter_is_deferred_and_external_enter_does_not_defer() {
    let rt1 = Builder::new_current_thread()
        .preemption(hard_cfg(2, 6))
        .build()
        .unwrap();
    let rt2 = Builder::new_current_thread().build().unwrap();

    // 1. Entering `rt2` OUTSIDE `rt1.block_on` must NOT defer hard preemption
    // inside `rt1.block_on`.
    let external_interleaved = Arc::new(AtomicBool::new(false));
    {
        let _outer_enter = rt2.enter();
        let a_done = Arc::new(AtomicBool::new(false));
        let done_a = Arc::clone(&a_done);
        let done_b = Arc::clone(&a_done);
        let flag = Arc::clone(&external_interleaved);

        rt1.block_on(async {
            assert!(
                !defer::is_deferred(),
                "outer Handle::enter before block_on must not defer runtime preemption"
            );
            let a = tokio::spawn(async move {
                spin_for(Duration::from_millis(100));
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
    }
    assert!(external_interleaved.load(Ordering::SeqCst));

    // 2. Entering `rt2` INSIDE a task running on `rt1` MUST defer hard
    // preemption until the guard is dropped, even with a queued sibling task
    // making `has_pending_work()` true.
    let rt2_handle = rt2.handle().clone();
    let rt1_id = rt1.handle().id();
    let rt2_id = rt2_handle.id();
    let sib_ran_after_drop = Arc::new(AtomicBool::new(false));
    let sib_after_clone = Arc::clone(&sib_ran_after_drop);

    rt1.block_on(async move {
        let h = tokio::spawn(async move {
            assert_eq!(Handle::current().id(), rt1_id);
            assert!(!defer::is_deferred());

            // Spawn sibling from inside `h` so it is guaranteed to be queued
            // (not yet run) while `h` holds `rt2_handle.enter()`.
            let sib_ran = Arc::new(AtomicBool::new(false));
            let sib_flag = Arc::clone(&sib_ran);
            let sib = tokio::spawn(async move {
                sib_flag.store(true, Ordering::SeqCst);
            });

            {
                let _guard = rt2_handle.enter();
                assert!(defer::is_deferred());
                assert_eq!(Handle::current().id(), rt2_id);
                spin_for(Duration::from_millis(25));
                assert_eq!(Handle::current().id(), rt2_id);
                assert!(
                    !sib_ran.load(Ordering::SeqCst),
                    "sibling must not hard-preempt while nested Handle::enter guard is held"
                );
            }

            assert!(!defer::is_deferred());
            assert_eq!(Handle::current().id(), rt1_id);

            // Once the guard drops, hard preemption resumes and `sib` preempts us.
            spin_for(Duration::from_millis(80));
            if sib_ran.load(Ordering::SeqCst) {
                sib_after_clone.store(true, Ordering::SeqCst);
            }
            sib.await.unwrap();
        });
        h.await.unwrap();
    });
    assert!(
        sib_ran_after_drop.load(Ordering::SeqCst),
        "hard preemption should resume immediately after nested Handle::enter guard drops"
    );
}

#[test]
fn hard_tokio_sync_and_split_locks_stress_no_deadlock() {
    for is_mt in [true, false] {
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .preemption(hard_cfg(1, 3))
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .enable_all()
                .preemption(hard_cfg(1, 3))
                .build()
                .unwrap()
        };

        rt.block_on(async {
            let (btx, _) = broadcast::channel::<usize>(64);
            let (wtx, mut wrx) = watch::channel::<usize>(0);
            let (mtx, mut mrx) = mpsc::channel::<usize>(32);
            let notify = Arc::new(Notify::new());

            // Exercise `tokio::io::split` (`std::sync::Mutex` wrapper).
            let (client, server) = tokio::io::duplex(256);
            let (mut rd, mut wr) = tokio::io::split(client);
            let (mut srd, mut swr) = tokio::io::split(server);

            let echo = tokio::spawn(async move {
                let mut buf = [0u8; 8];
                for _ in 0..32 {
                    srd.read_exact(&mut buf).await.unwrap();
                    spin_for(Duration::from_micros(200));
                    swr.write_all(&buf).await.unwrap();
                }
            });

            let io_client = tokio::spawn(async move {
                let mut buf = [0u8; 8];
                for i in 0u64..32 {
                    wr.write_all(&i.to_le_bytes()).await.unwrap();
                    rd.read_exact(&mut buf).await.unwrap();
                    assert_eq!(u64::from_le_bytes(buf), i);
                }
            });

            let mut brx = btx.subscribe();
            let n1 = Arc::clone(&notify);
            let producer = tokio::spawn(async move {
                for i in 1..=64usize {
                    let _ = btx.send(i);
                    let _ = wtx.send(i);
                    mtx.send(i).await.unwrap();
                    n1.notify_one();
                    if i % 8 == 0 {
                        spin_for(Duration::from_millis(3));
                    }
                }
            });

            let n2 = Arc::clone(&notify);
            let consumer = tokio::spawn(async move {
                let mut count = 0usize;
                while let Some(v) = mrx.recv().await {
                    count += 1;
                    let _ = brx.try_recv();
                    let _ = *wrx.borrow_and_update();
                    if v == 64 {
                        break;
                    }
                    if v % 16 == 0 {
                        spin_for(Duration::from_millis(3));
                    }
                }
                n2.notify_waiters();
                count
            });

            let spinner = tokio::spawn(async {
                spin_for(Duration::from_millis(45));
            });

            echo.await.unwrap();
            io_client.await.unwrap();
            producer.await.unwrap();
            assert_eq!(consumer.await.unwrap(), 64);
            spinner.await.unwrap();
        });
    }
}

#[test]
fn hard_composable_monitors_and_backend_overrides() {
    let hard_hits = Arc::new(AtomicUsize::new(0));
    let hits_hook = Arc::clone(&hard_hits);

    // Custom monitor closure with explicit StackConfig, PcFilter, and Unix
    // signal overrides.
    let pc_filter = PcFilter::current().expect("current module PcFilter");
    let cfg = PreemptionConfig::hard(Duration::from_millis(6))
        .custom_monitor(move |snap: WorkerSnapshot<'_>| {
            if !snap.has_pending_work() {
                return PreemptAction::NONE;
            }
            if snap.elapsed >= Duration::from_millis(6) {
                hits_hook.fetch_add(1, Ordering::Relaxed);
                PreemptAction::HARD
            } else if !snap.soft_fired && snap.elapsed >= Duration::from_millis(2) {
                PreemptAction::SOFT
            } else {
                PreemptAction::NONE
            }
        })
        .tick_interval(Duration::from_millis(1))
        .stack_config(
            StackConfig::new()
                .with_stack_size(StackSize::new(512 * 1024).unwrap())
                .with_max_cached_stacks(4),
        )
        .pc_filter(pc_filter);

    #[cfg(unix)]
    let cfg = cfg.signal(PreemptSignal::SIGURG);

    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(cfg)
        .build()
        .unwrap();

    let a_finished = Arc::new(AtomicBool::new(false));
    let b_ran_before_a = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let done_a = Arc::clone(&a_finished);
        let done_b = Arc::clone(&a_finished);
        let flag = Arc::clone(&b_ran_before_a);

        let a = tokio::spawn(async move {
            spin_for(Duration::from_millis(120));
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

    assert!(b_ran_before_a.load(Ordering::SeqCst));
    assert!(
        hard_hits.load(Ordering::Relaxed) >= 1,
        "hard delivery telemetry hook should fire"
    );

    // Also verify `ClockMode::ThreadCpu` on `Hard` works end-to-end.
    let cpu_cfg = PreemptionConfig::hard(Duration::from_millis(6))
        .clock_mode(ClockMode::ThreadCpu)
        .tick_interval(Duration::from_millis(1));

    let rt_cpu = Builder::new_current_thread()
        .preemption(cpu_cfg)
        .build()
        .unwrap();

    let cpu_a_done = Arc::new(AtomicBool::new(false));
    let cpu_b_ran = Arc::new(AtomicBool::new(false));

    rt_cpu.block_on(async {
        let done_a = Arc::clone(&cpu_a_done);
        let done_b = Arc::clone(&cpu_a_done);
        let flag = Arc::clone(&cpu_b_ran);

        let a = tokio::spawn(async move {
            spin_for(Duration::from_millis(120));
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

    assert!(cpu_b_ran.load(Ordering::SeqCst));
}

#[test]
fn hard_backend_init_error_propagates_without_fallback() {
    // 1. On Unix, an out-of-range signal number fails validation during
    // Host::start -> HardError::OsSetup(io::Error(InvalidInput)),
    // propagating directly out of Builder::build() on both MultiThread and
    // CurrentThread (no silent fallback to Soft, no hang).
    #[cfg(unix)]
    {
        let bad_sig = PreemptSignal::from_raw(i32::MAX).expect("positive non-disallowed signal");
        let cfg = PreemptionConfig::hard(Duration::from_millis(5)).signal(bad_sig);

        let err = Builder::new_multi_thread()
            .worker_threads(2)
            .preemption(cfg)
            .build()
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);

        let ct_cfg = PreemptionConfig::hard(Duration::from_millis(5)).signal(bad_sig);

        let ct_err = Builder::new_current_thread()
            .preemption(ct_cfg)
            .build()
            .unwrap_err();
        assert_eq!(ct_err.kind(), ErrorKind::InvalidInput);
    }

    // 2. Cross-platform: attempting to enter a second Hard worker on the same
    // OS thread (e.g. a Hard CurrentThread block_on inside block_in_place on a
    // Hard MultiThread worker) falls back cleanly to soft preemption instead
    // of panicking or corrupting either runtime.
    {
        let mt_rt = Builder::new_multi_thread()
            .worker_threads(2)
            .preemption(hard_cfg(5, 10))
            .build()
            .unwrap();
        mt_rt.block_on(async {
            tokio::spawn(async {
                let inner_val = tokio::task::block_in_place(|| {
                    let ct_rt = Builder::new_current_thread()
                        .preemption(hard_cfg(5, 10))
                        .build()
                        .unwrap();
                    let out = ct_rt.block_on(async {
                        let t = tokio::spawn(async { 42usize });
                        t.await.unwrap()
                    });
                    drop(ct_rt);
                    out
                });
                assert_eq!(inner_val, 42);
            })
            .await
            .unwrap();

            // Outer Hard MultiThread runtime still hard-preempts cleanly afterwards.
            let done = Arc::new(AtomicBool::new(false));
            let interleaved = Arc::new(AtomicBool::new(false));
            let done_a = Arc::clone(&done);
            let done_b = Arc::clone(&done);
            let flag = Arc::clone(&interleaved);
            let a = tokio::spawn(async move {
                spin_for(Duration::from_millis(80));
                done_a.store(true, Ordering::SeqCst);
            });
            let b = tokio::spawn(async move {
                if !done_b.load(Ordering::SeqCst) {
                    flag.store(true, Ordering::SeqCst);
                }
            });
            a.await.unwrap();
            b.await.unwrap();
            assert!(
                interleaved.load(Ordering::SeqCst),
                "outer Hard runtime must remain healthy after nested block_in_place current_thread fallback"
            );
        });
    }

    // 3. LocalRuntime still rejects Hard with InvalidInput before anything runs.
    let err_local = Builder::new_current_thread()
        .preemption(hard_cfg(5, 10))
        .build_local(LocalOptions::default())
        .unwrap_err();
    assert_eq!(err_local.kind(), ErrorKind::InvalidInput);
}

#[test]
fn hard_current_thread_root_yield_loop_does_not_starve_suspended_task() {
    let rt = Builder::new_current_thread()
        .preemption(with_tight_demotion(hard_cfg(4, 8)))
        .build()
        .unwrap();

    let task_done = Arc::new(AtomicBool::new(false));
    let root_yields = Arc::new(AtomicUsize::new(0));

    rt.block_on(async {
        let done = Arc::clone(&task_done);
        let handle = tokio::spawn(async move {
            spin_for(Duration::from_millis(60));
            done.store(true, Ordering::SeqCst);
        });

        let start = Instant::now();
        while !task_done.load(Ordering::SeqCst) {
            root_yields.fetch_add(1, Ordering::Relaxed);
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "root yield_now loop starved hard-suspended spawned task"
            );
            tokio::task::yield_now().await;
        }

        handle.await.unwrap();
    });

    assert!(task_done.load(Ordering::SeqCst));
    assert!(
        root_yields.load(Ordering::Relaxed) >= 4,
        "root future should interleave while spawned task is hard-suspended"
    );
}

#[test]
#[cfg(target_has_atomic = "64")]
fn hard_runtime_metrics_count_preemptions() {
    // 1. Both MultiThread and CurrentThread report hard preemptions.
    for is_mt in [true, false] {
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .preemption(hard_cfg(2, 6))
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .preemption(hard_cfg(2, 6))
                .build()
                .unwrap()
        };
        let metrics = rt.metrics();

        rt.block_on(async {
            let a = tokio::spawn(async {
                spin_for(Duration::from_millis(80));
            });
            let b = tokio::spawn(async {
                task::yield_now().await;
            });
            a.await.unwrap();
            b.await.unwrap();
        });

        drop(rt);
        assert!(
            metrics.worker_hard_preempt_count(0) > 0,
            "worker_hard_preempt_count should be > 0 after hard suspension (is_mt={is_mt})"
        );
    }

    // 2. Runtime without preemption configured reports 0 for both counters.
    let plain_rt = Builder::new_current_thread().build().unwrap();
    let plain_metrics = plain_rt.metrics();
    plain_rt.block_on(async {
        tokio::spawn(async {
            spin_for(Duration::from_millis(20));
        })
        .await
        .unwrap();
    });
    drop(plain_rt);
    assert_eq!(plain_metrics.worker_soft_preempt_count(0), 0);
    assert_eq!(plain_metrics.worker_hard_preempt_count(0), 0);
}

#[test]
fn hard_current_thread_root_suspended_fairness_at_aligned_event_interval() {
    // Regression test: previously when `event_interval % (poll_cap + 1) == 0`
    // (e.g. 66 and 32) and another spawned task was also suspended, `root_suspended`
    // starved permanently whenever a ready task kept yielding.
    let (done_tx, done_rx) = std::sync::mpsc::channel();

    let t = std::thread::spawn(move || {
        let rt = Builder::new_current_thread()
            .event_interval(66)
            .preemption(
                hard_cfg(2, 6).pacer_config(
                    PacerConfig::for_slice(Duration::from_millis(2))
                        .with_min_budget(Duration::from_millis(2))
                        .with_max_budget(Duration::from_millis(2)),
                ),
            )
            .build()
            .unwrap();
        #[cfg(target_has_atomic = "64")]
        let metrics = rt.metrics();

        let root_done = Arc::new(AtomicBool::new(false));
        let root_done_for_ready = Arc::clone(&root_done);
        let root_done_for_cpu = Arc::clone(&root_done);

        rt.block_on(async move {
            let ready = tokio::spawn(async move {
                while !root_done_for_ready.load(Ordering::Acquire) {
                    task::yield_now().await;
                }
            });
            let cpu_sibling = tokio::spawn(async move {
                while !root_done_for_cpu.load(Ordering::Acquire) {
                    spin_for(Duration::from_millis(12));
                    task::yield_now().await;
                }
            });

            // Let both spawned tasks enter the run queue before the root future
            // spins and gets hard-suspended alongside `cpu_sibling`.
            task::yield_now().await;
            spin_for(Duration::from_millis(80));
            root_done.store(true, Ordering::Release);

            ready.await.unwrap();
            cpu_sibling.await.unwrap();
        });

        drop(rt);
        #[cfg(target_has_atomic = "64")]
        let hard_count = metrics.worker_hard_preempt_count(0);
        #[cfg(not(target_has_atomic = "64"))]
        let hard_count = 1u64;
        let _ = done_tx.send(hard_count);
    });

    let hard_count = done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("root_suspended starved at event_interval=66, poll_cap=32");
    assert!(hard_count > 0, "expected at least one hard preemption");
    t.join().unwrap();
}

#[test]
fn hard_nested_runtime_start_and_drop_inside_preempted_task() {
    let (done_tx, done_rx) = std::sync::mpsc::channel();

    let t = std::thread::spawn(move || {
        let rt = Builder::new_multi_thread()
            .worker_threads(1)
            .preemption(hard_cfg(2, 5))
            .build()
            .unwrap();

        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);

        rt.block_on(async move {
            let sibling = tokio::spawn(async move {
                while !stop_clone.load(Ordering::Acquire) {
                    task::yield_now().await;
                }
            });

            let nested_driver = tokio::spawn(async {
                for i in 0..16u32 {
                    spin_for(Duration::from_millis(3));
                    let nested = if i % 2 == 0 {
                        Builder::new_current_thread()
                            .preemption(hard_cfg(5, 10))
                            .build()
                            .unwrap()
                    } else {
                        Builder::new_multi_thread()
                            .worker_threads(1)
                            .preemption(hard_cfg(5, 10))
                            .build()
                            .unwrap()
                    };
                    nested.shutdown_background();
                }
            });

            nested_driver.await.unwrap();
            stop.store(true, Ordering::Release);
            sibling.await.unwrap();
        });

        drop(rt);
        let _ = done_tx.send(());
    });

    done_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("nested PreemptState start/drop deadlocked Sysmon under hard preemption");
    t.join().unwrap();
}

#[test]
fn hard_block_in_place_enter_guards_and_local_set_schedule_defer_preemption() {
    let other_rt = Builder::new_current_thread().build().unwrap();
    let other_handle = other_rt.handle().clone();

    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(hard_cfg(2, 5))
        .build()
        .unwrap();

    // 1. Guards created via `block_in_place(|| handle.enter() / local.enter())`
    //    must still acquire deferral and hold it until dropped on the worker.
    rt.block_on(async move {
        let handle_for_task = other_handle.clone();
        tokio::spawn(async move {
            let base = defer::depth();
            let enter_guard = task::block_in_place(|| handle_for_task.enter());
            let with_enter = defer::depth();
            assert!(
                with_enter > base,
                "Handle::enter() acquired in block_in_place must defer hard preemption"
            );
            drop(enter_guard);
            // Dropping the guard releases both its runtime `DeferGuard` and
            // compiler `!PreemptGuardFree` deferral, while `block_in_place`
            // may retain a `lost_defer` guard until the poll ends if `Core`
            // was claimed by a replacement worker.
            let after_enter = defer::depth();
            assert!(
                after_enter < with_enter && after_enter <= base + 1,
                "dropping EnterGuard must release its deferral (base={base}, with={with_enter}, after={after_enter})"
            );

            let local = LocalSet::new();
            let base = defer::depth();
            let local_guard = task::block_in_place(|| local.enter());
            let with_local = defer::depth();
            assert!(
                with_local > base,
                "LocalSet::enter() acquired in block_in_place must defer hard preemption"
            );
            drop(local_guard);
            let after_local = defer::depth();
            assert!(
                after_local < with_local && after_local <= base + 1,
                "dropping LocalEnterGuard must release its deferral (base={base}, with={with_local}, after={after_local})"
            );
        })
        .await
        .unwrap();
    });

    // 2. Waking a `LocalSet` task (`Shared::schedule` -> `RcCell::get`) from an
    //    actively hard-preempted worker must not race on `RcCell` / `Rc`.
    let (tx, mut rx) = mpsc::unbounded_channel::<u32>();
    let (wake_tx, wake_rx) = std::sync::mpsc::channel::<u32>();
    let local_thread = std::thread::spawn(move || {
        let ct = Builder::new_current_thread().build().unwrap();
        let local = LocalSet::new();
        ct.block_on(local.run_until(async move {
            let mut sum = 0u32;
            while let Some(v) = rx.recv().await {
                sum = sum.wrapping_add(v);
            }
            let _ = wake_tx.send(sum);
        }));
    });

    let stop = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop);
    rt.block_on(async move {
        let sibling = tokio::spawn(async move {
            while !stop_clone.load(Ordering::Acquire) {
                task::yield_now().await;
            }
        });

        let waker_task = tokio::spawn(async move {
            for i in 0..200u32 {
                tx.send(i).unwrap();
                if i % 10 == 0 {
                    spin_for(Duration::from_millis(2));
                }
            }
            drop(tx);
        });

        waker_task.await.unwrap();
        stop.store(true, Ordering::Release);
        sibling.await.unwrap();
    });

    let sum = wake_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(sum, (0..200u32).sum::<u32>());
    local_thread.join().unwrap();
    drop(rt);
    drop(other_rt);
}

#[test]
fn hard_only_stage_preempts_without_soft_stage() {
    for is_mt in [true, false] {
        // Explicit hard-only monitor: no Soft stage composed at all.
        let cfg = PreemptionConfig::hard(Duration::from_millis(6))
            .tick_interval(Duration::from_millis(1));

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

        let a_done = Arc::new(AtomicBool::new(false));
        let b_ran_before_a = Arc::new(AtomicBool::new(false));

        rt.block_on(async {
            let done_a = Arc::clone(&a_done);
            let done_b = Arc::clone(&a_done);
            let flag = Arc::clone(&b_ran_before_a);

            let a = tokio::spawn(async move {
                spin_for(Duration::from_millis(120));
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

        drop(rt);
        assert!(
            b_ran_before_a.load(Ordering::SeqCst),
            "hard-only stage should preempt CPU loop without any soft stage (is_mt={is_mt})"
        );
        #[cfg(target_has_atomic = "64")]
        {
            assert!(
                metrics.worker_hard_preempt_count(0) > 0,
                "hard-only stage should increment worker_hard_preempt_count (is_mt={is_mt})"
            );
            assert_eq!(
                metrics.worker_soft_preempt_count(0),
                0,
                "hard-only stage must not trigger soft preemption (is_mt={is_mt})"
            );
        }
    }
}

#[test]
fn hard_monitor_composes_with_soft_slot_request() {
    // Hard-only Sysmon monitor alongside explicit cooperative slot requests.
    let cfg = PreemptionConfig::hard(Duration::from_millis(8))
        .tick_interval(Duration::from_millis(1));

    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(cfg)
        .build()
        .unwrap();
    #[cfg(target_has_atomic = "64")]
    let metrics = rt.metrics();

    // 1. Explicit soft slot request handles cooperative yields immediately (0ms spin).
    let soft_interleaved = Arc::new(AtomicBool::new(false));
    let soft_a_done = Arc::new(AtomicBool::new(false));
    rt.block_on(async {
        let done_a = Arc::clone(&soft_a_done);
        let done_b = Arc::clone(&soft_a_done);
        let flag = Arc::clone(&soft_interleaved);
        let a = tokio::spawn(async move {
            request_current_slot();
            for _ in 0..24 {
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
    assert!(soft_interleaved.load(Ordering::SeqCst));

    // 2. Without soft requests, hard-only Sysmon still preempts a CPU loop.
    let hard_interleaved = Arc::new(AtomicBool::new(false));
    let hard_a_done = Arc::new(AtomicBool::new(false));
    rt.block_on(async {
        let done_a = Arc::clone(&hard_a_done);
        let done_b = Arc::clone(&hard_a_done);
        let flag = Arc::clone(&hard_interleaved);
        let a = tokio::spawn(async move {
            spin_for(Duration::from_millis(120));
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

    drop(rt);
    assert!(hard_interleaved.load(Ordering::SeqCst));
    #[cfg(target_has_atomic = "64")]
    {
        assert!(metrics.worker_soft_preempt_count(0) > 0);
        assert!(metrics.worker_hard_preempt_count(0) > 0);
    }
}

#[test]
fn external_slot_registry_drives_hard_preemption_without_tokio_sysmon() {
    let registry = SlotRegistry::with_capacity(2);
    let rt = Builder::new_current_thread()
        .preemption(
            PreemptionConfig::unmonitored_hard(Duration::from_millis(6))
                .registry(registry.clone()),
        )
        .build()
        .unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let stop_mon = Arc::clone(&stop);
    let mon_registry = registry.clone();
    let monitor_thread = std::thread::spawn(move || {
        let mut monitor = Monitor::new(Schedule::hard(Duration::from_millis(6)));
        let mut deliveries = 0usize;
        let mut last = Instant::now();
        while !stop_mon.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
            let now = Instant::now();
            let dt = now.saturating_duration_since(last);
            last = now;
            deliveries += monitor.tick_registry(&mon_registry, dt, ClockMode::Wall, true);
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
            spin_for(Duration::from_millis(120));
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
        "external SlotRegistry monitor should hard-preempt CPU loop without Tokio Sysmon"
    );
    assert!(deliveries >= 1);
}

#[test]
fn hard_suspended_worker_hands_off_stealable_task_to_idle_sibling() {
    let rt = Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .preemption(hard_cfg(2, 4))
        .build()
        .unwrap();

    let migrated = Arc::new(AtomicBool::new(false));
    let migrated_task = Arc::clone(&migrated);

    rt.block_on(async move {
        // Wait briefly with no active tasks so both workers settle into parked
        // state, then wake only one worker on the timer.
        tokio::time::sleep(Duration::from_millis(25)).await;

        let migrated_outer = Arc::clone(&migrated_task);
        let a = tokio::spawn(async move {
            // Ensure this task runs on a worker thread after the sibling parks.
            tokio::time::sleep(Duration::from_millis(25)).await;
            let worker_a_tid = std::thread::current().id();
            let migrated_b = Arc::clone(&migrated_outer);

            // Spawning into an empty LIFO slot does not wake the parked
            // sibling worker. When `a` immediately spins and gets hard-
            // suspended, worker A must demote `b` into its stealable run queue
            // and wake the idle sibling instead of running `b` itself and
            // piling both tasks onto one core.
            let b = tokio::spawn(async move {
                let start = Instant::now();
                while !migrated_b.load(Ordering::Acquire)
                    && start.elapsed() < Duration::from_secs(2)
                {
                    if std::thread::current().id() != worker_a_tid {
                        migrated_b.store(true, Ordering::Release);
                        break;
                    }
                    spin_for(Duration::from_millis(12));
                    task::yield_now().await;
                }
            });

            let start = Instant::now();
            while !migrated_outer.load(Ordering::Acquire)
                && start.elapsed() < Duration::from_secs(2)
            {
                if std::thread::current().id() != worker_a_tid {
                    migrated_outer.store(true, Ordering::Release);
                    break;
                }
                spin_for(Duration::from_millis(12));
                task::yield_now().await;
            }

            b.await.unwrap();
        });

        a.await.unwrap();
    });

    assert!(
        migrated.load(Ordering::Acquire),
        "idle sibling worker should steal ready task from worker holding a hard-suspended task"
    );
}

#[test]
fn hard_mpsc_send_try_recv_and_tx_drop_stress_no_deadlock() {
    for is_mt in [false, true] {
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .enable_time()
                .preemption(hard_cfg(1, 2))
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .enable_time()
                .preemption(hard_cfg(1, 2))
                .build()
                .unwrap()
        };

        rt.block_on(async {
            let stop = Arc::new(AtomicBool::new(false));
            let stop_spin = Arc::clone(&stop);
            let spinner = tokio::spawn(async move {
                while !stop_spin.load(Ordering::Relaxed) {
                    spin_for(Duration::from_millis(4));
                }
            });

            // Repeatedly create channels, flood send/try_recv from multiple
            // concurrent tasks on the same single worker, and drop the final
            // `Tx` under continuous hard preemption to stress `Chan::send`,
            // `Drop for Tx`, and `Rx::try_recv`'s `Busy` parker path.
            for round in 0..40usize {
                let (utx, mut urx) = mpsc::unbounded_channel::<usize>();
                let (btx, mut brx) = mpsc::channel::<usize>(16);

                let mut senders = Vec::new();
                for s in 0..4usize {
                    let utx = utx.clone();
                    let btx = btx.clone();
                    senders.push(tokio::spawn(async move {
                        for i in 0..64usize {
                            let val = round * 1000 + s * 100 + i;
                            utx.send(val).unwrap();
                            btx.send(val).await.unwrap();
                        }
                    }));
                }
                drop(utx);
                drop(btx);

                let u_consumer = tokio::spawn(async move {
                    let mut count = 0usize;
                    loop {
                        match urx.try_recv() {
                            Ok(_) => count += 1,
                            Err(mpsc::error::TryRecvError::Empty) => {
                                if urx.recv().await.is_some() {
                                    count += 1;
                                } else {
                                    break;
                                }
                            }
                            Err(mpsc::error::TryRecvError::Disconnected) => break,
                        }
                    }
                    count
                });

                let b_consumer = tokio::spawn(async move {
                    let mut count = 0usize;
                    loop {
                        match brx.try_recv() {
                            Ok(_) => count += 1,
                            Err(mpsc::error::TryRecvError::Empty) => {
                                if brx.recv().await.is_some() {
                                    count += 1;
                                } else {
                                    break;
                                }
                            }
                            Err(mpsc::error::TryRecvError::Disconnected) => break,
                        }
                    }
                    count
                });

                for s in senders {
                    s.await.unwrap();
                }
                assert_eq!(u_consumer.await.unwrap(), 256);
                assert_eq!(b_consumer.await.unwrap(), 256);
            }

            stop.store(true, Ordering::Relaxed);
            spinner.await.unwrap();
        });
    }
}

#[test]
fn hard_current_thread_single_poll_demotion_does_not_starve_spawned_tasks() {
    let rt = Builder::new_current_thread()
        .preemption(with_tight_demotion(hard_cfg(2, 4)))
        .build()
        .unwrap();

    let hog_done = Arc::new(AtomicBool::new(false));
    let spawned_ran_while_hog_active = Arc::new(AtomicBool::new(false));
    let spawned_ran = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        let hog_done_a = Arc::clone(&hog_done);
        let hog_done_b = Arc::clone(&hog_done);
        let ran_flag = Arc::clone(&spawned_ran);
        let active_flag = Arc::clone(&spawned_ran_while_hog_active);

        let hog = tokio::spawn(async move {
            spin_for(Duration::from_millis(120));
            hog_done_a.store(true, Ordering::SeqCst);
        });

        let spawned = tokio::spawn(async move {
            if !hog_done_b.load(Ordering::SeqCst) {
                active_flag.store(true, Ordering::SeqCst);
            }
            ran_flag.store(true, Ordering::SeqCst);
        });

        // Continuously self-yielding root future: with a 1-poll demotion
        // controller this must alternate with spawned tasks rather than
        // monopolizing the single ready slot between suspended resumes.
        while !spawned_ran.load(Ordering::SeqCst) {
            task::yield_now().await;
        }

        spawned.await.unwrap();
        hog.await.unwrap();
    });

    assert!(
        spawned_ran_while_hog_active.load(Ordering::SeqCst),
        "spawned task must not be starved by a self-yielding root future under 1-poll demotion"
    );
}

#[test]
fn hard_current_thread_drain_wakes_deferred_tasks_for_subsequent_block_on() {
    let rt = Builder::new_current_thread()
        .preemption(hard_cfg(2, 4))
        .build()
        .unwrap();

    let entered = Arc::new(AtomicBool::new(false));
    let after_spin = Arc::new(AtomicBool::new(false));

    // First `block_on`: spawn a task that spins until hard-suspended, then
    // calls `yield_now()` (deferring itself into `Context::defer`) after the
    // root future has already returned and triggered `drain_with_core`.
    #[allow(clippy::async_yields_async)]
    let handle = rt.block_on(async {
        let entered_t = Arc::clone(&entered);
        let after_t = Arc::clone(&after_spin);
        let h = tokio::spawn(async move {
            entered_t.store(true, Ordering::SeqCst);
            spin_for(Duration::from_millis(40));
            after_t.store(true, Ordering::SeqCst);
            task::yield_now().await;
            99usize
        });

        // Yield until `h` has started and been hard-suspended, then exit the
        // root future so `h` finishes its spin and executes `yield_now()`
        // inside `drain_with_core`.
        while !entered.load(Ordering::SeqCst) {
            task::yield_now().await;
        }
        h
    });

    // `run_block_on` must have flushed `Context::defer` into `core.tasks`
    // after `drain_with_core`, so awaiting `handle` in a subsequent `block_on`
    // completes immediately instead of hanging forever.
    assert_eq!(rt.block_on(handle).unwrap(), 99);
}

#[test]
fn hard_current_thread_metrics_flush_and_unhandled_panic_during_drain() {
    // 1. Metrics recorded on a signaled root poll must be flushed to
    //    `WorkerMetrics` when `block_on` returns.
    #[cfg(target_has_atomic = "64")]
    {
        let rt = Builder::new_current_thread()
            .preemption(PreemptionConfig::unmonitored(Duration::from_millis(5)))
            .build()
            .unwrap();
        let metrics = rt.metrics();
        rt.block_on(async {
            request_current_slot();
            coop::consume_budget().await;
            coop::consume_budget().await;
        });
        assert!(
            metrics.worker_soft_preempt_count(0) >= 1,
            "current_thread must submit worker metrics on run_block_on exit"
        );
    }

    // 2. `UnhandledPanic::ShutdownRuntime` triggered by a suspended task
    //    panicking inside `drain_with_core` must propagate cleanly.
    #[cfg(panic = "unwind")]
    {
        let rt = Builder::new_current_thread()
            .unhandled_panic(tokio::runtime::UnhandledPanic::ShutdownRuntime)
            .preemption(hard_cfg(2, 4))
            .build()
            .unwrap();

        let entered = Arc::new(AtomicBool::new(false));
        let res = catch_unwind(AssertUnwindSafe(|| {
            rt.block_on(async {
                let entered_t = Arc::clone(&entered);
                tokio::spawn(async move {
                    entered_t.store(true, Ordering::SeqCst);
                    spin_for(Duration::from_millis(40));
                    panic!("unhandled panic during drain_with_core");
                });
                while !entered.load(Ordering::SeqCst) {
                    task::yield_now().await;
                }
            });
        }));
        assert!(
            res.is_err(),
            "UnhandledPanic::ShutdownRuntime must be checked after drain_with_core"
        );
    }
}

#[test]
fn hard_suspended_stack_cap_bounds_concurrent_suspensions() {
    for is_mt in [false, true] {
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .preemption(hard_cfg(1, 2))
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .preemption(hard_cfg(1, 2))
                .build()
                .unwrap()
        };

        // Spawn 80 (> MAX_SUSPENDED_TASKS_PER_WORKER = 64) non-yielding CPU
        // tasks on a single worker and verify every task completes without
        // unbounded detached-stack allocation.
        let completed = Arc::new(AtomicUsize::new(0));
        rt.block_on(async {
            let mut handles = Vec::with_capacity(80);
            for _ in 0..80 {
                let c = Arc::clone(&completed);
                handles.push(tokio::spawn(async move {
                    spin_for(Duration::from_millis(6));
                    c.fetch_add(1, Ordering::Relaxed);
                }));
            }
            for h in handles {
                h.await.unwrap();
            }
        });
        assert_eq!(completed.load(Ordering::Relaxed), 80);
    }
}

#[test]
fn hard_suspended_spinner_does_not_starve_soft_demoted_task() {
    for is_mt in [false, true] {
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let t = std::thread::spawn(move || {
            let cfg = hard_cfg(1, 3);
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

            rt.block_on(async move {
                let stop = Arc::new(AtomicBool::new(false));
                let stop_spinner = Arc::clone(&stop);
                let spinner = tokio::spawn(async move {
                    while !stop_spinner.load(Ordering::Acquire) {
                        spin_for(Duration::from_millis(2));
                    }
                });

                // Request soft preemption inside `soft_task` so it soft-demotes
                // into `demoted` while `spinner` continuously re-enters
                // `SuspendedQueue` and ready queues become empty.
                let stop_soft = Arc::clone(&stop);
                let soft_task = tokio::spawn(async move {
                    request_current_slot();
                    coop::consume_budget().await;
                    coop::consume_budget().await;
                    stop_soft.store(true, Ordering::Release);
                });

                soft_task.await.unwrap();
                spinner.await.unwrap();
            });
            let _ = done_tx.send(());
        });

        done_rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or_else(|_| {
                panic!("hard-suspended spinner starved soft-demoted task (is_mt={is_mt})")
            });
        t.join().unwrap();
    }
}

#[test]
fn hard_polls_execute_on_native_os_stack_and_block_in_place_replacement_too() {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::thread::ThreadId;

    // 1. CurrentThread: polls execute directly on the calling thread's native
    // OS stack ("Stack #0") below `outer_sp`, fall back to detached stacks when
    // another task is hard-suspended on Stack #0, and reclaim Stack #0 once it
    // finishes.
    let ct_handle = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let outer_marker = 0_u64;
            let outer_sp = (&raw const outer_marker).addr();

            let rt = Builder::new_current_thread()
                .preemption(hard_cfg(2, 5))
                .build()
                .unwrap();

            rt.block_on(async {
                let first_sp = tokio::spawn(async {
                    let local = 0_u64;
                    (&raw const local).addr()
                })
                .await
                .unwrap();
                assert!(
                    first_sp < outer_sp && outer_sp - first_sp < 256 * 1024,
                    "current_thread task should poll on native OS stack: outer={outer_sp:#x} poll={first_sp:#x}"
                );

                // Hold Stack #0 occupied by spinning `hog` until `sibling`
                // runs; `sibling` must fall back to a detached stack, and once
                // `hog` completes Stack #0 must be reclaimed.
                let sibling_ran = Arc::new(AtomicBool::new(false));
                let sibling_ran_hog = Arc::clone(&sibling_ran);
                let sibling_ran_sib = Arc::clone(&sibling_ran);
                let hog = tokio::spawn(async move {
                    let start = Instant::now();
                    while !sibling_ran_hog.load(Ordering::Acquire) {
                        assert!(
                            start.elapsed() < Duration::from_secs(5),
                            "hog was not hard-preempted to let sibling run"
                        );
                        std::hint::spin_loop();
                    }
                });
                let sibling = tokio::spawn(async move {
                    let local = 0_u64;
                    let sp = (&raw const local).addr();
                    sibling_ran_sib.store(true, Ordering::Release);
                    sp
                });
                let ((), sibling_sp) = (hog.await.unwrap(), sibling.await.unwrap());
                assert!(sibling_ran.load(Ordering::Acquire));
                assert!(
                    sibling_sp > outer_sp || outer_sp - sibling_sp > 256 * 1024,
                    "overlapping sibling should fall back to detached stack: outer={outer_sp:#x} sibling={sibling_sp:#x}"
                );

                let reclaimed_sp = tokio::spawn(async {
                    let local = 0_u64;
                    (&raw const local).addr()
                })
                .await
                .unwrap();
                assert!(
                    reclaimed_sp < outer_sp && outer_sp - reclaimed_sp < 256 * 1024,
                    "current_thread should reclaim native OS stack: outer={outer_sp:#x} poll={reclaimed_sp:#x}"
                );
            });
        })
        .unwrap();
    ct_handle.join().unwrap();

    // 2. MultiThread (including a `block_in_place` replacement worker thread):
    // both initial workers and replacement workers enter via `Backend::run` and
    // execute polls on their own native OS stacks ("Stack #0").
    let thread_stacks: Arc<Mutex<HashMap<ThreadId, usize>>> = Arc::new(Mutex::new(HashMap::new()));
    let thread_stacks_hook = Arc::clone(&thread_stacks);

    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .thread_stack_size(2 * 1024 * 1024)
        .on_thread_start(move || {
            let marker = 0_u64;
            let sp = (&raw const marker).addr();
            thread_stacks_hook
                .lock()
                .unwrap()
                .insert(std::thread::current().id(), sp);
        })
        .preemption(hard_cfg(2, 5))
        .build()
        .unwrap();

    rt.block_on(async {
        let (initial_tid, initial_sp) = tokio::spawn(async {
            let local = 0_u64;
            (std::thread::current().id(), (&raw const local).addr())
        })
        .await
        .unwrap();
        let initial_outer_sp = *thread_stacks
            .lock()
            .unwrap()
            .get(&initial_tid)
            .expect("initial worker thread recorded in on_thread_start");
        assert!(
            initial_sp < initial_outer_sp && initial_outer_sp - initial_sp < 256 * 1024,
            "multi_thread initial worker should poll on native OS stack: outer={initial_outer_sp:#x} poll={initial_sp:#x}"
        );

        // Hold the initial worker inside `block_in_place` so Tokio spawns a
        // replacement worker thread for the core, then spawn a task from inside
        // `block_in_place` so it can only run on the replacement worker and
        // verify the replacement worker also enters via `Backend::run` with
        // Stack #0.
        let handle = tokio::runtime::Handle::current();
        let (replacement_tid, replacement_sp) = tokio::spawn(async move {
            tokio::task::block_in_place(move || {
                let (tx, rx) = std::sync::mpsc::channel();
                handle.spawn(async move {
                    let local = 0_u64;
                    let info = (std::thread::current().id(), (&raw const local).addr());
                    let _ = tx.send(info);
                });
                rx.recv_timeout(Duration::from_secs(5))
                    .expect("replacement worker should run task spawned during block_in_place")
            })
        })
        .await
        .unwrap();

        assert_ne!(
            replacement_tid, initial_tid,
            "expected a distinct replacement worker thread"
        );
        let replacement_outer_sp = *thread_stacks
            .lock()
            .unwrap()
            .get(&replacement_tid)
            .expect("replacement worker thread recorded in on_thread_start");
        assert!(
            replacement_sp < replacement_outer_sp
                && replacement_outer_sp - replacement_sp < 256 * 1024,
            "replacement worker should poll on native OS stack: outer={replacement_outer_sp:#x} poll={replacement_sp:#x}"
        );
    });

    // 3. Small worker thread stack (< default 256 KiB StackConfig headroom):
    // gracefully falls back to detached StackPool stacks and still preempts.
    let small_stacks: Arc<Mutex<HashMap<ThreadId, usize>>> = Arc::new(Mutex::new(HashMap::new()));
    let small_stacks_hook = Arc::clone(&small_stacks);
    let small_rt = Builder::new_multi_thread()
        .worker_threads(1)
        .thread_stack_size(128 * 1024)
        .on_thread_start(move || {
            let marker = 0_u64;
            let sp = (&raw const marker).addr();
            small_stacks_hook
                .lock()
                .unwrap()
                .insert(std::thread::current().id(), sp);
        })
        .preemption(hard_cfg(2, 5))
        .build()
        .unwrap();
    small_rt.block_on(async {
        let (tid, small_sp) = tokio::spawn(async {
            spin_for(Duration::from_millis(30));
            let local = 0_u64;
            (std::thread::current().id(), (&raw const local).addr())
        })
        .await
        .unwrap();
        let small_outer_sp = *small_stacks
            .lock()
            .unwrap()
            .get(&tid)
            .expect("small-stack worker recorded in on_thread_start");
        assert!(
            small_sp > small_outer_sp || small_outer_sp - small_sp > 128 * 1024,
            "undersized worker stack should fall back to detached stack: outer={small_outer_sp:#x} poll={small_sp:#x}"
        );
    });
}

#[test]
fn hard_suspended_queue_depth_and_fallback_metrics() {
    for is_mt in [false, true] {
        let rt = if is_mt {
            Builder::new_multi_thread()
                .worker_threads(1)
                .preemption(hard_cfg(2, 5))
                .build()
                .unwrap()
        } else {
            Builder::new_current_thread()
                .preemption(hard_cfg(2, 5))
                .build()
                .unwrap()
        };
        let metrics = rt.metrics();
        assert_eq!(metrics.worker_suspended_queue_depth(0), 0);
        #[cfg(target_has_atomic = "64")]
        assert_eq!(metrics.worker_hard_preempt_fallback_count(0), 0);

        let observed_suspended = Arc::new(AtomicUsize::new(0));
        let observed_clone = Arc::clone(&observed_suspended);
        let metrics_clone = metrics.clone();

        rt.block_on(async move {
            let sibling_ran = Arc::new(AtomicBool::new(false));
            let sibling_ran_hog = Arc::clone(&sibling_ran);
            let sibling_ran_sib = Arc::clone(&sibling_ran);

            let hog = tokio::spawn(async move {
                let start = Instant::now();
                while !sibling_ran_hog.load(Ordering::Acquire) {
                    assert!(
                        start.elapsed() < Duration::from_secs(5),
                        "hog was not hard-preempted to let sibling observe suspended depth"
                    );
                    std::hint::spin_loop();
                }
            });
            let sibling = tokio::spawn(async move {
                let depth = metrics_clone.worker_suspended_queue_depth(0);
                observed_clone.store(depth, Ordering::SeqCst);
                sibling_ran_sib.store(true, Ordering::Release);
            });

            hog.await.unwrap();
            sibling.await.unwrap();
        });

        assert!(
            observed_suspended.load(Ordering::SeqCst) >= 1,
            "expected non-zero worker_suspended_queue_depth while hog was suspended (is_mt={is_mt})"
        );
        assert_eq!(metrics.worker_suspended_queue_depth(0), 0);
        #[cfg(target_has_atomic = "64")]
        assert_eq!(metrics.worker_hard_preempt_fallback_count(0), 0);
    }

    let plain_rt = Builder::new_current_thread().build().unwrap();
    assert_eq!(plain_rt.metrics().worker_suspended_queue_depth(0), 0);
    #[cfg(target_has_atomic = "64")]
    assert_eq!(plain_rt.metrics().worker_hard_preempt_fallback_count(0), 0);
}

#[test]
fn hard_nested_current_thread_fallback_increments_fallback_metric() {
    let outer = Builder::new_multi_thread()
        .worker_threads(1)
        .preemption(PreemptionConfig::hard(Duration::from_millis(5)))
        .build()
        .unwrap();

    outer.block_on(async {
        tokio::spawn(async {
            task::block_in_place(|| {
                let inner = Builder::new_current_thread()
                    .preemption(PreemptionConfig::hard(Duration::from_millis(5)))
                    .build()
                    .unwrap();
                let metrics = inner.metrics();
                #[cfg(target_has_atomic = "64")]
                assert_eq!(metrics.worker_hard_preempt_fallback_count(0), 0);

                let out = inner.block_on(async { 7_u32 });
                assert_eq!(out, 7);

                #[cfg(target_has_atomic = "64")]
                assert_eq!(
                    metrics.worker_hard_preempt_fallback_count(0),
                    1,
                    "nested Hard current_thread block_on inside multi_thread block_in_place should count soft fallback"
                );
            });
        })
        .await
        .unwrap();
    });
}

#[test]
fn hard_preset_does_not_spuriously_preempt_idle_sibling_for_pinned_suspended_task() {
    // Deliberately no I/O or timer driver: when worker X holds a pinned
    // hard-suspended task and 0 stealable tasks exist, idle-queue sibling
    // worker Y must not be preempted by `PreemptionConfig::hard`.
    let rt = Builder::new_multi_thread()
        .worker_threads(2)
        .preemption(PreemptionConfig::hard(Duration::from_millis(4)))
        .build()
        .unwrap();
    let metrics = rt.metrics();

    let stop = Arc::new(AtomicBool::new(false));

    rt.block_on(async {
        // 3 non-yielding tasks across 2 workers: one worker ends up alternating
        // 2 tasks (maintaining suspended_queue_depth >= 1), while the other
        // worker runs 1 task with 0 stealable and 0 suspended tasks of its own.
        let mut handles = Vec::new();
        for _ in 0..3 {
            let stop = Arc::clone(&stop);
            handles.push(tokio::spawn(async move {
                while !stop.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
            }));
        }

        // Wait until one worker holds a pinned hard-suspended task while all
        // stealable queues are drained.
        let wait_start = Instant::now();
        let mut suspended_worker = None;
        while wait_start.elapsed() < Duration::from_secs(3) {
            let d0 = metrics.worker_suspended_queue_depth(0);
            let d1 = metrics.worker_suspended_queue_depth(1);
            if (d0 > 0) ^ (d1 > 0) {
                suspended_worker = Some(if d0 > 0 { 0 } else { 1 });
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }

        let owner = suspended_worker.expect("expected one worker to hold a hard-suspended task");
        let sibling = 1 - owner;

        // Wait briefly for any in-flight preemption on `sibling` from initial
        // startup to settle, then snapshot both workers' hard_preempt_count.
        std::thread::sleep(Duration::from_millis(15));
        #[cfg(target_has_atomic = "64")]
        let (owner_before, sibling_before) = (
            metrics.worker_hard_preempt_count(owner),
            metrics.worker_hard_preempt_count(sibling),
        );

        std::thread::sleep(Duration::from_millis(60));

        #[cfg(target_has_atomic = "64")]
        let (owner_after, sibling_after) = (
            metrics.worker_hard_preempt_count(owner),
            metrics.worker_hard_preempt_count(sibling),
        );

        stop.store(true, Ordering::Release);
        for h in handles {
            h.await.unwrap();
        }

        #[cfg(target_has_atomic = "64")]
        {
            assert!(
                owner_after > owner_before,
                "owner worker {owner} with pinned suspended task should continue alternating (before={owner_before}, after={owner_after})"
            );
            assert_eq!(
                sibling_after, sibling_before,
                "idle-queue sibling worker {sibling} must not be spuriously hard-preempted (before={sibling_before}, after={sibling_after})"
            );
        }
    });
}

#[test]
fn hard_unmodified_std_sync_stress_no_deadlock() {
    use std::sync::{Mutex, OnceLock, RwLock};

    let rt = Builder::new_current_thread()
        .preemption(hard_cfg(1, 2))
        .build()
        .unwrap();

    let mutex = Arc::new(Mutex::new(0_u64));
    let rw = Arc::new(RwLock::new(0_u64));
    let once = Arc::new(OnceLock::new());

    rt.block_on(async {
        let mut handles = Vec::new();
        for id in 0..4_u64 {
            let mutex = Arc::clone(&mutex);
            let rw = Arc::clone(&rw);
            let once = Arc::clone(&once);
            handles.push(tokio::spawn(async move {
                let init_val = *once.get_or_init(|| {
                    spin_for(Duration::from_millis(6));
                    42_u64
                });
                assert_eq!(init_val, 42);

                for round in 0..10_u64 {
                    {
                        let mut g = mutex.lock().unwrap();
                        spin_for(Duration::from_millis(3));
                        *g += 1;
                    }
                    if (id + round) % 2 == 0 {
                        let mut w = rw.write().unwrap();
                        spin_for(Duration::from_millis(3));
                        *w += 1;
                    } else {
                        let r = rw.read().unwrap();
                        spin_for(Duration::from_millis(2));
                        std::hint::black_box(*r);
                    }
                }
            }));
        }

        for h in handles {
            h.await.unwrap();
        }
    });

    assert_eq!(*mutex.lock().unwrap(), 40);
    assert_eq!(*rw.read().unwrap(), 20);
    assert_eq!(*once.get().unwrap(), 42);
}

#[test]
fn hard_multi_worker_suspended_balance_and_interactive_progress() {
    use std::collections::HashSet;
    use std::sync::Mutex;

    const WORKERS: usize = 4;
    const HEAVY_TASKS: usize = 16;
    const SHORT_TASKS: usize = 24;

    let rt = Builder::new_multi_thread()
        .worker_threads(WORKERS)
        .enable_time()
        .preemption(
            PreemptionConfig::hard(Duration::from_millis(3))
                .tick_interval(Duration::from_millis(1)),
        )
        .build()
        .unwrap();

    let metrics = rt.metrics();
    let heavy_workers = Arc::new(Mutex::new(HashSet::new()));
    let heavy_started = Arc::new(AtomicUsize::new(0));
    let heavy_done = Arc::new(AtomicUsize::new(0));
    let short_before_heavy_done = Arc::new(AtomicUsize::new(0));
    let sampler_stop = Arc::new(AtomicBool::new(false));

    let sampler_metrics = metrics.clone();
    let sampler_stop_bg = Arc::clone(&sampler_stop);
    let sampler = std::thread::spawn(move || {
        let mut peaks = [0_usize; WORKERS];
        while !sampler_stop_bg.load(Ordering::Acquire) {
            for (w, peak) in peaks.iter_mut().enumerate() {
                *peak = (*peak).max(sampler_metrics.worker_suspended_queue_depth(w));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        peaks
    });

    rt.block_on(async {
        let mut heavy_handles = Vec::with_capacity(HEAVY_TASKS);
        for _ in 0..HEAVY_TASKS {
            let heavy_workers = Arc::clone(&heavy_workers);
            let heavy_started = Arc::clone(&heavy_started);
            let heavy_done = Arc::clone(&heavy_done);
            heavy_handles.push(tokio::spawn(async move {
                heavy_workers
                    .lock()
                    .unwrap()
                    .insert(std::thread::current().id());
                heavy_started.fetch_add(1, Ordering::AcqRel);
                spin_for(Duration::from_millis(25));
                heavy_done.fetch_add(1, Ordering::AcqRel);
            }));
        }

        // Wait until all workers are engaged with heavy work, then inject a
        // burst of short interactive tasks.
        let wait_start = Instant::now();
        while heavy_started.load(Ordering::Acquire) < WORKERS
            && wait_start.elapsed() < Duration::from_secs(2)
        {
            tokio::task::yield_now().await;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;

        let mut short_handles = Vec::with_capacity(SHORT_TASKS);
        for _ in 0..SHORT_TASKS {
            let heavy_done = Arc::clone(&heavy_done);
            let short_before_heavy_done = Arc::clone(&short_before_heavy_done);
            short_handles.push(tokio::spawn(async move {
                if heavy_done.load(Ordering::Acquire) < HEAVY_TASKS {
                    short_before_heavy_done.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }

        for h in short_handles {
            h.await.unwrap();
        }
        for h in heavy_handles {
            h.await.unwrap();
        }
    });

    sampler_stop.store(true, Ordering::Release);
    let peaks = sampler.join().unwrap();

    #[cfg(target_has_atomic = "64")]
    {
        let total_hard: u64 = (0..WORKERS)
            .map(|w| metrics.worker_hard_preempt_count(w))
            .sum();
        assert!(
            total_hard > 0,
            "expected real hard preemptions across multi-worker heavy wave"
        );
    }

    let distinct_workers = heavy_workers.lock().unwrap().len();
    assert_eq!(
        distinct_workers, WORKERS,
        "all {WORKERS} workers should execute heavy tasks (observed {distinct_workers}, peaks={peaks:?})"
    );
    let max_peak = *peaks.iter().max().unwrap();
    assert!(
        max_peak <= tokio::runtime::preempt::DEFAULT_SUSPENDED_CAP.get(),
        "worker exceeded default suspended cap: peaks={peaks:?}"
    );
    assert!(
        short_before_heavy_done.load(Ordering::Relaxed) >= SHORT_TASKS / 2,
        "interactive tasks should complete while heavy tasks remain active (completed_early={})",
        short_before_heavy_done.load(Ordering::Relaxed)
    );
}

#[test]
fn hard_current_thread_woken_root_not_starved_after_resume_completion() {
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    struct SelfWakingSpin {
        stop: Arc<AtomicBool>,
        polls: Arc<AtomicUsize>,
        slice: Duration,
    }

    impl Future for SelfWakingSpin {
        type Output = ();

        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
            if self.stop.load(Ordering::Acquire) {
                return Poll::Ready(());
            }
            // Spin ~1.5x quantum so each ready poll hard-suspends once
            // (`ReadyHardSuspended`) and finishes cleanly on its first resume
            // without setting `poll_driver = true`.
            spin_for(self.slice);
            self.polls.fetch_add(1, Ordering::AcqRel);
            if self.stop.load(Ordering::Acquire) {
                return Poll::Ready(());
            }
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }

    let rt = Builder::new_current_thread()
        .enable_all()
        .preemption(
            PreemptionConfig::hard(Duration::from_millis(2))
                .tick_interval(Duration::from_millis(1))
                .retry_interval(Duration::from_millis(1)),
        )
        .build()
        .unwrap();

    let metrics = rt.metrics();
    let stop = Arc::new(AtomicBool::new(false));
    let polls = Arc::new(AtomicUsize::new(0));
    let (urgent_tx, mut urgent_rx) = mpsc::unbounded_channel::<usize>();
    let (ack_tx, ack_rx) = std::sync::mpsc::channel::<usize>();

    let stop_bg = Arc::clone(&stop);
    let polls_bg = Arc::clone(&polls);
    let metrics_bg = metrics.clone();
    let driver = std::thread::spawn(move || {
        let wait_start = Instant::now();
        while polls_bg.load(Ordering::Acquire) < 2 && wait_start.elapsed() < Duration::from_secs(2)
        {
            std::thread::sleep(Duration::from_millis(1));
        }

        let mut max_polls_per_probe = 0usize;
        for _ in 0..6 {
            std::thread::sleep(Duration::from_millis(3));
            let before = polls_bg.load(Ordering::Acquire);
            if urgent_tx.send(before).is_err() {
                break;
            }
            let delta = ack_rx.recv().unwrap();
            max_polls_per_probe = max_polls_per_probe.max(delta);
        }
        stop_bg.store(true, Ordering::Release);
        (max_polls_per_probe, metrics_bg)
    });

    rt.block_on(async {
        let bg = tokio::spawn(SelfWakingSpin {
            stop: Arc::clone(&stop),
            polls: Arc::clone(&polls),
            slice: Duration::from_millis(3),
        });

        while let Some(before) = urgent_rx.recv().await {
            let after = polls.load(Ordering::Acquire);
            let _ = ack_tx.send(after.saturating_sub(before));
        }
        bg.await.unwrap();
    });

    let (max_polls_per_probe, _) = driver.join().unwrap();
    #[cfg(target_has_atomic = "64")]
    assert!(
        metrics.worker_hard_preempt_count(0) > 0,
        "expected hard preemptions on self-waking spinner"
    );
    // Before fixing `block_on.rs`, a woken root could be starved for up to
    // `event_interval` (61) full spawned-task polls after a clean resume.
    assert!(
        max_polls_per_probe <= 8,
        "woken block_on root was starved for {max_polls_per_probe} spawned polls"
    );
}

#[test]
fn hard_multi_thread_polls_io_driver_during_ready_window_with_suspended_hog() {
    const WORKERS: usize = 2;
    const CONNS: usize = 2;
    const RPCS_PER_CONN: usize = 40;

    let rt = Builder::new_multi_thread()
        .worker_threads(WORKERS)
        .enable_all()
        .preemption(
            PreemptionConfig::hard(Duration::from_millis(4))
                .tick_interval(Duration::from_millis(1))
                .retry_interval(Duration::from_millis(1)),
        )
        .build()
        .unwrap();

    let metrics = rt.metrics();
    let stop = Arc::new(AtomicBool::new(false));

    let (total_rpcs, hard_during) = rt.block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let mut clients = Vec::with_capacity(CONNS);
        let mut servers = Vec::with_capacity(CONNS);
        for _ in 0..CONNS {
            let connect = TcpStream::connect(addr);
            let accept = listener.accept();
            let (client, server) = tokio::join!(connect, accept);
            let client = client.unwrap();
            let (mut server, _) = server.unwrap();
            let _ = client.set_nodelay(true);
            let _ = server.set_nodelay(true);
            clients.push(client);
            servers.push(tokio::spawn(async move {
                let mut buf = [0u8; 32];
                while server.read_exact(&mut buf).await.is_ok() {
                    if server.write_all(&buf).await.is_err() {
                        break;
                    }
                }
            }));
        }

        let mut hogs = Vec::with_capacity(WORKERS);
        for _ in 0..WORKERS {
            let stop = Arc::clone(&stop);
            hogs.push(tokio::spawn(async move {
                while !stop.load(Ordering::Relaxed) {
                    spin_for(Duration::from_millis(20));
                    tokio::task::yield_now().await;
                }
            }));
        }

        // Wait until hard preemption is actively suspending the hogs.
        let wait_start = Instant::now();
        while wait_start.elapsed() < Duration::from_secs(2) {
            #[cfg(target_has_atomic = "64")]
            {
                let h: u64 = (0..WORKERS)
                    .map(|w| metrics.worker_hard_preempt_count(w))
                    .sum();
                if h >= 2 {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }

        #[cfg(target_has_atomic = "64")]
        let hard_before: u64 = (0..WORKERS)
            .map(|w| metrics.worker_hard_preempt_count(w))
            .sum();
        #[cfg(not(target_has_atomic = "64"))]
        let hard_before: u64 = 0;

        let mut client_tasks = Vec::with_capacity(CONNS);
        for mut client in clients {
            client_tasks.push(tokio::spawn(async move {
                let payload = [0xABu8; 32];
                let mut buf = [0u8; 32];
                for _ in 0..RPCS_PER_CONN {
                    client.write_all(&payload).await.unwrap();
                    client.read_exact(&mut buf).await.unwrap();
                    assert_eq!(buf, payload);
                }
                RPCS_PER_CONN
            }));
        }

        let mut total_rpcs = 0usize;
        for h in client_tasks {
            total_rpcs += h.await.unwrap();
        }

        #[cfg(target_has_atomic = "64")]
        let hard_after: u64 = (0..WORKERS)
            .map(|w| metrics.worker_hard_preempt_count(w))
            .sum();
        #[cfg(not(target_has_atomic = "64"))]
        let hard_after: u64 = 0;

        stop.store(true, Ordering::Relaxed);
        for h in hogs {
            h.await.unwrap();
        }
        for s in servers {
            let _ = s.await;
        }
        (total_rpcs, hard_after.saturating_sub(hard_before))
    });

    assert_eq!(total_rpcs, CONNS * RPCS_PER_CONN);
    // Without polling the I/O driver before `Action::Resume` during a ready
    // window, each loopback half-RTT stalls for a full hog resume, driving
    // `hard_during` to ~1-2x `total_rpcs` (~80-160). With the fix, a single
    // 4 ms ready window completes many RPCs per hard preemption.
    assert!(
        hard_during < (total_rpcs as u64) / 2,
        "expected multiple TCP RPCs per hard preemption during ready windows, got {total_rpcs} RPCs across {hard_during} hard preempts"
    );
}
