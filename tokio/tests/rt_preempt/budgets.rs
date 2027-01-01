use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tokio::runtime::{Builder, Runtime};
use tokio::sync::Notify;

use crate::spin_cpu;

#[test]
fn preempt_task_budget_inheritance_and_cross_runtime_isolation() {
    // 1-worker no-driver runtimes with slice = 3ms (tick = 750us, Bulk = 128
    // ticks = 96ms). Each backlog hog runs 1.5ms (< slice, no preemption), so
    // an Interactive probe jumps ahead via the inject queue while a Bulk probe
    // queues behind all backlog hogs in the Bulk FIFO.
    let build_single = || {
        Builder::new_multi_thread()
            .worker_threads(1)
            .enable_preempt(Duration::from_millis(3))
            .preempt_max_threads(8)
            .build()
            .expect("build single-worker preempt rt")
    };

    const HOGS: usize = 20;

    fn arm_bulk_backlog(
        rt: &Runtime,
        gate: &Arc<Notify>,
    ) -> (Arc<AtomicUsize>, Vec<tokio::task::JoinHandle<()>>) {
        let parked = Arc::new(AtomicUsize::new(0));
        let completed = Arc::new(AtomicUsize::new(0));
        let parked_parent = Arc::clone(&parked);
        let completed_parent = Arc::clone(&completed);
        let gate_parent = Arc::clone(gate);

        let handles = rt.block_on(async move {
            tokio::spawn(async move {
                // Accrue ~240 ticks (~180ms, well above Bulk's 128 ticks) so
                // inherited Bulk children stay Bulk even across sibling setup
                // steps before being woken.
                let _ = black_box(spin_cpu(Duration::from_millis(180)));
                tokio::task::yield_now().await;

                let mut children = Vec::with_capacity(HOGS);
                for _ in 0..HOGS {
                    let gate = Arc::clone(&gate_parent);
                    let parked = Arc::clone(&parked_parent);
                    let completed = Arc::clone(&completed_parent);
                    children.push(tokio::spawn(async move {
                        let notified = gate.notified();
                        tokio::pin!(notified);
                        notified.as_mut().enable();
                        parked.fetch_add(1, Ordering::Release);
                        notified.await;
                        let _ = black_box(spin_cpu(Duration::from_millis(1)));
                        completed.fetch_add(1, Ordering::Release);
                    }));
                }
                children
            })
            .await
            .expect("backlog spawner completed")
        });

        while parked.load(Ordering::Acquire) < HOGS {
            std::thread::yield_now();
        }
        (completed, handles)
    }

    let rt1 = build_single();
    let rt2 = build_single();

    // 1. Same-runtime spawn from a demoted Bulk task inherits Bulk and queues
    //    behind existing Bulk hogs on the same runtime.
    {
        let gate = Arc::new(Notify::new());
        let (completed, hogs) = arm_bulk_backlog(&rt2, &gate);
        let gate_task = Arc::clone(&gate);
        let completed_task = Arc::clone(&completed);

        let seen = rt2.block_on(async move {
            tokio::spawn(async move {
                let _ = black_box(spin_cpu(Duration::from_millis(120)));
                tokio::task::yield_now().await;
                gate_task.notify_waiters();
                tokio::spawn(async move { completed_task.load(Ordering::Acquire) })
                    .await
                    .expect("same-runtime child")
            })
            .await
            .expect("same-runtime demoted parent")
        });
        rt2.block_on(async move {
            for hog in hogs {
                hog.await.expect("hog completed");
            }
        });
        assert!(
            seen >= HOGS - 2,
            "expected same-runtime child of Bulk parent to inherit Bulk and queue behind hogs, saw {seen}/{HOGS}"
        );
    }

    // 2. Cross-runtime `rt2.handle().spawn(...)` and `rt2.handle().enter()` +
    //    `tokio::spawn(...)` from a Bulk task on `rt1` must NOT inherit `rt1`'s
    //    demotion onto `rt2`.
    for use_enter in [false, true] {
        let gate = Arc::new(Notify::new());
        let (completed, hogs) = arm_bulk_backlog(&rt2, &gate);
        let rt2_handle = rt2.handle().clone();
        let gate_task = Arc::clone(&gate);
        let completed_task = Arc::clone(&completed);

        let seen = rt1.block_on(async move {
            tokio::spawn(async move {
                let _ = black_box(spin_cpu(Duration::from_millis(120)));
                tokio::task::yield_now().await;
                gate_task.notify_waiters();
                let child = if use_enter {
                    let _enter = rt2_handle.enter();
                    tokio::spawn(async move { completed_task.load(Ordering::Acquire) })
                } else {
                    rt2_handle.spawn(async move { completed_task.load(Ordering::Acquire) })
                };
                child.await.expect("cross-runtime probe")
            })
            .await
            .expect("rt1 demoted task")
        });
        rt2.block_on(async move {
            for hog in hogs {
                hog.await.expect("hog completed");
            }
        });
        assert!(
            seen < HOGS / 2,
            "cross-runtime spawn (enter={use_enter}) leaked Bulk budget onto rt2: saw {seen}/{HOGS} hogs finish first"
        );
    }

    // 3. `block_in_place` inside a Bulk task on `rt1` clears the inherited
    //    budget scope (so spawns inside it are Interactive) and restores the
    //    outer Bulk scope on exit.
    {
        let gate_bip = Arc::new(Notify::new());
        let (completed_bip, hogs_bip) = arm_bulk_backlog(&rt1, &gate_bip);
        let gate_after = Arc::new(Notify::new());
        let (completed_after, hogs_after) = arm_bulk_backlog(&rt1, &gate_after);

        let rt1_handle = rt1.handle().clone();
        let gate_bip_task = Arc::clone(&gate_bip);
        let completed_bip_task = Arc::clone(&completed_bip);
        let gate_after_task = Arc::clone(&gate_after);
        let completed_after_task = Arc::clone(&completed_after);

        let (seen_in_bip, seen_after_bip) = rt1.block_on(async move {
            tokio::spawn(async move {
                let _ = black_box(spin_cpu(Duration::from_millis(120)));
                tokio::task::yield_now().await;

                // Spawn inside `block_in_place`: must not inherit Bulk.
                let bip_child = tokio::task::block_in_place(|| {
                    gate_bip_task.notify_waiters();
                    rt1_handle.spawn(async move { completed_bip_task.load(Ordering::Acquire) })
                });
                let in_bip = bip_child.await.expect("block_in_place child");
                for hog in hogs_bip {
                    hog.await.expect("bip hog completed");
                }

                // Spawn immediately after `block_in_place` in the same poll:
                // outer Bulk budget scope must be restored on guard drop.
                tokio::task::block_in_place(|| {});
                gate_after_task.notify_waiters();
                let after_child =
                    tokio::spawn(async move { completed_after_task.load(Ordering::Acquire) });
                let after_bip = after_child.await.expect("post-block_in_place child");
                for hog in hogs_after {
                    hog.await.expect("after hog completed");
                }

                (in_bip, after_bip)
            })
            .await
            .expect("rt1 block_in_place parent")
        });

        assert!(
            seen_in_bip < HOGS / 2,
            "spawn inside block_in_place leaked outer Bulk budget: saw {seen_in_bip}/{HOGS} hogs finish first"
        );
        assert!(
            seen_after_bip >= HOGS - 2,
            "outer Bulk budget scope was not restored after block_in_place: saw {seen_after_bip}/{HOGS}"
        );
    }

    // 4. `FairGroup::spawn` from inside a demoted task resets budget cleanly.
    {
        let group = rt1.create_fair_group(500).expect("fair group");
        let val = rt1.block_on(async move {
            tokio::spawn(async move {
                let _ = black_box(spin_cpu(Duration::from_millis(120)));
                tokio::task::yield_now().await;
                group.spawn(async { 99_usize }).await.expect("group child")
            })
            .await
            .expect("demoted group spawner")
        });
        assert_eq!(val, 99);
    }
}

#[test]
fn preempt_idle_decay_recovers_after_full_runtime_idle() {
    // 1-worker preemptive runtime with slice = 2ms (tick = 500us, Bulk = 128
    // ticks = 64ms, decay_divisor = 8 -> 16ms idle decays 4 ticks = 2ms service).
    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .enable_preempt(Duration::from_millis(2))
        .preempt_max_threads(8)
        .build()
        .expect("build single-worker preempt rt");

    const HOGS: usize = 24;
    let wake_hogs = Arc::new(Notify::new());
    let wake_target = Arc::new(Notify::new());
    let hogs_parked = Arc::new(AtomicUsize::new(0));
    let target_parked = Arc::new(AtomicBool::new(false));
    let completed_hogs = Arc::new(AtomicUsize::new(0));

    // 1. Spawn a deep-Bulk backlog (~560 ticks) that remains Bulk even after
    //    the full-runtime idle window.
    let wake_hogs_parent = Arc::clone(&wake_hogs);
    let hogs_parked_parent = Arc::clone(&hogs_parked);
    let completed_hogs_parent = Arc::clone(&completed_hogs);
    let hog_handles = rt.block_on(async move {
        tokio::spawn(async move {
            let _ = black_box(spin_cpu(Duration::from_millis(280)));
            tokio::task::yield_now().await;

            let mut children = Vec::with_capacity(HOGS);
            for _ in 0..HOGS {
                let wake = Arc::clone(&wake_hogs_parent);
                let parked = Arc::clone(&hogs_parked_parent);
                let completed = Arc::clone(&completed_hogs_parent);
                children.push(tokio::spawn(async move {
                    let notified = wake.notified();
                    tokio::pin!(notified);
                    notified.as_mut().enable();
                    parked.fetch_add(1, Ordering::Release);
                    notified.await;
                    let _ = black_box(spin_cpu(Duration::from_millis(1)));
                    completed.fetch_add(1, Ordering::Release);
                }));
            }
            children
        })
        .await
        .expect("hog backlog parent")
    });
    while hogs_parked.load(Ordering::Acquire) < HOGS {
        std::thread::yield_now();
    }

    // 2. Demote `target` just past Bulk (~150 ticks) right before the entire
    //    runtime goes idle, then park it on `wake_target`.
    let wake_target_task = Arc::clone(&wake_target);
    let target_parked_task = Arc::clone(&target_parked);
    let completed_hogs_target = Arc::clone(&completed_hogs);
    let target_handle = rt.spawn(async move {
        let _ = black_box(spin_cpu(Duration::from_millis(75)));
        let notified = wake_target_task.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        target_parked_task.store(true, Ordering::Release);
        notified.await;
        completed_hogs_target.load(Ordering::Acquire)
    });
    while !target_parked.load(Ordering::Acquire) {
        std::thread::yield_now();
    }

    // 3. Let the single worker park completely so Sysmon sleeps, then idle long
    //    enough (~850ms = ~1700 ticks -> ~212 ticks of decay) for `target`
    //    (~150 ticks) to decay back to Interactive while `child_hogs` (~540
    //    ticks) stay Bulk (~330 ticks >= 128).
    std::thread::sleep(Duration::from_millis(900));

    // 4. Wake the Bulk hogs first, then immediately wake `target` from outside
    //    the runtime. Syncing `CoarseClock` on full-idle wakeup lets `target`
    //    decay back to Interactive and jump ahead of the Bulk backlog.
    wake_hogs.notify_waiters();
    wake_target.notify_one();

    let seen_before_target = rt.block_on(async move {
        let seen = target_handle.await.expect("target completed");
        for hog in hog_handles {
            hog.await.expect("hog completed");
        }
        seen
    });

    assert!(
        seen_before_target < HOGS / 2,
        "expected demoted task to decay back to Interactive after full-runtime idle, saw {seen_before_target}/{HOGS} Bulk hogs finish first"
    );
}
