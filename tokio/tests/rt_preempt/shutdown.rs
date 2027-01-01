use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::runtime::Builder;

use crate::{build_preempt_rt, spin_cpu};

struct DropFlag(Arc<AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn wait_for_flag(flag: &AtomicBool, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if flag.load(Ordering::Acquire) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    flag.load(Ordering::Acquire)
}

#[test]
fn preempt_shutdown_background_and_timeout_do_not_block() {
    let outer = Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("outer rt");

    // 1. `shutdown_background()` from inside an outer runtime returns immediately
    //    even while an unyielding CPU task is active on the inner runtime.
    let stop_bg = Arc::new(AtomicBool::new(false));
    let started_bg = Arc::new(AtomicBool::new(false));
    let stop_bg_task = Arc::clone(&stop_bg);
    let started_bg_task = Arc::clone(&started_bg);
    outer.block_on(async move {
        let inner = build_preempt_rt(2, Duration::from_millis(2), 8);
        inner.spawn(async move {
            started_bg_task.store(true, Ordering::Release);
            while !stop_bg_task.load(Ordering::Relaxed) {
                let _ = black_box(spin_cpu(Duration::from_millis(5)));
            }
        });
        while !started_bg.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let t0 = Instant::now();
        inner.shutdown_background();
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_millis(250),
            "shutdown_background blocked for {elapsed:?}"
        );
    });
    stop_bg.store(true, Ordering::Release);

    // 2. `shutdown_timeout(50ms)` returns boundedly even while a task is busy.
    let stop_to = Arc::new(AtomicBool::new(false));
    let started_to = Arc::new(AtomicBool::new(false));
    let inner = build_preempt_rt(2, Duration::from_millis(2), 8);
    {
        let stop = Arc::clone(&stop_to);
        let started = Arc::clone(&started_to);
        inner.spawn(async move {
            started.store(true, Ordering::Release);
            while !stop.load(Ordering::Relaxed) {
                let _ = black_box(spin_cpu(Duration::from_millis(5)));
            }
        });
    }
    while !started_to.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let t0 = Instant::now();
    inner.shutdown_timeout(Duration::from_millis(50));
    let elapsed = t0.elapsed();
    stop_to.store(true, Ordering::Release);
    assert!(
        elapsed < Duration::from_millis(500),
        "shutdown_timeout(50ms) blocked too long: {elapsed:?}"
    );
}

/// Verifies that dropping a preemptive `Runtime` frees its internal
/// `Arc<multi_thread::Handle>` (no self-reference cycle in `PreemptShared`),
/// dropping registered runtime callbacks once all worker threads exit.
#[test]
fn preempt_runtime_drop_releases_internal_handle_without_cycle() {
    let park_cb_dropped = Arc::new(AtomicBool::new(false));
    let start_cb_dropped = Arc::new(AtomicBool::new(false));
    let park_flag = DropFlag(Arc::clone(&park_cb_dropped));
    let start_flag = DropFlag(Arc::clone(&start_cb_dropped));

    let rt = {
        let mut builder = Builder::new_multi_thread();
        builder
            .worker_threads(2)
            .enable_all()
            .on_thread_park(move || {
                let _ = &park_flag;
            })
            .on_thread_start(move || {
                let _ = &start_flag;
            })
            .enable_preempt(Duration::from_millis(2))
            .preempt_max_threads(8);
        builder.build().expect("build preempt runtime")
    };

    let group = rt.create_fair_group(200).expect("fair group");
    rt.block_on(async {
        let a = tokio::spawn(async { 1_usize });
        let b = group.spawn(async { 2_usize });
        assert_eq!(a.await.unwrap() + b.await.unwrap(), 3);
    });
    drop(group);

    assert!(!park_cb_dropped.load(Ordering::Acquire));
    drop(rt);

    assert!(
        park_cb_dropped.load(Ordering::Acquire),
        "Shared/Handle callback leaked after Runtime::drop (Arc<Handle> reference cycle)"
    );
    assert!(
        start_cb_dropped.load(Ordering::Acquire),
        "PreemptConfig/worker thread hook leaked after Runtime::drop"
    );
}

#[test]
fn preempt_drop_and_shutdown_timeout_in_async_context_panic() {
    let outer = Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("outer rt");

    // Dropping a preemptive Runtime inside an async context must panic with
    // Tokio's standard blocking-in-async error rather than blocking the worker.
    let drop_err = outer.block_on(async {
        tokio::spawn(async {
            let inner = build_preempt_rt(2, Duration::from_millis(2), 8);
            drop(inner);
        })
        .await
        .expect_err("dropping preemptive Runtime inside async context must panic")
    });
    let drop_panic = drop_err.into_panic();
    let drop_msg = drop_panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| drop_panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("");
    assert!(
        drop_msg.contains("Cannot drop a runtime in a context where blocking is not allowed"),
        "unexpected drop panic message: {drop_msg:?}"
    );

    // `shutdown_timeout(nonzero)` inside an async context must also panic
    // without blocking.
    let timeout_err = outer.block_on(async {
        tokio::spawn(async {
            let inner = build_preempt_rt(2, Duration::from_millis(2), 8);
            inner.shutdown_timeout(Duration::from_millis(50));
        })
        .await
        .expect_err("shutdown_timeout(nonzero) inside async context must panic")
    });
    let timeout_panic = timeout_err.into_panic();
    let timeout_msg = timeout_panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| timeout_panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("");
    assert!(
        timeout_msg.contains("Cannot drop a runtime in a context where blocking is not allowed"),
        "unexpected shutdown_timeout panic message: {timeout_msg:?}"
    );

    // Unwinding a panic in an async task that owns a preemptive Runtime must
    // detach cleanly without double-panicking or deadlocking.
    let unwind_err = outer.block_on(async {
        tokio::spawn(async {
            let _inner = build_preempt_rt(2, Duration::from_millis(2), 8);
            panic!("intentional unwind while owning preemptive runtime");
        })
        .await
        .expect_err("task should propagate intentional panic")
    });
    let unwind_panic = unwind_err.into_panic();
    let unwind_msg = unwind_panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| unwind_panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("");
    assert_eq!(
        unwind_msg,
        "intentional unwind while owning preemptive runtime"
    );
}

#[test]
fn preempt_shutdown_background_drops_idle_tasks_and_releases_handle() {
    // 1. Direct `shutdown_background()` must still run worker core teardown
    //    when detached workers drop, freeing idle tasks and `Arc<Handle>`.
    {
        let cb_dropped = Arc::new(AtomicBool::new(false));
        let task_dropped = Arc::new(AtomicBool::new(false));
        let started = Arc::new(AtomicBool::new(false));

        let cb_flag = DropFlag(Arc::clone(&cb_dropped));
        let rt = Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .on_thread_park(move || {
                let _ = &cb_flag;
            })
            .enable_preempt(Duration::from_millis(2))
            .preempt_max_threads(8)
            .build()
            .expect("build preempt rt");

        let started_task = Arc::clone(&started);
        let task_flag = DropFlag(Arc::clone(&task_dropped));
        rt.spawn(async move {
            let _guard = task_flag;
            started_task.store(true, Ordering::Release);
            std::future::pending::<()>().await;
        });
        assert!(wait_for_flag(&started, Duration::from_secs(2)));

        rt.shutdown_background();

        assert!(
            wait_for_flag(&task_dropped, Duration::from_secs(2)),
            "idle task leaked after shutdown_background()"
        );
        assert!(
            wait_for_flag(&cb_dropped, Duration::from_secs(2)),
            "runtime Handle/Shared leaked after shutdown_background()"
        );
    }

    // 2. `shutdown_background()` from inside an outer async runtime worker must
    //    never panic even if detached worker boxes drop synchronously on the
    //    calling worker thread, and must still release idle tasks and handles.
    {
        let outer = Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("outer rt");

        outer.block_on(async {
            for _ in 0..5 {
                let cb_dropped = Arc::new(AtomicBool::new(false));
                let task_dropped = Arc::new(AtomicBool::new(false));
                let cb_dropped_inner = Arc::clone(&cb_dropped);
                let task_dropped_inner = Arc::clone(&task_dropped);

                tokio::spawn(async move {
                    let started = Arc::new(AtomicBool::new(false));
                    let cb_flag = DropFlag(cb_dropped_inner);
                    let inner = Builder::new_multi_thread()
                        .worker_threads(2)
                        .enable_all()
                        .on_thread_park(move || {
                            let _ = &cb_flag;
                        })
                        .enable_preempt(Duration::from_millis(2))
                        .preempt_max_threads(8)
                        .build()
                        .expect("build inner preempt rt");

                    let started_task = Arc::clone(&started);
                    let task_flag = DropFlag(task_dropped_inner);
                    inner.spawn(async move {
                        let _guard = task_flag;
                        started_task.store(true, Ordering::Release);
                        std::future::pending::<()>().await;
                    });
                    while !started.load(Ordering::Acquire) {
                        tokio::task::yield_now().await;
                    }
                    inner.shutdown_background();
                })
                .await
                .expect("outer worker task must not panic on shutdown_background()");

                assert!(
                    wait_for_flag(&task_dropped, Duration::from_secs(2)),
                    "inner idle task leaked after shutdown_background() inside outer runtime"
                );
                assert!(
                    wait_for_flag(&cb_dropped, Duration::from_secs(2)),
                    "inner runtime Handle/Shared leaked after shutdown_background() inside outer runtime"
                );
            }
        });
    }

    // 3. `shutdown_timeout` falling back to `detach()` must still release idle
    //    tasks and `Arc<Handle>` once the busy task completes.
    {
        let cb_dropped = Arc::new(AtomicBool::new(false));
        let idle_dropped = Arc::new(AtomicBool::new(false));
        let idle_started = Arc::new(AtomicBool::new(false));
        let busy_started = Arc::new(AtomicBool::new(false));
        let stop_busy = Arc::new(AtomicBool::new(false));

        let cb_flag = DropFlag(Arc::clone(&cb_dropped));
        let rt = Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .on_thread_park(move || {
                let _ = &cb_flag;
            })
            .enable_preempt(Duration::from_millis(5))
            .preempt_max_threads(4)
            .build()
            .expect("build preempt rt");

        let idle_started_task = Arc::clone(&idle_started);
        let idle_flag = DropFlag(Arc::clone(&idle_dropped));
        rt.spawn(async move {
            let _guard = idle_flag;
            idle_started_task.store(true, Ordering::Release);
            std::future::pending::<()>().await;
        });
        assert!(wait_for_flag(&idle_started, Duration::from_secs(2)));

        let busy_started_task = Arc::clone(&busy_started);
        let stop_busy_task = Arc::clone(&stop_busy);
        rt.spawn(async move {
            busy_started_task.store(true, Ordering::Release);
            while !stop_busy_task.load(Ordering::Acquire) {
                let _ = black_box(spin_cpu(Duration::from_millis(5)));
            }
        });
        assert!(wait_for_flag(&busy_started, Duration::from_secs(2)));

        rt.shutdown_timeout(Duration::from_millis(15));
        stop_busy.store(true, Ordering::Release);

        assert!(
            wait_for_flag(&idle_dropped, Duration::from_secs(2)),
            "idle task leaked after shutdown_timeout detach fallback"
        );
        assert!(
            wait_for_flag(&cb_dropped, Duration::from_secs(2)),
            "runtime Handle/Shared leaked after shutdown_timeout detach fallback"
        );
    }
}
