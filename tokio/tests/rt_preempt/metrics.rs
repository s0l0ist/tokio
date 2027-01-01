use std::collections::HashSet;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc as std_mpsc, Arc, Condvar, Mutex};
use std::time::Duration;

use tokio::runtime::Builder;

use crate::spin_cpu;

#[test]
fn preempt_worker_hooks_task_hooks_and_metrics_parity() {
    let starts = Arc::new(AtomicUsize::new(0));
    let stops = Arc::new(AtomicUsize::new(0));
    let parks = Arc::new(AtomicUsize::new(0));
    let unparks = Arc::new(AtomicUsize::new(0));
    let before_polls = Arc::new(AtomicUsize::new(0));
    let after_polls = Arc::new(AtomicUsize::new(0));
    let name_counter = Arc::new(AtomicUsize::new(0));
    let seen_names = Arc::new(Mutex::new(HashSet::<String>::new()));

    let starts_cb = Arc::clone(&starts);
    let stops_cb = Arc::clone(&stops);
    let parks_cb = Arc::clone(&parks);
    let unparks_cb = Arc::clone(&unparks);
    let before_cb = Arc::clone(&before_polls);
    let after_cb = Arc::clone(&after_polls);
    let name_counter_cb = Arc::clone(&name_counter);
    let names_cb = Arc::clone(&seen_names);

    let rt = Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .thread_name_fn(move || {
            let id = name_counter_cb.fetch_add(1, Ordering::Relaxed);
            format!("custom-preempt-{id}")
        })
        .thread_stack_size(2 * 1024 * 1024)
        .on_thread_start(move || {
            starts_cb.fetch_add(1, Ordering::Relaxed);
            if let Some(name) = std::thread::current().name() {
                names_cb.lock().unwrap().insert(name.to_string());
            }
        })
        .on_thread_stop(move || {
            stops_cb.fetch_add(1, Ordering::Relaxed);
        })
        .on_thread_park(move || {
            parks_cb.fetch_add(1, Ordering::Relaxed);
        })
        .on_thread_unpark(move || {
            unparks_cb.fetch_add(1, Ordering::Relaxed);
        })
        .on_before_task_poll(move |_| {
            before_cb.fetch_add(1, Ordering::Relaxed);
        })
        .on_after_task_poll(move |_| {
            after_cb.fetch_add(1, Ordering::Relaxed);
        })
        .enable_metrics_poll_time_histogram()
        .enable_preempt(Duration::from_millis(2))
        .preempt_max_threads(12)
        .build()
        .expect("build hooked preempt runtime");

    // Let workers park once so park/unpark callbacks and metrics submission run.
    std::thread::sleep(Duration::from_millis(20));

    rt.block_on(async {
        let mut handles = Vec::new();
        for i in 0..8 {
            handles.push(tokio::spawn(async move {
                if i < 2 {
                    // Long enough to trigger preemption mid-poll while still
                    // pairing before_poll / after_poll 1-to-1.
                    let _ = black_box(spin_cpu(Duration::from_millis(12)));
                }
                i
            }));
        }
        for h in handles {
            h.await.expect("task completed");
        }
    });

    // Give workers a moment to park and flush stats batches.
    std::thread::sleep(Duration::from_millis(20));

    let started = starts.load(Ordering::Acquire);
    assert!(started >= 2, "on_thread_start not called: {started}");
    let names = seen_names.lock().unwrap().clone();
    assert!(
        names.len() >= 2 && names.iter().all(|n| n.starts_with("custom-preempt-")),
        "thread_name_fn should generate distinct per-thread names, got {names:?}"
    );
    assert!(
        parks.load(Ordering::Acquire) >= 1,
        "on_thread_park not called"
    );
    assert!(
        unparks.load(Ordering::Acquire) >= 1,
        "on_thread_unpark not called"
    );

    let bp = before_polls.load(Ordering::Acquire);
    let ap = after_polls.load(Ordering::Acquire);
    assert!(
        bp >= 8 && bp == ap,
        "mismatched poll hooks: before={bp} after={ap}"
    );

    let metrics = rt.metrics();
    let total_polls = metrics.worker_poll_count(0) + metrics.worker_poll_count(1);
    assert!(
        total_polls >= 8,
        "expected worker_poll_count >= 8, got {total_polls}"
    );
    assert!(
        metrics.worker_thread_id(0).is_some() || metrics.worker_thread_id(1).is_some(),
        "expected worker_thread_id to be populated"
    );

    drop(rt);
    let started = starts.load(Ordering::Acquire);
    let stopped = stops.load(Ordering::Acquire);
    assert_eq!(
        stopped, started,
        "on_thread_stop should run once per started worker thread (started={started}, stopped={stopped})"
    );
}

#[test]
fn preempt_blocking_pool_metrics_and_cap_parity() {
    let rt = Builder::new_multi_thread()
        .worker_threads(4)
        .max_blocking_threads(2)
        .enable_all()
        .enable_preempt(Duration::from_millis(2))
        .preempt_max_threads(12)
        .build()
        .expect("build preempt runtime with capped blocking pool");

    assert_eq!(rt.metrics().num_blocking_threads(), 0);

    let (entered_tx, entered_rx) = std_mpsc::channel();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let started = Arc::new(AtomicUsize::new(0));

    let spawn_gated = || {
        let tx = entered_tx.clone();
        let gate = Arc::clone(&gate);
        let started = Arc::clone(&started);
        rt.spawn_blocking(move || {
            started.fetch_add(1, Ordering::Release);
            let _ = tx.send(());
            let (lock, cvar) = &*gate;
            let mut released = lock.lock().unwrap();
            while !*released {
                released = cvar.wait(released).unwrap();
            }
        })
    };

    let b1 = spawn_gated();
    let b2 = spawn_gated();
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("first blocking task entered");
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("second blocking task entered");

    let b3 = spawn_gated();
    std::thread::sleep(Duration::from_millis(50));

    assert_eq!(
        started.load(Ordering::Acquire),
        2,
        "max_blocking_threads(2) should prevent a third blocking thread from starting"
    );
    assert_eq!(
        rt.metrics().num_blocking_threads(),
        2,
        "num_blocking_threads should count active blocking threads without subtracting worker_threads"
    );
    assert_eq!(rt.metrics().blocking_queue_depth(), 1);

    {
        let (lock, cvar) = &*gate;
        *lock.lock().unwrap() = true;
        cvar.notify_all();
    }

    rt.block_on(async {
        b1.await.expect("b1 completed");
        b2.await.expect("b2 completed");
        b3.await.expect("b3 completed");
    });
    assert_eq!(started.load(Ordering::Acquire), 3);
}

#[test]
fn preempt_global_queue_depth_includes_fair_groups() {
    let rt = Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .enable_preempt(Duration::from_secs(10))
        .preempt_max_threads(4)
        .build()
        .expect("build single-worker preempt rt");

    let started = Arc::new(AtomicBool::new(false));
    let release = Arc::new(AtomicBool::new(false));
    let started_task = Arc::clone(&started);
    let release_task = Arc::clone(&release);

    let blocker = rt.spawn(async move {
        started_task.store(true, Ordering::Release);
        while !release_task.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
    });
    while !started.load(Ordering::Acquire) {
        std::thread::yield_now();
    }

    let group = rt.create_fair_group(200).expect("fair group");
    let tasks: Vec<_> = (0..4).map(|i| group.spawn(async move { i })).collect();

    assert!(
        rt.metrics().global_queue_depth() >= 4,
        "global_queue_depth should count queued FairGroup tasks, got {}",
        rt.metrics().global_queue_depth()
    );

    release.store(true, Ordering::Release);
    rt.block_on(async {
        blocker.await.expect("blocker completed");
        for task in tasks {
            task.await.expect("fair group task completed");
        }
    });

    assert_eq!(rt.metrics().global_queue_depth(), 0);
}

#[cfg(all(
    feature = "taskdump",
    target_os = "linux",
    any(
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64",
        target_arch = "s390x"
    )
))]
#[test]
fn preempt_taskdump_traces_tasks_without_stranding() {
    use tokio::runtime::Handle;
    use tokio::sync::Notify;

    use crate::build_preempt_rt;

    let rt = build_preempt_rt(2, Duration::from_millis(2), 16);
    let group = rt.create_fair_group(200).expect("fair group");
    let release = Arc::new(Notify::new());
    let release_idle = Arc::clone(&release);
    let release_group = Arc::clone(&release);
    let stop_spin = Arc::new(AtomicBool::new(false));
    let spin_started = Arc::new(AtomicBool::new(false));
    let stop_spin_task = Arc::clone(&stop_spin);
    let spin_started_task = Arc::clone(&spin_started);

    rt.block_on(async {
        let idle = tokio::spawn(async move {
            release_idle.notified().await;
            1_usize
        });
        let grouped = group.spawn(async move {
            release_group.notified().await;
            2_usize
        });
        // Actively spinning task exercises urgent taskdump preemption and
        // skipping suspended `RUNNING` tasks during `trace_owned`.
        let spinner = tokio::spawn(async move {
            spin_started_task.store(true, Ordering::Release);
            while !stop_spin_task.load(Ordering::Acquire) {
                let _ = black_box(spin_cpu(Duration::from_millis(2)));
            }
            3_usize
        });

        while !spin_started.load(Ordering::Acquire) {
            tokio::task::yield_now().await;
        }
        // Give idle tasks a moment to park on `Notify`.
        tokio::time::sleep(Duration::from_millis(10)).await;

        // Also enqueue ready `FairGroup` work right before dumping so
        // `drain_fair_ready` is exercised alongside parked and busy tasks.
        let queued_group = group.spawn(async { 4_usize });

        let dump = Handle::current().dump().await;
        assert!(
            dump.tasks().iter().count() >= 2,
            "expected taskdump to capture idle and fair-group tasks"
        );

        stop_spin.store(true, Ordering::Release);
        release.notify_waiters();
        assert_eq!(idle.await.expect("idle task"), 1);
        assert_eq!(grouped.await.expect("grouped task"), 2);
        assert_eq!(spinner.await.expect("spinner task"), 3);
        assert_eq!(queued_group.await.expect("queued group task"), 4);
    });
}
