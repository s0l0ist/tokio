use std::collections::HashSet;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc as std_mpsc, Arc, Mutex};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use tokio::runtime::Builder;
use tokio::sync::{mpsc, watch, Notify};

use crate::{build_preempt_rt, spin_cpu};

/// Regression test for the idle-timer double-park underflow in `PreemptWorker::park`.
///
/// Runs under debug assertions (`idle.rs` checks `debug_assert!(prev.num_unparked() > 0)`
/// and `debug_assert!(!sleepers.contains(&worker))`) and verifies that after
/// periodic timers tick on an idle multi-worker runtime, parallel tasks fan out
/// across multiple workers instead of serializing on 1 core.
#[test]
fn preempt_idle_timers_do_not_serialize_multi_worker_parallelism() {
    let cpus = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4);
    let workers = cpus.clamp(4, 8);

    let rt = build_preempt_rt(workers, Duration::from_millis(2), workers * 8);

    // 1. Spawn a periodic timer while all workers idle-park so timer wakeups
    //    exercise `PreemptWorker::park` -> `transition_from_parked` repeatedly.
    let ticks = Arc::new(AtomicUsize::new(0));
    let ticks_bg = Arc::clone(&ticks);
    let timer_handle = rt.spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(2));
        for _ in 0..25 {
            interval.tick().await;
            ticks_bg.fetch_add(1, Ordering::Release);
        }
    });
    rt.block_on(timer_handle).expect("periodic timer completed");
    assert_eq!(ticks.load(Ordering::Acquire), 25);

    // Give workers time to settle back into idle parking (`num_unparked == 0`).
    std::thread::sleep(Duration::from_millis(20));

    // 2. Spawn `workers` parallel CPU tasks from *inside* a preemptive worker
    //    task so child spawns go through `inject` and verify multi-core fan-out.
    let in_flight = Arc::new(AtomicUsize::new(0));
    let peak_parallel = Arc::new(AtomicUsize::new(0));
    let thread_ids = Arc::new(Mutex::new(HashSet::<ThreadId>::new()));

    let started = Instant::now();
    let per_task = Duration::from_millis(120);
    rt.block_on(async {
        let spawner = tokio::spawn({
            let in_flight = Arc::clone(&in_flight);
            let peak_parallel = Arc::clone(&peak_parallel);
            let thread_ids = Arc::clone(&thread_ids);
            async move {
                let mut handles = Vec::with_capacity(workers);
                for _ in 0..workers {
                    let in_flight = Arc::clone(&in_flight);
                    let peak_parallel = Arc::clone(&peak_parallel);
                    let thread_ids = Arc::clone(&thread_ids);
                    handles.push(tokio::spawn(async move {
                        let current = in_flight.fetch_add(1, Ordering::AcqRel) + 1;
                        peak_parallel.fetch_max(current, Ordering::AcqRel);
                        thread_ids
                            .lock()
                            .unwrap()
                            .insert(std::thread::current().id());
                        let out = black_box(spin_cpu(per_task));
                        in_flight.fetch_sub(1, Ordering::AcqRel);
                        out
                    }));
                }
                for handle in handles {
                    handle.await.expect("parallel task completed");
                }
            }
        });
        spawner.await.expect("spawner task completed");
    });
    let wall = started.elapsed();

    let peak = peak_parallel.load(Ordering::Acquire);
    let unique_threads = thread_ids.lock().unwrap().len();
    let serialized_floor = per_task.saturating_mul(u32::try_from(workers).unwrap_or(4));
    assert!(
        peak >= 2 && unique_threads >= 2,
        "expected multi-worker parallelism across {workers} workers, got peak={peak}, threads={unique_threads}, wall={wall:?}"
    );
    assert!(
        wall < serialized_floor / 2 + Duration::from_millis(100),
        "work serialized onto 1 core: wall={wall:?} vs serialized_floor={serialized_floor:?} (workers={workers}, peak={peak})"
    );
}

/// Stress-tests tight-slice preemption (`250 us`) while many tasks rapidly
/// spawn, wake across `inject`, and contend on Tokio-internal `Mutex`/`RwLock`
/// locks alongside CPU-heavy unyielding polls across all workers.
///
/// Regression test for the deadlock where preemption suspended a worker while
/// it held `inject.synced` / `shared.synced`, stalling all logical workers
/// inside `PreemptWorker::next()` before any worker could reach `Step::Resume`.
#[test]
fn preempt_tight_slice_rapid_wake_and_spawn_does_not_deadlock() {
    let (done_tx, done_rx) = std_mpsc::channel();

    let runner = std::thread::spawn(move || {
        let cpus = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4);
        let workers = cpus.clamp(4, 16);

        let rt = build_preempt_rt(workers, Duration::from_micros(250), workers * 12);

        let stop = Arc::new(AtomicBool::new(false));
        let spawned_completed = Arc::new(AtomicUsize::new(0));
        let wakes_completed = Arc::new(AtomicUsize::new(0));

        let spawners = workers * 2;
        let spawns_per_task = 250;
        let pairs = workers * 2;
        let wakes_per_pair = 400;

        let stats = rt.block_on(async {
            let mut cpu_handles = Vec::with_capacity(workers * 2);
            for _ in 0..(workers * 2) {
                let stop = Arc::clone(&stop);
                cpu_handles.push(tokio::spawn(async move {
                    let mut acc = 0_u64;
                    while !stop.load(Ordering::Relaxed) {
                        acc = acc.wrapping_add(black_box(spin_cpu(Duration::from_millis(2))));
                        tokio::task::yield_now().await;
                    }
                    acc
                }));
            }

            let mut spawn_handles = Vec::with_capacity(spawners);
            for _ in 0..spawners {
                let completed = Arc::clone(&spawned_completed);
                spawn_handles.push(tokio::spawn(async move {
                    let mut children = Vec::with_capacity(spawns_per_task);
                    for i in 0..spawns_per_task {
                        let completed = Arc::clone(&completed);
                        children.push(tokio::spawn(async move {
                            let _ = black_box(spin_cpu(Duration::from_micros(30)));
                            completed.fetch_add(1, Ordering::Relaxed);
                            i
                        }));
                        if i % 8 == 0 {
                            let _ = black_box(spin_cpu(Duration::from_micros(100)));
                            tokio::task::yield_now().await;
                        }
                    }
                    for child in children {
                        child.await.expect("child task completed");
                    }
                }));
            }

            let mut wake_handles = Vec::with_capacity(pairs * 2);
            for _ in 0..pairs {
                let (tx, mut rx) = mpsc::channel::<usize>(16);
                let (wtx, mut wrx) = watch::channel(0_usize);
                let ping = Arc::new(Notify::new());
                let pong = Arc::new(Notify::new());
                let ping_rx = Arc::clone(&ping);
                let pong_rx = Arc::clone(&pong);
                let completed = Arc::clone(&wakes_completed);

                wake_handles.push(tokio::spawn(async move {
                    for i in 1..=wakes_per_pair {
                        tx.send(i).await.expect("mpsc send");
                        let _ = wtx.send(i);
                        if i % 8 == 0 {
                            ping.notify_one();
                            pong.notified().await;
                        }
                        if i % 16 == 0 {
                            let _ = black_box(spin_cpu(Duration::from_micros(150)));
                        }
                    }
                }));

                wake_handles.push(tokio::spawn(async move {
                    for _ in 0..wakes_per_pair {
                        let v = rx.recv().await.expect("mpsc recv");
                        let observed = *wrx.borrow_and_update();
                        let _ = black_box(v.wrapping_add(observed));
                        if v % 8 == 0 {
                            ping_rx.notified().await;
                            pong_rx.notify_one();
                        }
                        completed.fetch_add(1, Ordering::Relaxed);
                    }
                }));
            }

            for handle in spawn_handles {
                handle.await.expect("spawn storm task completed");
            }
            for handle in wake_handles {
                handle.await.expect("wake storm task completed");
            }

            stop.store(true, Ordering::Release);
            for handle in cpu_handles {
                black_box(handle.await.expect("cpu task completed"));
            }

            rt.preempt_stats().expect("preempt stats available")
        });

        assert_eq!(
            spawned_completed.load(Ordering::Acquire),
            spawners * spawns_per_task
        );
        assert_eq!(
            wakes_completed.load(Ordering::Acquire),
            pairs * wakes_per_pair
        );
        assert!(
            stats.switches() + stats.sync_yields() > 0,
            "expected active preemption during tight-slice stress test, stats={stats:?}"
        );

        drop(rt);
        let _ = done_tx.send(stats);
    });

    let stats = done_rx
        .recv_timeout(Duration::from_secs(30))
        .expect("deadlock detected under tight-slice preempt stress test");
    runner.join().expect("stress test thread panicked");
    assert!(stats.switches() + stats.sync_yields() > 0);
}

#[test]
fn preempt_without_io_or_time_driver_avoids_spurious_driver_preemptions() {
    // 1. With no I/O or time driver and zero queued work, busy workers should
    //    not be spuriously preempted by `driver_overdue`.
    let rt = Builder::new_multi_thread()
        .worker_threads(2)
        .enable_preempt(Duration::from_millis(5))
        .preempt_max_threads(8)
        .build()
        .expect("build no-driver preempt rt");

    rt.block_on(async {
        let a = tokio::spawn(async { black_box(spin_cpu(Duration::from_millis(25))) });
        let b = tokio::spawn(async { black_box(spin_cpu(Duration::from_millis(25))) });
        let _ = a.await.expect("task a");
        let _ = b.await.expect("task b");
    });

    let stats = rt.preempt_stats().expect("preempt stats");
    assert_eq!(
        stats.switches(),
        0,
        "expected no driver_overdue preemptions when no I/O or time driver is enabled, stats={stats:?}"
    );

    // 2. When additional tasks are queued, preemption still kicks in normally.
    //    Synchronize on both workers actively spinning before spawning the
    //    probe so the probe cannot run without preempting one of them.
    let probe_latency = rt.block_on(async {
        let started = Arc::new(AtomicUsize::new(0));
        let release = Arc::new(AtomicBool::new(false));
        let spawn_spinner = || {
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            tokio::spawn(async move {
                started.fetch_add(1, Ordering::Release);
                let deadline = Instant::now() + Duration::from_secs(2);
                let mut acc = 0_u64;
                while !release.load(Ordering::Acquire) && Instant::now() < deadline {
                    acc = acc.wrapping_add(black_box(1));
                }
                black_box(acc)
            })
        };
        let h1 = spawn_spinner();
        let h2 = spawn_spinner();
        let start_deadline = Instant::now() + Duration::from_secs(2);
        while started.load(Ordering::Acquire) < 2 {
            assert!(
                Instant::now() < start_deadline,
                "timed out waiting for both workers to enter spin loop"
            );
            std::thread::yield_now();
        }
        let t0 = Instant::now();
        let probe_release = Arc::clone(&release);
        let probe = tokio::spawn(async move {
            let lat = t0.elapsed();
            probe_release.store(true, Ordering::Release);
            lat
        });
        let lat = probe.await.expect("probe completed");
        let _ = h1.await.expect("h1");
        let _ = h2.await.expect("h2");
        lat
    });

    let stats = rt.preempt_stats().expect("preempt stats");
    assert!(
        stats.switches() > 0,
        "expected preemption when queued work exists on no-driver runtime, stats={stats:?}"
    );
    assert!(
        probe_latency < Duration::from_millis(80),
        "probe was starved on no-driver preemptive runtime: {probe_latency:?}"
    );
}
