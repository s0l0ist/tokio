//! Human-readable benchmark report demonstrating the performance tradeoffs and
//! composable capabilities of Tokio runtime preemption (`disabled`, composable
//! `Gate`s without `Sysmon`, `Soft`, `Hard`, tiered `(soft, hard)` escalation,
//! work-aware guards, and CPU-time vs wall-clock monitors).
//!
//! Run all sections:
//! `RUSTFLAGS="--cfg tokio_unstable" cargo +preempt-std bench -p benches --features preempt-hard --bench rt_preempt_report`
//!
//! Filter to specific sections by substring (e.g. `overhead`, `hog`, `mpsc`,
//! `gate`, `timer`, `policy`):
//! `RUSTFLAGS="--cfg tokio_unstable" cargo +preempt-std bench -p benches --features preempt-hard --bench rt_preempt_report -- gate`

#[cfg(all(tokio_unstable, feature = "preempt-hard", not(loom)))]
mod report {
    use std::hint::black_box;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    use std::sync::{Arc, OnceLock};
    use std::time::{Duration, Instant};

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::runtime::preempt::{
        clock::WallClock,
        meter::{Meter, SumMeter},
        monitor::{deliver, once, stage, Stage},
        policy::{Action, Controller, Periodic, Policy, Threshold},
        protocol::{Hard, Signal, Soft},
        PreemptContext, PreemptionConfig,
    };
    use tokio::runtime::{Builder, Runtime};
    use tokio::sync::mpsc;
    use tokio::task::JoinHandle;

    const IO_PAYLOAD: usize = 256;

    // =========================================================================
    // Deterministic CPU calibration & formatting utilities
    // =========================================================================

    #[inline(never)]
    fn compute_cpu_work(rounds: u64, seed: u64) -> u64 {
        let mut acc = seed | 1;
        for _ in 0..rounds {
            acc = acc
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            acc ^= acc >> 17;
        }
        black_box(acc)
    }

    fn compute_cpu_work_stoppable(rounds: u64, seed: u64, stop: &AtomicBool) -> u64 {
        const CHUNK: u64 = 16_384;
        let mut remaining = rounds;
        let mut acc = seed | 1;
        while remaining > 0 && !stop.load(Relaxed) {
            let step = remaining.min(CHUNK);
            acc = compute_cpu_work(step, acc);
            remaining -= step;
        }
        acc
    }

    fn compute_cpu_work_counted(
        rounds: u64,
        seed: u64,
        stop: &AtomicBool,
        counter: &AtomicU64,
    ) -> u64 {
        const CHUNK: u64 = 16_384;
        let mut remaining = rounds;
        let mut acc = seed | 1;
        while remaining > 0 && !stop.load(Relaxed) {
            let step = remaining.min(CHUNK);
            acc = compute_cpu_work(step, acc);
            counter.fetch_add(step, Relaxed);
            remaining -= step;
        }
        acc
    }

    fn rounds_per_ms() -> u64 {
        static CALIBRATED: OnceLock<u64> = OnceLock::new();
        *CALIBRATED.get_or_init(|| {
            let _ = compute_cpu_work(500_000, 7);
            let sample_rounds = 4_000_000u64;
            let start = Instant::now();
            let _ = compute_cpu_work(sample_rounds, 11);
            let nanos = start.elapsed().as_nanos().max(1);
            let per_ms = (u128::from(sample_rounds) * 1_000_000 / nanos) as u64;
            per_ms.max(10_000)
        })
    }

    struct LatencyStats {
        p50: Duration,
        p95: Duration,
        p99: Duration,
        max: Duration,
    }

    impl LatencyStats {
        fn from_samples(mut samples: Vec<Duration>) -> Self {
            if samples.is_empty() {
                return Self {
                    p50: Duration::ZERO,
                    p95: Duration::ZERO,
                    p99: Duration::ZERO,
                    max: Duration::ZERO,
                };
            }
            samples.sort_unstable();
            let n = samples.len();
            let idx = |pct: usize| -> usize { ((n - 1) * pct) / 100 };
            Self {
                p50: samples[idx(50)],
                p95: samples[idx(95)],
                p99: samples[idx(99)],
                max: samples[n - 1],
            }
        }
    }

    fn fmt_dur(d: Duration) -> String {
        let ns = d.as_nanos();
        if ns < 1_000 {
            format!("{ns} ns")
        } else if ns < 1_000_000 {
            format!("{:.1} µs", ns as f64 / 1_000.0)
        } else if ns < 100_000_000 {
            format!("{:.2} ms", ns as f64 / 1_000_000.0)
        } else {
            format!("{:.1} ms", ns as f64 / 1_000_000.0)
        }
    }

    fn fmt_rate(rate: f64) -> String {
        if rate >= 1_000_000.0 {
            format!("{:.2} M/s", rate / 1_000_000.0)
        } else if rate >= 1_000.0 {
            format!("{:.1} k/s", rate / 1_000.0)
        } else {
            format!("{rate:.0} /s")
        }
    }

    fn fmt_overhead(base: f64, cur: f64, lower_is_better: bool) -> String {
        if base <= 0.0 {
            return "-".to_string();
        }
        let delta = if lower_is_better {
            (cur - base) / base * 100.0
        } else {
            (base - cur) / base * 100.0
        };
        if delta.abs() < 0.05 {
            "0.0%".to_string()
        } else {
            format!("{delta:+.1}%")
        }
    }

    fn fmt_speedup(ratio: f64) -> String {
        if ratio >= 100.0 {
            format!("{ratio:.0}x")
        } else if ratio >= 10.0 {
            format!("{ratio:.1}x")
        } else {
            format!("{ratio:.2}x")
        }
    }

    #[cfg(target_has_atomic = "64")]
    fn preempt_counts(rt: &Runtime) -> (u64, u64) {
        let m = rt.metrics();
        let mut soft = 0u64;
        #[cfg_attr(not(feature = "preempt-hard"), allow(unused_mut))]
        let mut hard = 0u64;
        for w in 0..m.num_workers() {
            soft += m.worker_soft_preempt_count(w);
            #[cfg(feature = "preempt-hard")]
            {
                hard += m.worker_hard_preempt_count(w);
            }
        }
        (soft, hard)
    }

    #[cfg(not(target_has_atomic = "64"))]
    fn preempt_counts(_rt: &Runtime) -> (u64, u64) {
        (0, 0)
    }

    // =========================================================================
    // Preemption configuration builders
    // =========================================================================

    const REPORT_QUANTUM: Duration = Duration::from_millis(1);

    fn gate_controller_config() -> PreemptionConfig {
        let controller = Controller::new(
            SumMeter::new().with_sample(1_u32),
            Threshold::fixed(4, Action::Yield),
        );
        PreemptionConfig::new(Soft).with_gate(controller)
    }

    fn standard_configs() -> Vec<(&'static str, Option<PreemptionConfig>)> {
        vec![
            ("disabled", None),
            ("gate (Controller(4))", Some(gate_controller_config())),
            ("soft (1ms)", Some(soft_sysmon_config(REPORT_QUANTUM))),
            ("hard (1ms)", Some(hard_only_config(REPORT_QUANTUM, true))),
        ]
    }

    fn soft_sysmon_config(soft_q: Duration) -> PreemptionConfig {
        let tick = (soft_q / 4).max(Duration::from_micros(200));
        PreemptionConfig::new(Soft)
            .with_monitor(
                WallClock,
                SumMeter::<Duration>::new(),
                once(
                    Threshold::fixed(soft_q, Action::Yield).when(PreemptContext::has_pending_work),
                    deliver(Soft),
                ),
            )
            .tick_interval(tick)
    }

    fn hard_tiered_config(soft_q: Duration, hard_q: Duration) -> PreemptionConfig {
        let tick = (soft_q / 4).max(Duration::from_micros(200));
        let retry = (hard_q / 4).max(Duration::from_micros(200));
        let soft_stage = once(
            Threshold::fixed(soft_q, Action::Yield).when(PreemptContext::has_pending_work),
            deliver(Soft),
        );
        let hard_stage = stage(
            Periodic::after(hard_q, retry, Action::Yield).when(PreemptContext::has_pending_work),
            deliver(Hard),
        )
        .only(Hard);
        PreemptionConfig::new(Hard)
            .with_monitor(
                WallClock,
                SumMeter::<Duration>::new(),
                (soft_stage, hard_stage),
            )
            .tick_interval(tick)
    }

    fn hard_only_config(hard_q: Duration, work_aware: bool) -> PreemptionConfig {
        let tick = (hard_q / 4).max(Duration::from_micros(200));
        let retry = (hard_q / 4).max(Duration::from_micros(200));
        let policy = Periodic::after(hard_q, retry, Action::Yield);
        let cfg = PreemptionConfig::new(Hard).tick_interval(tick);
        if work_aware {
            cfg.with_monitor(
                WallClock,
                SumMeter::<Duration>::new(),
                stage(policy.when(PreemptContext::has_pending_work), deliver(Hard)).only(Hard),
            )
        } else {
            cfg.with_monitor(
                WallClock,
                SumMeter::<Duration>::new(),
                stage(policy, deliver(Hard)).only(Hard),
            )
        }
    }

    fn build_mt(workers: usize, cfg: Option<PreemptionConfig>) -> Runtime {
        let mut b = Builder::new_multi_thread();
        b.worker_threads(workers).enable_all();
        if let Some(cfg) = cfg {
            b.preemption(cfg);
        }
        b.build().expect("failed to build multi_thread runtime")
    }

    fn build_ct(cfg: Option<PreemptionConfig>, enable_all: bool) -> Runtime {
        let mut b = Builder::new_current_thread();
        if enable_all {
            b.enable_all();
        }
        if let Some(cfg) = cfg {
            b.preemption(cfg);
        }
        b.build().expect("failed to build current_thread runtime")
    }

    // =========================================================================
    // TCP loopback RPC helpers
    // =========================================================================

    fn setup_tcp_echo_pool(rt: &Runtime, conns: usize) -> (Vec<TcpStream>, Vec<JoinHandle<()>>) {
        rt.block_on(async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();

            let mut clients = Vec::with_capacity(conns);
            let mut servers = Vec::with_capacity(conns);

            for _ in 0..conns {
                let (client_res, accept_res) =
                    tokio::join!(TcpStream::connect(addr), listener.accept());
                let client = client_res.unwrap();
                let (mut server, _) = accept_res.unwrap();
                client.set_nodelay(true).unwrap();
                server.set_nodelay(true).unwrap();

                servers.push(tokio::spawn(async move {
                    let mut buf = [0u8; IO_PAYLOAD];
                    while server.read_exact(&mut buf).await.is_ok() {
                        if server.write_all(&buf).await.is_err() {
                            break;
                        }
                    }
                }));
                clients.push(client);
            }

            (clients, servers)
        })
    }

    fn teardown_tcp_echo_pool(rt: &Runtime, clients: Vec<TcpStream>, servers: Vec<JoinHandle<()>>) {
        drop(clients);
        rt.block_on(async {
            for s in servers {
                let _ = s.await;
            }
        });
    }

    async fn run_tcp_window(
        mut clients: Vec<TcpStream>,
        window: Duration,
    ) -> (Vec<TcpStream>, Vec<Duration>, Duration) {
        let start = Instant::now();
        let deadline = start + window;
        let mut handles = Vec::with_capacity(clients.len());

        for mut stream in clients.drain(..) {
            handles.push(tokio::spawn(async move {
                let req = [0xA5u8; IO_PAYLOAD];
                let mut resp = [0u8; IO_PAYLOAD];
                let mut lats = Vec::with_capacity(256);
                while Instant::now() < deadline {
                    let t0 = Instant::now();
                    stream.write_all(&req).await.unwrap();
                    stream.read_exact(&mut resp).await.unwrap();
                    lats.push(t0.elapsed());
                    black_box(&resp);
                }
                (stream, lats)
            }));
        }

        let mut returned = Vec::with_capacity(handles.len());
        let mut all_lats = Vec::new();
        for h in handles {
            let (stream, lats) = h.await.unwrap();
            returned.push(stream);
            all_lats.extend(lats);
        }
        let elapsed = start.elapsed();
        (returned, all_lats, elapsed)
    }

    fn print_section(title: &str, subtitle: &str) {
        println!();
        println!("==========================================================================================================");
        println!(" {title}");
        println!(" {subtitle}");
        println!("==========================================================================================================");
    }

    // =========================================================================
    // Section 1: Steady-State Overhead (The Tradeoff — Healthy Workloads)
    // =========================================================================

    fn section_1_overhead() {
        print_section(
            "1. STEADY-STATE OVERHEAD (Healthy Workloads — What Turning Preemption On Costs)",
            "Compares the standard 4-mode matrix (disabled, gate, soft 1ms, hard 1ms) on uncontended workloads.",
        );

        let configs = standard_configs();

        // 1a. Micro spawn/join
        println!();
        println!("  [1a] Micro Spawn/Join (multi_thread, 4 workers, 400 x 500 empty tasks = 200,000 tasks)");
        println!(
            "  {:<22} {:>12} {:>12} {:>8} {:>8}",
            "Config", "Tasks/s", "Overhead", "Soft", "Hard"
        );
        println!("  {}", "-".repeat(66));
        let mut base_spawn_rate = 0.0;
        for (name, cfg) in &configs {
            let rt = build_mt(4, cfg.clone());
            // Warmup
            rt.block_on(async {
                let mut hs = Vec::with_capacity(500);
                for _ in 0..40 {
                    for i in 0..500usize {
                        hs.push(tokio::spawn(async move { black_box(i.wrapping_mul(3)) }));
                    }
                    for h in hs.drain(..) {
                        black_box(h.await.unwrap());
                    }
                }
            });
            let (s0, h0) = preempt_counts(&rt);
            let start = Instant::now();
            rt.block_on(async {
                let mut hs = Vec::with_capacity(500);
                for _ in 0..400 {
                    for i in 0..500usize {
                        hs.push(tokio::spawn(async move { black_box(i.wrapping_mul(3)) }));
                    }
                    for h in hs.drain(..) {
                        black_box(h.await.unwrap());
                    }
                }
            });
            let elapsed = start.elapsed();
            let (s1, h1) = preempt_counts(&rt);
            let rate = 200_000.0 / elapsed.as_secs_f64();
            if base_spawn_rate == 0.0 {
                base_spawn_rate = rate;
            }
            let delta = if *name == "disabled" {
                "base".to_string()
            } else {
                fmt_overhead(base_spawn_rate, rate, false)
            };
            println!(
                "  {:<22} {:>12} {:>12} {:>8} {:>8}",
                name,
                fmt_rate(rate),
                delta,
                s1 - s0,
                h1 - h0
            );
        }

        // 1b. Pure TCP Echo RPC service
        println!();
        println!("  [1b] Pure TCP Echo RPCs (multi_thread, 4 workers, 16 persistent conns, 350ms window)");
        println!(
            "  {:<22} {:>11} {:>11} {:>10} {:>10} {:>10} {:>6} {:>6}",
            "Config", "RPC/s", "Overhead", "p50", "p99", "max", "Soft", "Hard"
        );
        println!("  {}", "-".repeat(93));
        let mut base_rpc_rate = 0.0;
        for (name, cfg) in &configs {
            let rt = build_mt(4, cfg.clone());
            let (clients, servers) = setup_tcp_echo_pool(&rt, 16);
            // Warmup
            let (clients, _, _) = rt.block_on(run_tcp_window(clients, Duration::from_millis(100)));
            let (s0, h0) = preempt_counts(&rt);
            let (clients, lats, elapsed) =
                rt.block_on(run_tcp_window(clients, Duration::from_millis(350)));
            let (s1, h1) = preempt_counts(&rt);
            let rate = lats.len() as f64 / elapsed.as_secs_f64();
            let stats = LatencyStats::from_samples(lats);
            if base_rpc_rate == 0.0 {
                base_rpc_rate = rate;
            }
            let delta = if *name == "disabled" {
                "base".to_string()
            } else {
                fmt_overhead(base_rpc_rate, rate, false)
            };
            println!(
                "  {:<22} {:>11} {:>11} {:>10} {:>10} {:>10} {:>6} {:>6}",
                name,
                fmt_rate(rate),
                delta,
                fmt_dur(stats.p50),
                fmt_dur(stats.p99),
                fmt_dur(stats.max),
                s1 - s0,
                h1 - h0
            );
            teardown_tcp_echo_pool(&rt, clients, servers);
        }

        // 1c. Pure deterministic CPU batch (active hard preemption overhead)
        println!();
        println!("  [1c] Pure Deterministic CPU (multi_thread, 4 workers, 25 x 16 tasks x 2ms)");
        println!(
            "  {:<22} {:>12} {:>12} {:>8} {:>8}",
            "Config", "Wall Time", "Overhead", "Soft", "Hard"
        );
        println!("  {}", "-".repeat(66));
        let rounds = rounds_per_ms() * 2;
        let mut base_cpu_ms = 0.0;
        for (name, cfg) in &configs {
            let rt = build_mt(4, cfg.clone());
            // Warmup
            rt.block_on(async {
                let mut hs = Vec::with_capacity(16);
                for i in 0..16u64 {
                    hs.push(tokio::spawn(async move { compute_cpu_work(rounds, i + 1) }));
                }
                for h in hs {
                    black_box(h.await.unwrap());
                }
            });
            let (s0, h0) = preempt_counts(&rt);
            let start = Instant::now();
            rt.block_on(async {
                let mut hs = Vec::with_capacity(16);
                for batch in 0..25u64 {
                    for i in 0..16u64 {
                        hs.push(tokio::spawn(async move {
                            compute_cpu_work(rounds, batch * 31 + i + 1)
                        }));
                    }
                    let mut sum = 0u64;
                    for h in hs.drain(..) {
                        sum ^= h.await.unwrap();
                    }
                    black_box(sum);
                }
            });
            let elapsed = start.elapsed();
            let (s1, h1) = preempt_counts(&rt);
            let ms = elapsed.as_secs_f64() * 1_000.0;
            if base_cpu_ms == 0.0 {
                base_cpu_ms = ms;
            }
            let delta = if *name == "disabled" {
                "base".to_string()
            } else {
                fmt_overhead(base_cpu_ms, ms, true)
            };
            println!(
                "  {:<22} {:>12} {:>12} {:>8} {:>8}",
                name,
                fmt_dur(elapsed),
                delta,
                s1 - s0,
                h1 - h0
            );
        }
    }

    // =========================================================================
    // Section 2: Service Protection Under Non-Yielding CPU Hogs
    // =========================================================================

    fn run_service_under_cpu_hogs(label: &str, multi_thread: bool) {
        let workers = if multi_thread { 2 } else { 1 };
        let conns = if multi_thread { 4 } else { 2 };
        let burst_rounds = rounds_per_ms() * 8;
        let window = Duration::from_millis(450);

        println!();
        println!(
            "  [{label}] {workers} worker(s), {workers} non-yielding 8ms CPU hog(s), {conns} TCP conns, 450ms window"
        );
        println!(
            "  {:<22} {:>10} {:>8} {:>9} {:>9} {:>9} {:>9} {:>10} {:>5} {:>5}",
            "Config", "RPC/s", "Speedup", "p50", "p95", "p99", "max", "CPU Mops/s", "Soft", "Hard"
        );
        println!("  {}", "-".repeat(104));

        let configs = standard_configs();

        let mut base_rpc_rate = 0.0;

        for (name, cfg) in configs {
            let rt = if multi_thread {
                build_mt(workers, cfg)
            } else {
                build_ct(cfg, true)
            };
            let (clients, servers) = setup_tcp_echo_pool(&rt, conns);
            let stop = Arc::new(AtomicBool::new(false));
            let cpu_ops = Arc::new(AtomicU64::new(0));

            let (clients, lats, elapsed, soft_delta, hard_delta, ops) = if multi_thread {
                let mut bg = Vec::with_capacity(workers);
                for id in 0..workers {
                    let stop = Arc::clone(&stop);
                    let cpu_ops = Arc::clone(&cpu_ops);
                    bg.push(rt.spawn(async move {
                        let mut seed = id as u64 + 1;
                        while !stop.load(Relaxed) {
                            seed = compute_cpu_work_counted(burst_rounds, seed, &stop, &cpu_ops);
                            tokio::task::yield_now().await;
                        }
                        black_box(seed)
                    }));
                }
                // Warmup so spinners saturate workers before measurement
                let (clients, _, _) =
                    rt.block_on(run_tcp_window(clients, Duration::from_millis(100)));
                cpu_ops.store(0, Relaxed);
                let (s0, h0) = preempt_counts(&rt);
                let (clients, lats, elapsed) = rt.block_on(run_tcp_window(clients, window));
                let (s1, h1) = preempt_counts(&rt);
                let ops = cpu_ops.load(Relaxed);

                stop.store(true, Relaxed);
                rt.block_on(async {
                    for h in bg {
                        let _ = h.await;
                    }
                });
                (clients, lats, elapsed, s1 - s0, h1 - h0, ops)
            } else {
                let (clients, lats, elapsed, s0, h0, s1, h1, ops) = rt.block_on(async {
                    let stop_bg = Arc::clone(&stop);
                    let cpu_ops_bg = Arc::clone(&cpu_ops);
                    let spinner = tokio::spawn(async move {
                        let mut seed = 1u64;
                        while !stop_bg.load(Relaxed) {
                            seed =
                                compute_cpu_work_counted(burst_rounds, seed, &stop_bg, &cpu_ops_bg);
                            tokio::task::yield_now().await;
                        }
                        black_box(seed)
                    });
                    let (clients, _, _) = run_tcp_window(clients, Duration::from_millis(100)).await;
                    cpu_ops.store(0, Relaxed);
                    let (s0, h0) = preempt_counts(&rt);
                    let (clients, lats, elapsed) = run_tcp_window(clients, window).await;
                    let (s1, h1) = preempt_counts(&rt);
                    let ops = cpu_ops.load(Relaxed);

                    stop.store(true, Relaxed);
                    let _ = spinner.await;
                    (clients, lats, elapsed, s0, h0, s1, h1, ops)
                });
                (clients, lats, elapsed, s1 - s0, h1 - h0, ops)
            };

            let rpc_rate = lats.len() as f64 / elapsed.as_secs_f64();
            let cpu_mops = ops as f64 / elapsed.as_secs_f64() / 1_000_000.0;
            let stats = LatencyStats::from_samples(lats);
            if base_rpc_rate == 0.0 {
                base_rpc_rate = rpc_rate.max(1.0);
            }
            let speedup = if name == "disabled" {
                "1.00x".to_string()
            } else {
                fmt_speedup(rpc_rate / base_rpc_rate)
            };
            println!(
                "  {:<22} {:>10} {:>8} {:>9} {:>9} {:>9} {:>9} {:>10.1} {:>5} {:>5}",
                name,
                fmt_rate(rpc_rate),
                speedup,
                fmt_dur(stats.p50),
                fmt_dur(stats.p95),
                fmt_dur(stats.p99),
                fmt_dur(stats.max),
                cpu_mops,
                soft_delta,
                hard_delta
            );
            teardown_tcp_echo_pool(&rt, clients, servers);
        }
    }

    fn section_2_cpu_hogs() {
        print_section(
            "2. SERVICE PROTECTION UNDER NON-YIELDING CPU HOGS (Tail Latency + Fair CPU Sharing)",
            "TCP RPCs sharing workers with synchronous 8ms CPU bursts (no .await). Shows RPC p99 + CPU Mops/s.",
        );
        run_service_under_cpu_hogs("2a: multi_thread", true);
        run_service_under_cpu_hogs("2b: current_thread", false);
    }

    // =========================================================================
    // Section 3: Cooperative Starvation — Always-Ready mpsc Channel Flood
    // =========================================================================

    fn section_3_coop_mpsc_starvation() {
        print_section(
            "3. COOPERATIVE STARVATION: ALWAYS-READY mpsc FLOOD (Gate vs Soft vs Hard Scheduling)",
            "2 workers, 2 always-ready mpsc loops (~250µs/msg -> 32ms per 128-unit coop budget) + 4 TCP conns.",
        );

        let item_rounds = (rounds_per_ms() / 4).max(1);
        let window = Duration::from_millis(450);
        let configs = standard_configs();

        println!();
        println!(
            "  {:<22} {:>10} {:>8} {:>9} {:>9} {:>9} {:>9} {:>9} {:>6} {:>6}",
            "Config", "RPC/s", "Speedup", "p50", "p95", "p99", "max", "mpsc/s", "Soft", "Hard"
        );
        println!("  {}", "-".repeat(106));

        let mut base_rpc_rate = 0.0;

        for (name, cfg) in configs {
            let rt = build_mt(2, cfg);
            let (clients, servers) = setup_tcp_echo_pool(&rt, 4);
            let stop = Arc::new(AtomicBool::new(false));
            let mpsc_msgs = Arc::new(AtomicU64::new(0));
            let mut bg = Vec::with_capacity(2);

            for id in 0..2u64 {
                let stop = Arc::clone(&stop);
                let mpsc_msgs = Arc::clone(&mpsc_msgs);
                bg.push(rt.spawn(async move {
                    let (tx, mut rx) = mpsc::channel::<u64>(2);
                    let _ = tx.try_send(id + 1);
                    let mut acc = id + 1;
                    while !stop.load(Relaxed) {
                        if let Some(v) = rx.recv().await {
                            let _ = tx.try_send(v.wrapping_add(1));
                            acc = compute_cpu_work(item_rounds, acc ^ v);
                            mpsc_msgs.fetch_add(1, Relaxed);
                        }
                    }
                    black_box(acc)
                }));
            }

            let (clients, _, _) = rt.block_on(run_tcp_window(clients, Duration::from_millis(100)));
            mpsc_msgs.store(0, Relaxed);
            let (s0, h0) = preempt_counts(&rt);
            let (clients, lats, elapsed) = rt.block_on(run_tcp_window(clients, window));
            let (s1, h1) = preempt_counts(&rt);
            let msgs = mpsc_msgs.load(Relaxed);

            stop.store(true, Relaxed);
            rt.block_on(async {
                for h in bg {
                    let _ = h.await;
                }
            });

            let rpc_rate = lats.len() as f64 / elapsed.as_secs_f64();
            let msg_rate = msgs as f64 / elapsed.as_secs_f64();
            let stats = LatencyStats::from_samples(lats);
            if base_rpc_rate == 0.0 {
                base_rpc_rate = rpc_rate.max(1.0);
            }
            let speedup = if name == "disabled" {
                "1.00x".to_string()
            } else {
                fmt_speedup(rpc_rate / base_rpc_rate)
            };
            println!(
                "  {:<22} {:>10} {:>8} {:>9} {:>9} {:>9} {:>9} {:>9} {:>6} {:>6}",
                name,
                fmt_rate(rpc_rate),
                speedup,
                fmt_dur(stats.p50),
                fmt_dur(stats.p95),
                fmt_dur(stats.p99),
                fmt_dur(stats.max),
                fmt_rate(msg_rate),
                s1 - s0,
                h1 - h0
            );
            teardown_tcp_echo_pool(&rt, clients, servers);
        }
    }

    // =========================================================================
    // Section 4: Sub-Millisecond Priority Signal Gate (Zero Sysmon)
    // =========================================================================

    fn section_4_signal_gate_backpressure() {
        print_section(
            "4. COMPOSABLE GATE POWER: SUB-MILLISECOND PRIORITY SIGNAL (Zero Sysmon Thread)",
            "External thread flips Arc<Signal> + sends urgent request while current_thread runs 100µs mpsc items.",
        );

        let item_rounds = (rounds_per_ms() / 10).max(1);
        let probes = 60usize;

        println!();
        println!(
            "  {:<22} {:>10} {:>10} {:>10} {:>10} {:>12} {:>6} {:>6}",
            "Config", "p50", "p95", "p99", "max", "p99 Speedup", "Soft", "Hard"
        );
        println!("  {}", "-".repeat(93));

        let mut base_p99_ns = 0.0;

        for mode in 0..4 {
            let urgent = Arc::new(Signal::new());
            let (name, cfg, use_signal) = match mode {
                0 => ("disabled", None, false),
                1 => (
                    "gate (Arc<Signal>)",
                    Some(PreemptionConfig::new(Soft).with_gate(Arc::clone(&urgent))),
                    true,
                ),
                2 => (
                    "soft (1ms)",
                    Some(soft_sysmon_config(REPORT_QUANTUM)),
                    false,
                ),
                _ => (
                    "hard (1ms)",
                    Some(hard_only_config(REPORT_QUANTUM, true)),
                    false,
                ),
            };

            let rt = build_ct(cfg, true);
            let stop = Arc::new(AtomicBool::new(false));
            let (urgent_tx, mut urgent_rx) = mpsc::unbounded_channel::<Instant>();
            let (ack_tx, ack_rx) = std::sync::mpsc::channel::<Duration>();

            let stop_driver = Arc::clone(&stop);
            let urgent_driver = Arc::clone(&urgent);
            let driver_thread = std::thread::spawn(move || {
                // Give the consumer loop a moment to start spinning.
                std::thread::sleep(Duration::from_millis(15));
                let mut lats = Vec::with_capacity(probes);
                for _ in 0..probes {
                    std::thread::sleep(Duration::from_millis(2));
                    let sent = Instant::now();
                    if use_signal {
                        urgent_driver.request();
                    }
                    if urgent_tx.send(sent).is_err() {
                        break;
                    }
                    if let Ok(lat) = ack_rx.recv() {
                        lats.push(lat);
                    }
                }
                stop_driver.store(true, Relaxed);
                lats
            });

            let (s0, h0) = preempt_counts(&rt);
            rt.block_on(async {
                let stop_bg = Arc::clone(&stop);
                let consumer = tokio::spawn(async move {
                    let (tx, mut rx) = mpsc::channel::<u64>(2);
                    let _ = tx.try_send(1);
                    let mut acc = 1u64;
                    while !stop_bg.load(Relaxed) {
                        if let Some(v) = rx.recv().await {
                            let _ = tx.try_send(v.wrapping_add(1));
                            acc = compute_cpu_work(item_rounds, acc ^ v);
                        }
                    }
                    black_box(acc)
                });

                let urgent_handler = Arc::clone(&urgent);
                while let Some(sent) = urgent_rx.recv().await {
                    let lat = sent.elapsed();
                    urgent_handler.clear();
                    let _ = ack_tx.send(lat);
                }

                let _ = consumer.await;
            });
            let (s1, h1) = preempt_counts(&rt);
            let lats = driver_thread.join().unwrap();
            let stats = LatencyStats::from_samples(lats);
            let p99_ns = stats.p99.as_nanos().max(1) as f64;
            if base_p99_ns == 0.0 {
                base_p99_ns = p99_ns;
            }
            let speedup = if mode == 0 {
                "1.00x".to_string()
            } else {
                fmt_speedup(base_p99_ns / p99_ns)
            };
            println!(
                "  {:<22} {:>10} {:>10} {:>10} {:>10} {:>12} {:>6} {:>6}",
                name,
                fmt_dur(stats.p50),
                fmt_dur(stats.p95),
                fmt_dur(stats.p99),
                fmt_dur(stats.max),
                speedup,
                s1 - s0,
                h1 - h0
            );
        }
    }

    // =========================================================================
    // Section 5: Timer & Heartbeat SLA Accuracy Under Non-Yielding CPU Load
    // =========================================================================

    fn section_5_timer_sla() {
        print_section(
            "5. TIMER & HEARTBEAT SLA ACCURACY UNDER CPU LOAD",
            "Periodic 2ms sleep on current_thread alongside a non-yielding 10ms CPU hog (450ms window, 5ms SLA).",
        );

        let period = Duration::from_millis(2);
        let sla_overshoot = Duration::from_millis(3); // total > 5ms
        let burst_rounds = rounds_per_ms() * 10;
        let window = Duration::from_millis(450);

        let configs = standard_configs();

        println!();
        println!(
            "  {:<22} {:>7} {:>10} {:>10} {:>10} {:>14} {:>6} {:>6}",
            "Config", "Ticks", "p50 over", "p99 over", "max over", ">5ms SLA Miss", "Soft", "Hard"
        );
        println!("  {}", "-".repeat(92));

        for (name, cfg) in configs {
            let rt = build_ct(cfg, true);
            let (s0, h0) = preempt_counts(&rt);
            let overshoots = rt.block_on(async {
                let stop = Arc::new(AtomicBool::new(false));
                let stop_bg = Arc::clone(&stop);
                let spinner = tokio::spawn(async move {
                    let mut seed = 1u64;
                    while !stop_bg.load(Relaxed) {
                        seed = compute_cpu_work_stoppable(burst_rounds, seed, &stop_bg);
                        tokio::task::yield_now().await;
                    }
                    black_box(seed)
                });

                let start = Instant::now();
                let mut samples = Vec::with_capacity(256);
                while start.elapsed() < window {
                    let t0 = Instant::now();
                    tokio::time::sleep(period).await;
                    samples.push(t0.elapsed().saturating_sub(period));
                }

                stop.store(true, Relaxed);
                let _ = spinner.await;
                samples
            });
            let (s1, h1) = preempt_counts(&rt);

            let ticks = overshoots.len();
            let misses = overshoots.iter().filter(|&&d| d > sla_overshoot).count();
            let miss_pct = if ticks == 0 {
                0.0
            } else {
                misses as f64 * 100.0 / ticks as f64
            };
            let stats = LatencyStats::from_samples(overshoots);
            println!(
                "  {:<22} {:>7} {:>10} {:>10} {:>10} {:>13.1}% {:>6} {:>6}",
                name,
                ticks,
                fmt_dur(stats.p50),
                fmt_dur(stats.p99),
                fmt_dur(stats.max),
                miss_pct,
                s1 - s0,
                h1 - h0
            );
        }
    }

    // =========================================================================
    // Section 6: Why Composable Policies Matter (3 Side-by-Side A/Bs)
    // =========================================================================

    fn section_6_composable_policies() {
        print_section(
            "6. WHY COMPOSABLE POLICIES MATTER (Work-Aware, Tiered Escalation, CPU-Time Clock)",
            "Demonstrates why explicit Policy/Stage/Clock composition beats a single on/off preemption toggle.",
        );

        // 6a. Work-Aware vs Blind on an uncontended CPU task
        println!();
        println!("  [6a] Work-Aware (.when(has_pending_work)) vs Blind Hard Preemption (uncontended 80ms CPU task)");
        println!(
            "  {:<28} {:>12} {:>12} {:>14}",
            "Config", "Wall Time", "Overhead", "Hard Preempts"
        );
        println!("  {}", "-".repeat(70));

        let rounds_80ms = rounds_per_ms() * 80;
        let a_configs: Vec<(&str, Option<PreemptionConfig>)> = vec![
            ("disabled", None),
            (
                "hard (work-aware, 1ms)",
                Some(hard_only_config(Duration::from_millis(1), true)),
            ),
            (
                "hard (blind, no .when, 1ms)",
                Some(hard_only_config(Duration::from_millis(1), false)),
            ),
        ];
        let mut base_ms = 0.0;
        for (name, cfg) in a_configs {
            // No drivers enabled and no sibling tasks -> runtime is completely uncontended.
            let rt = build_ct(cfg, false);
            let (_, h0) = preempt_counts(&rt);
            let start = Instant::now();
            rt.block_on(async {
                black_box(compute_cpu_work(rounds_80ms, 42));
            });
            let elapsed = start.elapsed();
            let (_, h1) = preempt_counts(&rt);
            let ms = elapsed.as_secs_f64() * 1_000.0;
            if base_ms == 0.0 {
                base_ms = ms;
            }
            let delta = if name == "disabled" {
                "base".to_string()
            } else {
                fmt_overhead(base_ms, ms, true)
            };
            println!(
                "  {:<28} {:>12} {:>12} {:>14}",
                name,
                fmt_dur(elapsed),
                delta,
                h1 - h0
            );
        }

        // 6b. Tiered (soft, hard) vs soft-only vs hard-only on mixed cooperative + blocking tasks
        println!();
        println!("  [6b] Tiered (soft, hard) vs Soft-Only vs Hard-Only on Mixed Cooperative (200µs mpsc) + Blocking (8ms CPU)");
        println!(
            "  {:<30} {:>10} {:>10} {:>14} {:>14}",
            "Config", "Probe p50", "Probe p99", "Soft Preempts", "Hard Preempts"
        );
        println!("  {}", "-".repeat(82));

        let b_configs: Vec<(&str, PreemptionConfig)> = vec![
            (
                "soft-only (0.5ms)",
                soft_sysmon_config(Duration::from_micros(500)),
            ),
            (
                "hard-only (2ms)",
                hard_only_config(Duration::from_millis(2), true),
            ),
            (
                "tiered (soft 0.5ms, hard 2ms)",
                hard_tiered_config(Duration::from_micros(500), Duration::from_millis(2)),
            ),
        ];
        let coop_rounds = (rounds_per_ms() / 5).max(1);
        let block_rounds = rounds_per_ms() * 8;
        for (name, cfg) in b_configs {
            let rt = build_ct(Some(cfg), true);
            let (s0, h0) = preempt_counts(&rt);
            let lats = rt.block_on(async {
                let stop = Arc::new(AtomicBool::new(false));
                let stop_c = Arc::clone(&stop);
                let coop_task = tokio::spawn(async move {
                    let (tx, mut rx) = mpsc::channel::<u64>(2);
                    let _ = tx.try_send(1);
                    let mut acc = 1u64;
                    while !stop_c.load(Relaxed) {
                        if let Some(v) = rx.recv().await {
                            let _ = tx.try_send(v.wrapping_add(1));
                            acc = compute_cpu_work(coop_rounds, acc ^ v);
                        }
                    }
                    black_box(acc)
                });
                let stop_b = Arc::clone(&stop);
                let blocking_task = tokio::spawn(async move {
                    let mut seed = 7u64;
                    while !stop_b.load(Relaxed) {
                        seed = compute_cpu_work_stoppable(block_rounds, seed, &stop_b);
                        tokio::time::sleep(Duration::from_millis(12)).await;
                    }
                    black_box(seed)
                });

                let start = Instant::now();
                let mut samples = Vec::new();
                while start.elapsed() < Duration::from_millis(350) {
                    let t0 = Instant::now();
                    tokio::time::sleep(Duration::from_millis(3)).await;
                    samples.push(t0.elapsed().saturating_sub(Duration::from_millis(3)));
                }

                stop.store(true, Relaxed);
                let _ = coop_task.await;
                let _ = blocking_task.await;
                samples
            });
            let (s1, h1) = preempt_counts(&rt);
            let stats = LatencyStats::from_samples(lats);
            println!(
                "  {:<30} {:>10} {:>10} {:>14} {:>14}",
                name,
                fmt_dur(stats.p50),
                fmt_dur(stats.p99),
                s1 - s0,
                h1 - h0
            );
        }

        // 6c. CPU-time monitor vs WallClock on 0%-CPU blocking wait vs 100%-CPU burn
        println!();
        println!("  [6c] CPU-Time Monitor (with_cpu_monitor) vs WallClock (10 x 6ms wait vs 10 x 6ms CPU burn, q=2ms)");
        println!(
            "  {:<28} {:>24} {:>24}",
            "Monitor", "Preempts on 0%-CPU Wait", "Preempts on 100%-CPU Burn"
        );
        println!("  {}", "-".repeat(80));

        let wall_cfg = PreemptionConfig::new(Soft)
            .with_monitor(
                WallClock,
                SumMeter::<Duration>::new(),
                once(
                    Threshold::fixed(Duration::from_millis(2), Action::Yield)
                        .when(PreemptContext::has_pending_work),
                    deliver(Soft),
                ),
            )
            .tick_interval(Duration::from_millis(1));
        let cpu_cfg = PreemptionConfig::new(Soft)
            .with_cpu_monitor(
                SumMeter::<Duration>::new(),
                once(
                    Threshold::fixed(Duration::from_millis(2), Action::Yield)
                        .when(PreemptContext::has_pending_work),
                    deliver(Soft),
                ),
            )
            .tick_interval(Duration::from_millis(1));

        let rounds_6ms = rounds_per_ms() * 6;
        for (name, cfg) in [
            ("WallClock (2ms)", wall_cfg),
            ("with_cpu_monitor (2ms)", cpu_cfg),
        ] {
            let rt = build_ct(Some(cfg), true);

            // Phase A: 0%-CPU blocking waits (e.g., short synchronous sleep/wait)
            let (s0, _) = preempt_counts(&rt);
            rt.block_on(async {
                for _ in 0..10 {
                    std::thread::sleep(Duration::from_millis(6));
                    tokio::task::coop::consume_budget().await;
                }
            });
            let (s1, _) = preempt_counts(&rt);
            let wait_preempts = s1 - s0;

            // Phase B: 100%-CPU burn
            let (s2, _) = preempt_counts(&rt);
            rt.block_on(async {
                let mut acc = 1u64;
                for _ in 0..10 {
                    acc = compute_cpu_work(rounds_6ms, acc);
                    tokio::task::coop::consume_budget().await;
                }
                black_box(acc);
            });
            let (s3, _) = preempt_counts(&rt);
            let burn_preempts = s3 - s2;

            println!("  {:<28} {:>24} {:>24}", name, wait_preempts, burn_preempts);
        }
    }

    pub fn run() {
        let filters: Vec<String> = std::env::args()
            .skip(1)
            .filter(|a| !a.starts_with('-'))
            .map(|a| a.to_lowercase())
            .collect();
        let should_run = |tags: &[&str]| -> bool {
            filters.is_empty()
                || filters
                    .iter()
                    .any(|f| tags.iter().any(|t| t.contains(f.as_str())))
        };

        let r_per_ms = rounds_per_ms();
        let total_start = Instant::now();

        println!("Tokio Runtime Preemption Benchmark Report");
        println!(
            "Target: {}-{} | Calibrated CPU loop: {:.2} M rounds/ms",
            std::env::consts::ARCH,
            std::env::consts::OS,
            r_per_ms as f64 / 1_000_000.0
        );
        println!(
            "Standard matrix (Sections 1-5): disabled | gate (no Sysmon) | soft (Sysmon 1ms) | hard (Sysmon 1ms)"
        );

        if should_run(&["1", "overhead", "baseline", "cost"]) {
            section_1_overhead();
        }
        if should_run(&["2", "hog", "cpu", "service", "rpc"]) {
            section_2_cpu_hogs();
        }
        if should_run(&["3", "mpsc", "coop", "starvation"]) {
            section_3_coop_mpsc_starvation();
        }
        if should_run(&["4", "gate", "signal", "backpressure"]) {
            section_4_signal_gate_backpressure();
        }
        if should_run(&["5", "timer", "sla", "heartbeat"]) {
            section_5_timer_sla();
        }
        if should_run(&["6", "policy", "composable", "tiered", "clock"]) {
            section_6_composable_policies();
        }

        println!();
        println!(
            "Completed report in {:.2}s.",
            total_start.elapsed().as_secs_f64()
        );
    }
}

#[cfg(all(tokio_unstable, feature = "preempt-hard", not(loom)))]
fn main() {
    report::run();
}

#[cfg(not(all(tokio_unstable, feature = "preempt-hard", not(loom))))]
fn main() {
    eprintln!(
        "rt_preempt_report requires RUSTFLAGS=\"--cfg tokio_unstable\" and --features preempt-hard"
    );
}
