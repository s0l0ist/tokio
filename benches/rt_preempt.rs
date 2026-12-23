//! Benchmarks comparing Tokio runtime latency and throughput with preemption
//! disabled, soft preemption, and hard preemption across baseline, noisy-neighbor,
//! pure I/O, pure CPU, and mixed I/O + CPU workloads.
//!
//! Run with:
//! `RUSTFLAGS="--cfg tokio_unstable" cargo +preempt-std bench -p benches --features preempt-hard --bench rt_preempt`

#[cfg(all(tokio_unstable, feature = "preempt-hard", not(loom)))]
mod bench {
    use std::hint::black_box;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    use std::sync::{Arc, OnceLock};
    use std::time::{Duration, Instant};

    use criterion::{BenchmarkId, Criterion, Throughput};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::runtime::preempt::{
        clock::WallClock,
        meter::SumMeter,
        monitor::{deliver, once, stage, Stage},
        policy::{Action, Periodic, Policy, Threshold},
        protocol::{Hard, Soft},
        PreemptContext, PreemptionConfig,
    };
    use tokio::runtime::{Builder, Runtime};
    use tokio::sync::oneshot;
    use tokio::task::JoinHandle;

    const MT_WORKERS: usize = 2;
    const MT_THRUPUT_WORKERS: usize = 4;
    const BASELINE_TASKS: usize = 500;
    const NOISY_BURST: Duration = Duration::from_millis(8);
    const COOP_STEP_SPIN: Duration = Duration::from_micros(250);
    const PROBE_HOPS: usize = 8;

    const IO_PAYLOAD: usize = 256;
    const IO_MT_CONNS: usize = 16;
    const IO_MT_MSGS_PER_CONN: usize = 32;
    const IO_CT_CONNS: usize = 8;
    const IO_CT_MSGS_PER_CONN: usize = 32;

    const CPU_MT_TASKS: usize = 16;
    const CPU_CT_TASKS: usize = 4;

    const MIXED_MT_CONNS: usize = 4;
    const MIXED_MT_MSGS_PER_CONN: usize = 4;
    const MIXED_CT_CONNS: usize = 2;
    const MIXED_CT_MSGS_PER_CONN: usize = 4;

    #[derive(Clone, Copy)]
    enum Mode {
        Disabled,
        Soft,
        Hard,
    }

    impl Mode {
        fn name(self) -> &'static str {
            match self {
                Self::Disabled => "disabled",
                Self::Soft => "soft",
                Self::Hard => "hard",
            }
        }
    }

    const ALL_MODES: [Mode; 3] = [Mode::Disabled, Mode::Soft, Mode::Hard];

    fn soft_config(soft_q: Duration) -> PreemptionConfig {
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

    fn hard_config(soft_q: Duration, hard_q: Duration) -> PreemptionConfig {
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

    fn build_mt(workers: usize, mode: Mode, soft_q: Duration, hard_q: Duration) -> Runtime {
        let mut builder = Builder::new_multi_thread();
        builder.worker_threads(workers).enable_all();
        match mode {
            Mode::Disabled => {}
            Mode::Soft => {
                builder.preemption(soft_config(soft_q));
            }
            Mode::Hard => {
                builder.preemption(hard_config(soft_q, hard_q));
            }
        }
        builder
            .build()
            .expect("failed to build multi_thread runtime")
    }

    fn build_ct(mode: Mode, soft_q: Duration, hard_q: Duration) -> Runtime {
        let mut builder = Builder::new_current_thread();
        builder.enable_all();
        match mode {
            Mode::Disabled => {}
            Mode::Soft => {
                builder.preemption(soft_config(soft_q));
            }
            Mode::Hard => {
                builder.preemption(hard_config(soft_q, hard_q));
            }
        }
        builder
            .build()
            .expect("failed to build current_thread runtime")
    }

    /// Wall-clock CPU spin for latency benchmarks.
    fn spin_cpu(dur: Duration, stop: &AtomicBool) {
        let start = Instant::now();
        let mut acc: u64 = 1;
        while start.elapsed() < dur && !stop.load(Relaxed) {
            for _ in 0..512 {
                acc = acc.wrapping_mul(6364136223846793005).wrapping_add(1);
            }
            black_box(acc);
        }
    }

    /// Deterministic serial data-dependent CPU work: every mode executes the
    /// exact same number of instructions regardless of preemption.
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

    /// Same deterministic work broken into chunks that check `stop` so
    /// background spinners exit promptly during teardown without adding
    /// `Instant::now()` syscalls.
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

    /// Calibrates how many `compute_cpu_work` rounds take ~1 ms on this CPU
    /// once per process so all modes execute identical deterministic work.
    fn rounds_per_ms() -> u64 {
        static CALIBRATED: OnceLock<u64> = OnceLock::new();
        *CALIBRATED.get_or_init(|| {
            // Warm up before calibrating.
            let _ = compute_cpu_work(200_000, 7);
            let sample_rounds = 2_000_000u64;
            let start = Instant::now();
            let _ = compute_cpu_work(sample_rounds, 11);
            let nanos = start.elapsed().as_nanos().max(1);
            let per_ms = (u128::from(sample_rounds) * 1_000_000 / nanos) as u64;
            per_ms.max(10_000)
        })
    }

    /// Sets up `conns` persistent TCP loopback echo connections (with
    /// `TCP_NODELAY`) so steady-state RPC throughput is measured without bind,
    /// handshake, or TIME_WAIT noise.
    fn setup_tcp_echo_pool(rt: &Runtime, conns: usize) -> (Vec<TcpStream>, Vec<JoinHandle<()>>) {
        rt.block_on(async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();

            let mut clients = Vec::with_capacity(conns);
            let mut servers = Vec::with_capacity(conns);

            for _ in 0..conns {
                let connect_fut = TcpStream::connect(addr);
                let accept_fut = listener.accept();
                let (client_res, accept_res) = tokio::join!(connect_fut, accept_fut);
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

    async fn run_tcp_rpc_batch(
        mut clients: Vec<TcpStream>,
        msgs_per_conn: usize,
    ) -> Vec<TcpStream> {
        let mut handles = Vec::with_capacity(clients.len());
        for mut stream in clients.drain(..) {
            handles.push(tokio::spawn(async move {
                let req = [0xA5u8; IO_PAYLOAD];
                let mut resp = [0u8; IO_PAYLOAD];
                for _ in 0..msgs_per_conn {
                    stream.write_all(&req).await.unwrap();
                    stream.read_exact(&mut resp).await.unwrap();
                    black_box(&resp);
                }
                stream
            }));
        }
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            out.push(h.await.unwrap());
        }
        out
    }

    fn teardown_tcp_echo_pool(rt: &Runtime, clients: Vec<TcpStream>, servers: Vec<JoinHandle<()>>) {
        drop(clients);
        rt.block_on(async {
            for s in servers {
                let _ = s.await;
            }
        });
    }

    // =========================================================================
    // 1. Baseline spawn throughput (no noisy neighbor)
    // =========================================================================

    fn baseline_spawn_throughput(c: &mut Criterion) {
        let mut group = c.benchmark_group("preempt_baseline_spawn_mt");
        group.throughput(Throughput::Elements(BASELINE_TASKS as u64));
        let soft_q = Duration::from_millis(10);
        let hard_q = Duration::from_millis(20);

        for mode in ALL_MODES {
            let rt = build_mt(MT_WORKERS, mode, soft_q, hard_q);
            let mut handles = Vec::with_capacity(BASELINE_TASKS);

            group.bench_with_input(BenchmarkId::from_parameter(mode.name()), &mode, |b, _| {
                b.iter(|| {
                    rt.block_on(async {
                        for i in 0..BASELINE_TASKS {
                            handles.push(tokio::spawn(async move { black_box(i.wrapping_mul(3)) }));
                        }
                        for h in handles.drain(..) {
                            black_box(h.await.unwrap());
                        }
                    });
                });
            });
        }

        group.finish();
    }

    // =========================================================================
    // 2. Noisy-neighbor probe latency (MT & CT, cooperative & non-yielding)
    // =========================================================================

    fn noisy_neighbor_coop_mt(c: &mut Criterion) {
        let mut group = c.benchmark_group("preempt_noisy_neighbor_coop_mt");
        group.sample_size(20);
        let soft_q = Duration::from_micros(500);
        let hard_q = Duration::from_millis(2);

        for mode in ALL_MODES {
            let rt = build_mt(MT_WORKERS, mode, soft_q, hard_q);
            let stop = Arc::new(AtomicBool::new(false));
            let mut bg = Vec::with_capacity(MT_WORKERS);

            for _ in 0..MT_WORKERS {
                let stop = Arc::clone(&stop);
                bg.push(rt.spawn(async move {
                    while !stop.load(Relaxed) {
                        // Each step takes ~250us before consuming 1 coop unit:
                        // Tokio's fixed 128-unit budget alone takes ~32ms to
                        // yield, whereas time-based soft preemption yields at
                        // `soft_q` (~500us).
                        spin_cpu(COOP_STEP_SPIN, &stop);
                        tokio::task::coop::consume_budget().await;
                    }
                }));
            }

            group.bench_with_input(BenchmarkId::from_parameter(mode.name()), &mode, |b, _| {
                b.iter(|| {
                    rt.block_on(async {
                        for _ in 0..PROBE_HOPS {
                            let (tx, rx) = oneshot::channel();
                            tokio::spawn(async move {
                                let _ = tx.send(black_box(42usize));
                            });
                            black_box(rx.await.unwrap());
                        }
                    });
                });
            });

            stop.store(true, Relaxed);
            rt.block_on(async {
                for h in bg {
                    let _ = h.await;
                }
            });
        }

        group.finish();
    }

    fn noisy_neighbor_coop_ct(c: &mut Criterion) {
        let mut group = c.benchmark_group("preempt_noisy_neighbor_coop_ct");
        group.sample_size(20);
        let soft_q = Duration::from_micros(500);
        let hard_q = Duration::from_millis(2);

        for mode in ALL_MODES {
            let rt = build_ct(mode, soft_q, hard_q);

            group.bench_with_input(BenchmarkId::from_parameter(mode.name()), &mode, |b, _| {
                b.iter_custom(|iters| {
                    rt.block_on(async {
                        let stop = Arc::new(AtomicBool::new(false));
                        let stop_bg = Arc::clone(&stop);
                        let spinner = tokio::spawn(async move {
                            while !stop_bg.load(Relaxed) {
                                spin_cpu(COOP_STEP_SPIN, &stop_bg);
                                tokio::task::coop::consume_budget().await;
                            }
                        });

                        let start = Instant::now();
                        for _ in 0..iters {
                            for _ in 0..PROBE_HOPS {
                                let (tx, rx) = oneshot::channel();
                                tokio::spawn(async move {
                                    let _ = tx.send(black_box(42usize));
                                });
                                black_box(rx.await.unwrap());
                            }
                        }
                        let elapsed = start.elapsed();

                        stop.store(true, Relaxed);
                        let _ = spinner.await;
                        elapsed
                    })
                });
            });
        }

        group.finish();
    }

    fn noisy_neighbor_blocking_cpu_mt(c: &mut Criterion) {
        let mut group = c.benchmark_group("preempt_noisy_neighbor_cpu_mt");
        group.sample_size(20);
        let soft_q = Duration::from_micros(500);
        let hard_q = Duration::from_millis(1);

        for mode in ALL_MODES {
            let rt = build_mt(MT_WORKERS, mode, soft_q, hard_q);
            let stop = Arc::new(AtomicBool::new(false));
            let mut bg = Vec::with_capacity(MT_WORKERS);

            for _ in 0..MT_WORKERS {
                let stop = Arc::clone(&stop);
                bg.push(rt.spawn(async move {
                    while !stop.load(Relaxed) {
                        spin_cpu(NOISY_BURST, &stop);
                        tokio::task::yield_now().await;
                    }
                }));
            }

            group.bench_with_input(BenchmarkId::from_parameter(mode.name()), &mode, |b, _| {
                b.iter(|| {
                    rt.block_on(async {
                        for _ in 0..PROBE_HOPS {
                            let (tx, rx) = oneshot::channel();
                            tokio::spawn(async move {
                                let _ = tx.send(black_box(42usize));
                            });
                            black_box(rx.await.unwrap());
                        }
                    });
                });
            });

            stop.store(true, Relaxed);
            rt.block_on(async {
                for h in bg {
                    let _ = h.await;
                }
            });
        }

        group.finish();
    }

    fn noisy_neighbor_blocking_cpu_ct(c: &mut Criterion) {
        let mut group = c.benchmark_group("preempt_noisy_neighbor_cpu_ct");
        group.sample_size(20);
        let soft_q = Duration::from_micros(500);
        let hard_q = Duration::from_millis(1);

        for mode in ALL_MODES {
            let rt = build_ct(mode, soft_q, hard_q);

            group.bench_with_input(BenchmarkId::from_parameter(mode.name()), &mode, |b, _| {
                b.iter_custom(|iters| {
                    rt.block_on(async {
                        let stop = Arc::new(AtomicBool::new(false));
                        let stop_bg = Arc::clone(&stop);
                        let spinner = tokio::spawn(async move {
                            while !stop_bg.load(Relaxed) {
                                spin_cpu(NOISY_BURST, &stop_bg);
                                tokio::task::yield_now().await;
                            }
                        });

                        let start = Instant::now();
                        for _ in 0..iters {
                            for _ in 0..PROBE_HOPS {
                                let (tx, rx) = oneshot::channel();
                                tokio::spawn(async move {
                                    let _ = tx.send(black_box(42usize));
                                });
                                black_box(rx.await.unwrap());
                            }
                        }
                        let elapsed = start.elapsed();

                        stop.store(true, Relaxed);
                        let _ = spinner.await;
                        elapsed
                    })
                });
            });
        }

        group.finish();
    }

    // =========================================================================
    // 3. Real-world throughput: Pure I/O (TCP loopback echo RPCs/sec)
    // =========================================================================

    fn throughput_io_mt(c: &mut Criterion) {
        let total_rpcs = (IO_MT_CONNS * IO_MT_MSGS_PER_CONN) as u64;
        let mut group = c.benchmark_group("preempt_throughput_io_mt");
        group.throughput(Throughput::Elements(total_rpcs));
        group.sample_size(30);
        let soft_q = Duration::from_millis(5);
        let hard_q = Duration::from_millis(10);

        for mode in ALL_MODES {
            let rt = build_mt(MT_THRUPUT_WORKERS, mode, soft_q, hard_q);
            let (mut clients, servers) = setup_tcp_echo_pool(&rt, IO_MT_CONNS);

            group.bench_with_input(BenchmarkId::from_parameter(mode.name()), &mode, |b, _| {
                b.iter(|| {
                    clients = rt.block_on(run_tcp_rpc_batch(
                        std::mem::take(&mut clients),
                        IO_MT_MSGS_PER_CONN,
                    ));
                });
            });

            teardown_tcp_echo_pool(&rt, clients, servers);
        }

        group.finish();
    }

    fn throughput_io_ct(c: &mut Criterion) {
        let total_rpcs = (IO_CT_CONNS * IO_CT_MSGS_PER_CONN) as u64;
        let mut group = c.benchmark_group("preempt_throughput_io_ct");
        group.throughput(Throughput::Elements(total_rpcs));
        group.sample_size(30);
        let soft_q = Duration::from_millis(5);
        let hard_q = Duration::from_millis(10);

        for mode in ALL_MODES {
            let rt = build_ct(mode, soft_q, hard_q);
            let (mut clients, servers) = setup_tcp_echo_pool(&rt, IO_CT_CONNS);

            group.bench_with_input(BenchmarkId::from_parameter(mode.name()), &mode, |b, _| {
                b.iter(|| {
                    clients = rt.block_on(run_tcp_rpc_batch(
                        std::mem::take(&mut clients),
                        IO_CT_MSGS_PER_CONN,
                    ));
                });
            });

            teardown_tcp_echo_pool(&rt, clients, servers);
        }

        group.finish();
    }

    // =========================================================================
    // 4. Real-world throughput: Pure CPU (fixed deterministic compute work)
    // =========================================================================

    fn throughput_cpu_mt(c: &mut Criterion) {
        // Each task runs ~2ms of deterministic CPU work (> hard_q=1ms), so Hard
        // actively preempts and resumes tasks while every mode executes the
        // exact same total instruction count.
        let rounds_per_task = rounds_per_ms() * 2;
        let mut group = c.benchmark_group("preempt_throughput_cpu_mt");
        group.throughput(Throughput::Elements(CPU_MT_TASKS as u64));
        group.sample_size(20);
        let soft_q = Duration::from_micros(500);
        let hard_q = Duration::from_millis(1);

        for mode in ALL_MODES {
            let rt = build_mt(MT_THRUPUT_WORKERS, mode, soft_q, hard_q);
            let mut handles = Vec::with_capacity(CPU_MT_TASKS);

            group.bench_with_input(BenchmarkId::from_parameter(mode.name()), &mode, |b, _| {
                b.iter(|| {
                    rt.block_on(async {
                        for i in 0..CPU_MT_TASKS {
                            handles.push(tokio::spawn(async move {
                                compute_cpu_work(rounds_per_task, i as u64 + 1)
                            }));
                        }
                        let mut sum = 0u64;
                        for h in handles.drain(..) {
                            sum ^= h.await.unwrap();
                        }
                        black_box(sum);
                    });
                });
            });
        }

        group.finish();
    }

    fn throughput_cpu_ct(c: &mut Criterion) {
        let rounds_per_task = rounds_per_ms() * 2;
        let mut group = c.benchmark_group("preempt_throughput_cpu_ct");
        group.throughput(Throughput::Elements(CPU_CT_TASKS as u64));
        group.sample_size(20);
        let soft_q = Duration::from_micros(500);
        let hard_q = Duration::from_millis(1);

        for mode in ALL_MODES {
            let rt = build_ct(mode, soft_q, hard_q);
            let mut handles = Vec::with_capacity(CPU_CT_TASKS);

            group.bench_with_input(BenchmarkId::from_parameter(mode.name()), &mode, |b, _| {
                b.iter(|| {
                    rt.block_on(async {
                        for i in 0..CPU_CT_TASKS {
                            handles.push(tokio::spawn(async move {
                                compute_cpu_work(rounds_per_task, i as u64 + 1)
                            }));
                        }
                        let mut sum = 0u64;
                        for h in handles.drain(..) {
                            sum ^= h.await.unwrap();
                        }
                        black_box(sum);
                    });
                });
            });
        }

        group.finish();
    }

    // =========================================================================
    // 5. Real-world throughput: Mixed I/O + CPU (TCP RPCs/sec under CPU load)
    // =========================================================================

    fn throughput_mixed_io_cpu_mt(c: &mut Criterion) {
        let total_rpcs = (MIXED_MT_CONNS * MIXED_MT_MSGS_PER_CONN) as u64;
        let burst_rounds = rounds_per_ms() * 8;
        let mut group = c.benchmark_group("preempt_throughput_mixed_io_cpu_mt");
        group.throughput(Throughput::Elements(total_rpcs));
        group.sample_size(20);
        let soft_q = Duration::from_micros(500);
        let hard_q = Duration::from_millis(1);

        for mode in ALL_MODES {
            let rt = build_mt(MT_WORKERS, mode, soft_q, hard_q);
            let (mut clients, servers) = setup_tcp_echo_pool(&rt, MIXED_MT_CONNS);
            let stop = Arc::new(AtomicBool::new(false));
            let mut bg = Vec::with_capacity(MT_WORKERS);

            for id in 0..MT_WORKERS {
                let stop = Arc::clone(&stop);
                bg.push(rt.spawn(async move {
                    let mut seed = id as u64 + 1;
                    while !stop.load(Relaxed) {
                        seed = compute_cpu_work_stoppable(burst_rounds, seed, &stop);
                        tokio::task::yield_now().await;
                    }
                    black_box(seed)
                }));
            }

            group.bench_with_input(BenchmarkId::from_parameter(mode.name()), &mode, |b, _| {
                b.iter(|| {
                    clients = rt.block_on(run_tcp_rpc_batch(
                        std::mem::take(&mut clients),
                        MIXED_MT_MSGS_PER_CONN,
                    ));
                });
            });

            stop.store(true, Relaxed);
            rt.block_on(async {
                for h in bg {
                    let _ = h.await;
                }
            });
            teardown_tcp_echo_pool(&rt, clients, servers);
        }

        group.finish();
    }

    fn throughput_mixed_io_cpu_ct(c: &mut Criterion) {
        let total_rpcs = (MIXED_CT_CONNS * MIXED_CT_MSGS_PER_CONN) as u64;
        let burst_rounds = rounds_per_ms() * 8;
        let mut group = c.benchmark_group("preempt_throughput_mixed_io_cpu_ct");
        group.throughput(Throughput::Elements(total_rpcs));
        group.sample_size(20);
        let soft_q = Duration::from_micros(500);
        let hard_q = Duration::from_millis(1);

        for mode in ALL_MODES {
            let rt = build_ct(mode, soft_q, hard_q);
            let (mut clients, servers) = setup_tcp_echo_pool(&rt, MIXED_CT_CONNS);

            group.bench_with_input(BenchmarkId::from_parameter(mode.name()), &mode, |b, _| {
                b.iter_custom(|iters| {
                    let (returned, elapsed) = rt.block_on(async {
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

                        let mut pool = std::mem::take(&mut clients);
                        let start = Instant::now();
                        for _ in 0..iters {
                            pool = run_tcp_rpc_batch(pool, MIXED_CT_MSGS_PER_CONN).await;
                        }
                        let elapsed = start.elapsed();

                        stop.store(true, Relaxed);
                        let _ = spinner.await;
                        (pool, elapsed)
                    });
                    clients = returned;
                    elapsed
                });
            });

            teardown_tcp_echo_pool(&rt, clients, servers);
        }

        group.finish();
    }

    fn throughput_mixed_io_coop_cpu_mt(c: &mut Criterion) {
        let total_rpcs = (MIXED_MT_CONNS * MIXED_MT_MSGS_PER_CONN) as u64;
        let step_rounds = (rounds_per_ms() / 4).max(1);
        let mut group = c.benchmark_group("preempt_throughput_mixed_io_coop_cpu_mt");
        group.throughput(Throughput::Elements(total_rpcs));
        group.sample_size(20);
        let soft_q = Duration::from_micros(500);
        let hard_q = Duration::from_millis(2);

        for mode in ALL_MODES {
            let rt = build_mt(MT_WORKERS, mode, soft_q, hard_q);
            let (mut clients, servers) = setup_tcp_echo_pool(&rt, MIXED_MT_CONNS);
            let stop = Arc::new(AtomicBool::new(false));
            let mut bg = Vec::with_capacity(MT_WORKERS);

            for id in 0..MT_WORKERS {
                let stop = Arc::clone(&stop);
                bg.push(rt.spawn(async move {
                    let mut seed = id as u64 + 1;
                    while !stop.load(Relaxed) {
                        seed = compute_cpu_work_stoppable(step_rounds, seed, &stop);
                        tokio::task::coop::consume_budget().await;
                    }
                    black_box(seed)
                }));
            }

            group.bench_with_input(BenchmarkId::from_parameter(mode.name()), &mode, |b, _| {
                b.iter(|| {
                    clients = rt.block_on(run_tcp_rpc_batch(
                        std::mem::take(&mut clients),
                        MIXED_MT_MSGS_PER_CONN,
                    ));
                });
            });

            stop.store(true, Relaxed);
            rt.block_on(async {
                for h in bg {
                    let _ = h.await;
                }
            });
            teardown_tcp_echo_pool(&rt, clients, servers);
        }

        group.finish();
    }

    pub fn run() {
        let mut c = Criterion::default().configure_from_args();
        baseline_spawn_throughput(&mut c);
        noisy_neighbor_coop_mt(&mut c);
        noisy_neighbor_coop_ct(&mut c);
        noisy_neighbor_blocking_cpu_mt(&mut c);
        noisy_neighbor_blocking_cpu_ct(&mut c);
        throughput_io_mt(&mut c);
        throughput_io_ct(&mut c);
        throughput_cpu_mt(&mut c);
        throughput_cpu_ct(&mut c);
        throughput_mixed_io_cpu_mt(&mut c);
        throughput_mixed_io_cpu_ct(&mut c);
        throughput_mixed_io_coop_cpu_mt(&mut c);
        c.final_summary();
    }
}

#[cfg(all(tokio_unstable, feature = "preempt-hard", not(loom)))]
fn main() {
    bench::run();
}

#[cfg(not(all(tokio_unstable, feature = "preempt-hard", not(loom))))]
fn main() {
    eprintln!("rt_preempt requires RUSTFLAGS=\"--cfg tokio_unstable\" and --features preempt-hard");
}
