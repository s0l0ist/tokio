use std::io;
use std::time::Duration;

use tokio::runtime::{Builder, Handle};

use crate::build_preempt_rt;

#[test]
fn preempt_builder_options_are_order_independent_and_debug_formatted() {
    let mut builder = Builder::new_multi_thread();
    builder
        .worker_threads(2)
        .preempt_max_threads(12)
        .preempt_cpu_billing(true)
        .enable_preempt(Duration::from_millis(3));

    let dbg = format!("{builder:?}");
    assert!(
        dbg.contains("preempt_slice"),
        "Builder Debug missing preempt_slice: {dbg}"
    );
    assert!(
        dbg.contains("preempt_cpu_billing: true"),
        "Builder Debug missing cpu billing: {dbg}"
    );
    assert!(
        dbg.contains("preempt_max_threads: Some(12)"),
        "Builder Debug missing max_threads: {dbg}"
    );

    let rt = builder.build().expect("build order-independent preempt rt");
    let stats = rt.preempt_stats().expect("preempt stats available");
    assert!(stats.live_threads() <= 12);
    let stats_dbg = format!("{stats:?}");
    assert!(
        !stats_dbg.to_ascii_lowercase().contains("klt"),
        "PreemptStats Debug leaked internal naming: {stats_dbg}"
    );
}

#[test]
fn preempt_invalid_arguments_panic() {
    assert!(std::panic::catch_unwind(|| {
        let mut b = Builder::new_multi_thread();
        b.enable_preempt(Duration::ZERO);
    })
    .is_err());

    assert!(std::panic::catch_unwind(|| {
        let mut b = Builder::new_multi_thread();
        b.preempt_max_threads(0);
    })
    .is_err());

    let rt = build_preempt_rt(2, Duration::from_millis(2), 8);
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = rt.create_fair_group(0);
    }))
    .is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = rt.create_fair_group(10_001);
    }))
    .is_err());
}

#[test]
fn preempt_max_threads_below_worker_threads_returns_invalid_input() {
    let err = Builder::new_multi_thread()
        .worker_threads(4)
        .enable_preempt(Duration::from_millis(2))
        .preempt_max_threads(2)
        .build()
        .expect_err("preempt_max_threads < worker_threads should fail");

    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    let msg = err.to_string();
    assert!(
        !msg.to_ascii_lowercase().contains("klt"),
        "error leaked internal naming: {msg}"
    );
}

#[test]
fn preempt_rejects_alternative_timer_flavor() {
    let err = Builder::new_multi_thread()
        .worker_threads(2)
        .enable_alt_timer()
        .enable_preempt(Duration::from_millis(2))
        .build()
        .expect_err("alternative timer flavor should be rejected with preemption");

    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
}

#[test]
fn preempt_handle_api_parity_for_stats_and_fair_groups() {
    // Non-preemptive runtime returns None for both Runtime and Handle APIs.
    let plain = Builder::new_multi_thread()
        .worker_threads(2)
        .build()
        .expect("plain rt");
    assert!(plain.preempt_stats().is_none());
    assert!(plain.create_fair_group(100).is_none());
    assert!(plain.handle().preempt_stats().is_none());
    assert!(plain.handle().create_fair_group(100).is_none());
    drop(plain);

    // Preemptive runtime exposes full parity on Handle::current() and rt.handle().
    let rt = build_preempt_rt(2, Duration::from_millis(2), 16);
    let out = rt.block_on(async {
        let h = Handle::current();
        assert!(h.preempt_stats().is_some());
        let g = h.create_fair_group(350).expect("fair group via Handle");
        assert_eq!(g.weight(), 350);
        g.spawn(async { 7_usize }).await.expect("group task")
    });
    assert_eq!(out, 7);
}
