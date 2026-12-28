use super::*;
use crate::runtime::{context, task};
use crate::task::coop;
use preempt::tls::{ScopeStack, TaskTls};
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Duration;

#[test]
fn tokio_task_tls_save_reset_restore_and_unwind_safety() {
    let tls: TokioTls = TOKIO_TLS;
    let id_a = task::Id::next();
    let id_b = task::Id::next();

    let saved_a = coop::budget(|| {
        let prev_id = context::set_current_task_id(Some(id_a));
        assert_eq!(prev_id, None);
        assert_eq!(context::current_task_id(), Some(id_a));

        let snap = preempt::budget::scope(5, || {
            let s = tls.save_and_reset();
            assert_eq!(context::current_task_id(), None);
            assert!(coop::has_budget_remaining());
            assert_eq!(preempt::budget::remaining(), None);
            s
        });

        snap
    });

    coop::budget(|| {
        let _ = context::set_current_task_id(Some(id_b));

        preempt::budget::scope(12, || {
            let ((), updated_a) = tls.with_saved(saved_a, || {
                assert_eq!(context::current_task_id(), Some(id_a));
                assert_eq!(preempt::budget::remaining(), Some(5));
            });

            assert_eq!(context::current_task_id(), Some(id_b));
            assert_eq!(preempt::budget::remaining(), Some(12));

            let res = catch_unwind(AssertUnwindSafe(|| {
                let _ = tls.with_saved(updated_a, || {
                    assert_eq!(context::current_task_id(), Some(id_a));
                    panic!("simulated panic in resumed task");
                });
            }));
            assert!(res.is_err());
            assert_eq!(context::current_task_id(), Some(id_b));
            assert_eq!(preempt::budget::remaining(), Some(12));
        });

        let _ = context::set_current_task_id(None);
    });
}

#[test]
fn tokio_task_tls_swaps_nested_task_locals_and_survives_unwind() {
    static KEY_A: crate::task::LocalKey<u32> = {
        std::thread_local! {
            static __KEY: std::cell::RefCell<Option<u32>> = const { std::cell::RefCell::new(None) };
        }
        crate::task::LocalKey { inner: __KEY }
    };
    static KEY_B: crate::task::LocalKey<String> = {
        std::thread_local! {
            static __KEY: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
        }
        crate::task::LocalKey { inner: __KEY }
    };

    let tls: TokioTls = TOKIO_TLS;

    assert!(ScopeStack::is_empty());

    KEY_A.sync_scope(1, || {
        KEY_B.sync_scope("outer".to_string(), || {
            KEY_A.sync_scope(10, || {
                assert_eq!(KEY_A.get(), 10);
                assert_eq!(KEY_B.get(), "outer");

                let saved_a = tls.save_and_reset();
                assert!(ScopeStack::is_empty());
                assert!(KEY_A.try_get().is_err());
                assert!(KEY_B.try_get().is_err());

                let updated_a = KEY_A.sync_scope(200, || {
                    KEY_B.sync_scope("task-b".to_string(), || {
                        let ((), updated_a) = tls.with_saved(saved_a, || {
                            assert_eq!(KEY_A.get(), 10);
                            assert_eq!(KEY_B.get(), "outer");
                            KEY_A.sync_scope(999, || {
                                assert_eq!(KEY_A.get(), 999);
                            });
                            assert_eq!(KEY_A.get(), 10);
                        });

                        assert_eq!(KEY_A.get(), 200);
                        assert_eq!(KEY_B.get(), "task-b");

                        let res = catch_unwind(AssertUnwindSafe(|| {
                            KEY_A.sync_scope(555, || {
                                panic!("boom inside nested scope");
                            });
                        }));
                        assert!(res.is_err());
                        assert_eq!(KEY_A.get(), 200);
                        assert_eq!(KEY_B.get(), "task-b");

                        updated_a
                    })
                });

                assert!(ScopeStack::is_empty());
                tls.restore(updated_a);
                assert_eq!(KEY_A.get(), 10);
                assert_eq!(KEY_B.get(), "outer");
            });
            assert_eq!(KEY_A.get(), 1);
            assert_eq!(KEY_B.get(), "outer");
        });
    });

    assert!(ScopeStack::is_empty());
    assert!(KEY_A.try_get().is_err());
    assert!(KEY_B.try_get().is_err());

    KEY_A.sync_scope(10, || {
        KEY_B.sync_scope("outer".to_string(), || {
            let saved_a = tls.save_and_reset();
            KEY_A.sync_scope(200, || {
                KEY_B.sync_scope("task-b".to_string(), || {
                    let res = catch_unwind(AssertUnwindSafe(|| {
                        let _ = tls.with_saved(saved_a, || {
                            assert_eq!(KEY_A.get(), 10);
                            assert_eq!(KEY_B.get(), "outer");
                            panic!("boom inside with_saved");
                        });
                    }));
                    assert!(res.is_err());
                    assert_eq!(KEY_A.get(), 200);
                    assert_eq!(KEY_B.get(), "task-b");
                });
            });
            assert!(ScopeStack::is_empty());
        });
    });
    assert!(ScopeStack::is_empty());
    assert!(KEY_A.try_get().is_err());
    assert!(KEY_B.try_get().is_err());
}

#[test]
#[cfg_attr(miri, ignore)]
fn loom_sync_locks_and_condvar_defer_preemption() {
    use crate::runtime::Builder;
    use std::cell::RefCell;

    let rt = Builder::new_current_thread()
        .preemption(
            PreemptionConfig::hard(Duration::from_millis(100))
                .retry_interval(Duration::from_millis(50)),
        )
        .build()
        .unwrap();

    rt.block_on(async {
        let base = defer::depth();
        assert_eq!(base, 0);

        {
            use crate::loom::sync::{Condvar, Mutex, RwLock};
            use std::sync::Arc;

            let m = Mutex::new(1u32);
            {
                let mut g = m.lock();
                assert!(defer::depth() > base);
                *g += 1;
            }
            assert_eq!(defer::depth(), base);

            {
                let g = m.try_lock().expect("uncontended mutex");
                assert!(defer::depth() > base);
                assert_eq!(*g, 2);
                assert!(m.try_lock().is_none());
                assert!(defer::depth() > base);
            }
            assert_eq!(defer::depth(), base);

            let rw = RwLock::new(10u32);
            {
                let r1 = rw.read();
                assert!(defer::depth() > base);
                let r2 = rw.try_read().expect("shared read lock");
                assert!(defer::depth() > base);
                assert!(rw.try_write().is_none());
                assert_eq!(*r1 + *r2, 20);
            }
            assert_eq!(defer::depth(), base);

            {
                let mut w = rw.write();
                assert!(defer::depth() > base);
                assert!(rw.try_read().is_none());
                *w = 42;
            }
            assert_eq!(defer::depth(), base);

            {
                let w = rw.try_write().expect("uncontended write lock");
                assert!(defer::depth() > base);
                assert_eq!(*w, 42);
            }
            assert_eq!(defer::depth(), base);

            let pair = Arc::new((Mutex::new(false), Condvar::new()));
            let pair2 = Arc::clone(&pair);
            let t = std::thread::spawn(move || {
                let mut ready = pair2.0.lock();
                *ready = true;
                pair2.1.notify_one();
            });
            {
                let mut ready = pair.0.lock();
                assert!(defer::depth() > base);
                while !*ready {
                    ready = pair.1.wait(ready).unwrap();
                    assert!(defer::depth() > base);
                }
                let (_g, _timeout) = pair
                    .1
                    .wait_timeout(ready, Duration::from_millis(1))
                    .unwrap();
                assert!(defer::depth() > base);
            }
            assert_eq!(defer::depth(), base);
            t.join().unwrap();
        }

        // Task-private stack RefCell remains preemptible (`depth == base`).
        let rc = RefCell::new(100u32);
        {
            let mut b = rc.borrow_mut();
            assert_eq!(defer::depth(), base);
            *b = 200;
        }
        assert_eq!(defer::depth(), base);
        {
            let b = rc.borrow();
            assert_eq!(defer::depth(), base);
            assert_eq!(*b, 200);
        }
        assert_eq!(defer::depth(), base);

        // TLS-backed RefCell defers preemption automatically (`depth > base`).
        struct AssertDeferredDebug(usize);
        impl fmt::Debug for AssertDeferredDebug {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                assert!(defer::depth() > self.0);
                f.write_str("ok")
            }
        }

        thread_local! {
            static TLS_DRC: RefCell<AssertDeferredDebug> = RefCell::new(AssertDeferredDebug(0));
        }
        TLS_DRC.with(|drc| {
            assert!(defer::depth() > base);
            assert!(!format!("{drc:?}").is_empty());
        });
        assert_eq!(defer::depth(), base);
    });
}

#[test]
#[cfg(all(feature = "preempt-hard", feature = "preempt-fair"))]
fn tokio_task_tls_preserves_hard_suspended_and_unconstrained_pending() {
    let tls = TokioTaskTls;
    let clean = context::FairPollTls::default();

    // Ensure clean starting poll-scoped TLS state.
    let _ = context::replace_fair_poll_tls(clean);

    // 1. Capture an inner task snapshot with `unconstrained_pending = true`
    //    and `hard_suspended = false`.
    context::set_poll_unconstrained_pending(true);
    let saved_inner = tls.save_and_reset();
    let cur = context::replace_fair_poll_tls(clean);
    assert!(!cur.hard_suspended);
    assert!(!cur.unconstrained_pending);

    // `with_saved` (simulating `OuterTlsGuard`) preserves outer
    // `hard_suspended == false` and isolates `unconstrained_pending` between
    // outer and inner saved snapshots.
    let ((), updated_inner) = tls.with_saved(saved_inner, || {
        let inner = context::replace_fair_poll_tls(context::FairPollTls {
            unconstrained_pending: true,
            ..clean
        });
        assert!(!inner.hard_suspended);
        assert!(inner.unconstrained_pending);
        context::set_poll_unconstrained_pending(false);
    });
    let cur = context::replace_fair_poll_tls(clean);
    assert!(!cur.hard_suspended);
    assert!(!cur.unconstrained_pending);

    // Reverse isolation: outer has `unconstrained_pending == true`, while
    // `updated_inner` has `unconstrained_pending == false`.
    context::set_poll_unconstrained_pending(true);
    let ((), mut suspended_inner) = tls.with_saved(updated_inner, || {
        let inner = context::replace_fair_poll_tls(clean);
        assert!(!inner.hard_suspended);
        assert!(!inner.unconstrained_pending);
    });
    let cur = context::replace_fair_poll_tls(clean);
    assert!(!cur.hard_suspended);
    assert!(cur.unconstrained_pending);

    // 2. Calling `on_suspend(&mut saved)` marks `saved` so `restore(saved)`
    //    sets `hard_suspended == true`, while restoring outer TLS afterwards
    //    restores `hard_suspended == false` and outer `unconstrained_pending`.
    tls.on_suspend(&mut suspended_inner);

    context::set_poll_unconstrained_pending(true);
    let outer = tls.save_and_reset();
    let cur = context::replace_fair_poll_tls(clean);
    assert!(!cur.hard_suspended);
    assert!(!cur.unconstrained_pending);

    tls.restore(suspended_inner);
    let cur = context::replace_fair_poll_tls(clean);
    assert!(cur.hard_suspended);
    assert!(!cur.unconstrained_pending);

    tls.restore(outer);
    let cur = context::replace_fair_poll_tls(clean);
    assert!(!cur.hard_suspended);
    assert!(cur.unconstrained_pending);

    // Verify tuple `TOKIO_TLS` forwards `on_suspend` and `with_saved` preserves
    // outer `hard_suspended == false` across a suspended inner resume.
    let mut inner_for_tuple = TOKIO_TLS.save_and_reset();
    TOKIO_TLS.on_suspend(&mut inner_for_tuple);
    context::set_poll_unconstrained_pending(true);
    let ((), _resumed) = TOKIO_TLS.with_saved(inner_for_tuple, || {
        let inner = context::replace_fair_poll_tls(context::FairPollTls {
            hard_suspended: true,
            ..clean
        });
        assert!(inner.hard_suspended);
        assert!(!inner.unconstrained_pending);
    });
    let cur = context::replace_fair_poll_tls(clean);
    assert!(!cur.hard_suspended);
    assert!(cur.unconstrained_pending);
}
