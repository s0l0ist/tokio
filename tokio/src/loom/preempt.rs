//! Single abstraction boundary between `preempt` and `std` cells / deferral.
//!
//! - **Hard preemption** (`--cfg tokio_unstable` + `feature = "preempt-hard"`,
//!   non-`loom`, compiled with `preempt-std` and `-Zpreempt-mode=hybrid`,
//!   `async`, or `sync`): the compiler infers deferral automatically for TLS
//!   roots, lock guards (`!PreemptGuardFree`), atomic synchronization
//!   protocols, FFI, and inline assembly while keeping task-private
//!   `Cell`/`RefCell`/`Rc`/`Arc` preemptible. This module provides
//!   `cell::ExclusiveCell`, explicit `defer` guards for multi-step internal
//!   critical sections, and `defer::poll_future` (`TaskDeferDomain`) at task
//!   poll boundaries.
//! - **Soft-only preemption** (`feature = "preempt"` without `preempt-hard`)
//!   and non-preempt builds: every deferral guard is a zero-sized type with no
//!   `Drop` glue.
//! - **Slot exemption** (`slot::exempt`) is active under any `preempt` build
//!   (soft or hard) and is a no-op otherwise.

pub(crate) mod cell {
    pub(crate) use super::ExclusiveCell;
}

cfg_preempt_hard! {
    pub(crate) mod defer {
        #[allow(unused_imports)]
        pub(crate) use preempt::defer::{guard, poll_future, scope, DeferGuard};

        #[must_use]
        #[derive(Debug)]
        pub(crate) struct OptionalDeferGuard(Option<DeferGuard>);

        impl OptionalDeferGuard {
            #[inline(always)]
            pub(crate) fn none() -> Self {
                Self(None)
            }

            #[inline(always)]
            pub(crate) fn some(guard: DeferGuard) -> Self {
                Self(Some(guard))
            }
        }

        #[inline(always)]
        pub(crate) fn optional_guard(defer: bool) -> OptionalDeferGuard {
            OptionalDeferGuard(defer.then(guard))
        }
    }

    pub(crate) mod tls {
        #[allow(unused_imports)]
        pub(crate) use preempt::tls::run_scoped;
    }
}

cfg_not_preempt_hard! {
    pub(crate) mod defer {
        use crate::util::markers::SyncNotSend;
        use std::future::Future;
        use std::marker::PhantomData;
        use std::pin::Pin;
        use std::task::{Context, Poll};

        #[must_use]
        #[derive(Debug)]
        pub(crate) struct DeferGuard(PhantomData<SyncNotSend>);

        #[must_use]
        #[derive(Debug)]
        pub(crate) struct OptionalDeferGuard(PhantomData<SyncNotSend>);

        impl OptionalDeferGuard {
            #[inline(always)]
            pub(crate) fn none() -> Self {
                Self(PhantomData)
            }

            #[inline(always)]
            pub(crate) fn some(_guard: DeferGuard) -> Self {
                Self(PhantomData)
            }
        }

        #[inline(always)]
        pub(crate) fn guard() -> DeferGuard {
            DeferGuard(PhantomData)
        }

        #[allow(dead_code)]
        #[inline(always)]
        pub(crate) fn scope<R>(f: impl FnOnce() -> R) -> R {
            f()
        }

        #[allow(dead_code)]
        #[inline(always)]
        pub(crate) fn poll_future<F: Future + ?Sized>(
            future: Pin<&mut F>,
            cx: &mut Context<'_>,
        ) -> Poll<F::Output> {
            future.poll(cx)
        }

        #[inline(always)]
        pub(crate) fn optional_guard(_defer: bool) -> OptionalDeferGuard {
            OptionalDeferGuard(PhantomData)
        }
    }

    pub(crate) mod tls {
        #[allow(dead_code)]
        #[inline(always)]
        pub(crate) fn run_scoped<S, R>(
            enter: impl FnOnce() -> S,
            exit: impl FnOnce(S),
            f: impl FnOnce() -> R,
        ) -> R {
            struct ExitGuard<S, E: FnOnce(S)> {
                state: Option<(S, E)>,
            }

            impl<S, E: FnOnce(S)> Drop for ExitGuard<S, E> {
                fn drop(&mut self) {
                    if let Some((state, exit)) = self.state.take() {
                        exit(state);
                    }
                }
            }

            let state = enter();
            let _guard = ExitGuard {
                state: Some((state, exit)),
            };
            f()
        }
    }
}

/// `!Sync` `UnsafeCell` wrapper that automatically defers hard preemption
/// around [`with_mut`](Self::with_mut) so a sibling task on the same worker
/// thread cannot re-enter while an exclusive `&mut T` borrow is live.
///
/// Compiles to a zero-overhead wrapper around [`crate::loom::cell::UnsafeCell`]
/// whenever `feature = "preempt-hard"` is disabled.
#[derive(Debug)]
pub(crate) struct ExclusiveCell<T>(crate::loom::cell::UnsafeCell<T>);

#[allow(dead_code)]
impl<T> ExclusiveCell<T> {
    #[cfg(not(all(loom, test)))]
    pub(crate) const fn new(value: T) -> Self {
        Self(crate::loom::cell::UnsafeCell::new(value))
    }

    #[cfg(all(loom, test))]
    pub(crate) fn new(value: T) -> Self {
        Self(crate::loom::cell::UnsafeCell::new(value))
    }

    #[inline(always)]
    pub(crate) fn with_mut<R>(&self, f: impl FnOnce(*mut T) -> R) -> R {
        let _defer = defer::guard();
        self.0.with_mut(f)
    }
}

cfg_preempt! {
    #[allow(dead_code)]
    pub(crate) mod slot {
        pub(crate) use preempt::slot::exempt;
    }
}

cfg_not_preempt! {
    #[allow(dead_code)]
    pub(crate) mod slot {
        #[inline(always)]
        pub(crate) fn exempt<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
    }
}

/// Runs `f` with hard preemption deferred and the current preemption slot
/// exempted, enforcing canonical acquisition (`defer` before `exempt`) and
/// release (`exempt` before `defer`) order. Zero-cost no-op when preemption
/// is disabled.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn exempt_and_defer<R>(f: impl FnOnce() -> R) -> R {
    defer::scope(|| slot::exempt(f))
}
