//! Single abstraction boundary between `preempt` and `std` cells / deferral.
//!
//! - **Hard preemption** (`--cfg tokio_unstable` + `feature = "preempt-hard"`,
//!   non-`loom`): `std::sync` and `core::cell::RefCell` deferral are handled
//!   transparently by `preempt-std` (`std::sync::preempt`). This module
//!   provides `cell::ExclusiveCell` and explicit `defer` guards for internal
//!   `!Sync` / TLS critical sections.
//! - **Soft-only preemption** (`feature = "preempt"` without `preempt-hard`)
//!   and non-preempt builds: every deferral guard is a zero-sized type with no
//!   `Drop` glue.
//! - **Slot exemption** (`slot::exempt_guard`) is active under any `preempt`
//!   build (soft or hard) and is a ZST no-op otherwise.

pub(crate) mod cell {
    pub(crate) use super::ExclusiveCell;
}

cfg_preempt_hard! {
    pub(crate) mod defer {
        pub(crate) use preempt::defer::{guard, DeferGuard};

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
}

cfg_not_preempt_hard! {
    pub(crate) mod defer {
        use crate::util::markers::SyncNotSend;
        use std::marker::PhantomData;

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

        #[inline(always)]
        pub(crate) fn optional_guard(_defer: bool) -> OptionalDeferGuard {
            OptionalDeferGuard(PhantomData)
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
        pub(crate) use preempt::slot::{exempt_guard, CurrentExemptGuard};
    }
}

cfg_not_preempt! {
    #[allow(dead_code)]
    pub(crate) mod slot {
        use crate::util::markers::SyncNotSend;
        use std::marker::PhantomData;

        #[must_use]
        #[derive(Debug)]
        pub(crate) struct CurrentExemptGuard(PhantomData<SyncNotSend>);

        #[inline(always)]
        pub(crate) fn exempt_guard() -> CurrentExemptGuard {
            CurrentExemptGuard(PhantomData)
        }
    }
}
