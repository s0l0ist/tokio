//! Preemption deferral adapter for Tokio-internal synchronization guards.
//!
//! Under `preempt`, delegates to [`preempt::DeferredGuard`] so preemption is
//! deferred before acquiring the underlying lock and the inner lock guard drops
//! strictly before deferral exits.
//!
//! Without `preempt`, every helper is a zero-cost pass-through.

#[cfg(all(tokio_unstable, any(unix, windows), feature = "preempt", not(loom)))]
mod imp {
    pub(crate) type LockGuard<G> = preempt::DeferredGuard<G>;

    #[inline]
    pub(crate) fn lock<G>(acquire: impl FnOnce() -> G) -> LockGuard<G> {
        preempt::DeferredGuard::lock(acquire)
    }

    #[inline]
    pub(crate) fn try_lock<G>(acquire: impl FnOnce() -> Option<G>) -> Option<LockGuard<G>> {
        preempt::DeferredGuard::try_lock(acquire)
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn scope<R>(f: impl FnOnce() -> R) -> R {
        preempt::defer_scope(f)
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn with_inner_mut<G, R>(
        guard: LockGuard<G>,
        f: impl FnOnce(&mut G) -> R,
    ) -> (LockGuard<G>, R) {
        let (mut inner, defer) = guard.into_parts();
        let res = f(&mut inner);
        (LockGuard::from_parts(inner, defer), res)
    }
}

#[cfg(not(all(tokio_unstable, any(unix, windows), feature = "preempt", not(loom))))]
mod imp {
    pub(crate) type LockGuard<G> = G;

    #[inline]
    pub(crate) fn lock<G>(acquire: impl FnOnce() -> G) -> G {
        acquire()
    }

    #[inline]
    pub(crate) fn try_lock<G>(acquire: impl FnOnce() -> Option<G>) -> Option<G> {
        acquire()
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn scope<R>(f: impl FnOnce() -> R) -> R {
        f()
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn with_inner_mut<G, R>(mut guard: G, f: impl FnOnce(&mut G) -> R) -> (G, R) {
        let res = f(&mut guard);
        (guard, res)
    }
}

#[allow(unused_imports)]
pub(crate) use imp::{lock, scope, try_lock, with_inner_mut, LockGuard};
