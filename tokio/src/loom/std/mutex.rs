#[cfg(all(tokio_unstable, any(unix, windows), feature = "preempt", not(loom)))]
use preempt::sync;
#[cfg(not(all(tokio_unstable, any(unix, windows), feature = "preempt", not(loom))))]
use std::sync;

use sync::{PoisonError, TryLockError};

pub(crate) use sync::MutexGuard;

/// Adapter for `std::sync::Mutex` (or `preempt::sync::Mutex` when preemption is
/// enabled) that removes poisoning from its API.
#[derive(Debug)]
pub(crate) struct Mutex<T: ?Sized>(sync::Mutex<T>);

#[allow(dead_code)]
impl<T> Mutex<T> {
    #[inline]
    pub(crate) fn new(t: T) -> Mutex<T> {
        Mutex(sync::Mutex::new(t))
    }

    #[inline]
    pub(crate) const fn const_new(t: T) -> Mutex<T> {
        Mutex(sync::Mutex::new(t))
    }

    #[inline]
    pub(crate) fn lock(&self) -> MutexGuard<'_, T> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[inline]
    pub(crate) fn try_lock(&self) -> Option<MutexGuard<'_, T>> {
        match self.0.try_lock() {
            Ok(guard) => Some(guard),
            Err(TryLockError::Poisoned(p_err)) => Some(p_err.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }
}
