//! Owned handle to a running preemptive worker OS thread pool.

use std::fmt;
use std::time::{Duration, Instant};

use preempt::PoolHandle;

use super::super::Handle;
use super::executor::PreemptWorker;
use crate::loom::sync::Arc;

/// Owned handle to an optional running preemptive worker OS thread pool.
///
/// Mirrors [`BlockingPool`](crate::runtime::blocking::BlockingPool): owned by
/// [`Runtime`](crate::runtime::Runtime), torn down with a timeout by
/// `Runtime::shutdown_timeout` / `shutdown_background`, and joined indefinitely
/// on `Drop` if not already shut down.
pub(crate) struct PreemptPool {
    inner: Option<RunningPool>,
}

struct RunningPool {
    pool: PoolHandle<PreemptWorker>,
    handle: Arc<Handle>,
}

impl PreemptPool {
    /// Creates an empty pool handle (used for non-preemptive runtimes).
    pub(crate) fn none() -> Self {
        Self { inner: None }
    }

    pub(super) fn running(pool: PoolHandle<PreemptWorker>, handle: Arc<Handle>) -> Self {
        Self {
            inner: Some(RunningPool { pool, handle }),
        }
    }

    /// Shuts down the pool within `duration`, returning the remaining timeout
    /// budget for subsequent teardown steps (such as `BlockingPool`).
    pub(crate) fn shutdown_timeout(&mut self, duration: Duration) -> Duration {
        if self.inner.is_none() {
            return duration;
        }
        let start = Instant::now();
        self.shutdown(Some(duration));
        duration.saturating_sub(start.elapsed())
    }

    /// Signals the preemption pool to stop, wakes parked workers, and waits up
    /// to `timeout` (or indefinitely when `None`) for worker threads to exit.
    ///
    /// Idempotent: subsequent calls after the pool has been taken (or on an
    /// empty handle) are no-ops, so `Drop` will not block after
    /// `shutdown_background` or `shutdown_timeout`.
    pub(crate) fn shutdown(&mut self, timeout: Option<Duration>) {
        let Some(RunningPool { pool, handle }) = self.inner.take() else {
            return;
        };

        handle.close();
        pool.shutdown();
        handle.notify_all();

        if timeout == Some(Duration::ZERO) {
            pool.shutdown_background();
            return;
        }

        if crate::runtime::context::try_enter_blocking_region().is_none() {
            // Detach before returning or panicking so `PoolHandle::drop` does
            // not block the calling async worker thread.
            pool.shutdown_background();
            if std::thread::panicking() {
                return;
            }
            panic!(
                "Cannot drop a runtime in a context where blocking is not allowed. \
                This happens when a runtime is dropped from within an asynchronous context."
            );
        }

        match timeout {
            // `Drop for PreemptWorker` invokes `shutdown()` for each returned
            // worker (and when detached workers exit).
            None => {
                let _ = pool.join();
            }
            Some(dur) => {
                if let Err(pool) = pool.join_timeout(dur) {
                    pool.shutdown_background();
                }
            }
        }
    }
}

impl Drop for PreemptPool {
    fn drop(&mut self) {
        self.shutdown(None);
    }
}

impl fmt::Debug for PreemptPool {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt.debug_struct("PreemptPool").finish()
    }
}
