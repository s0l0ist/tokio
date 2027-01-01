//! Public preemption telemetry snapshot type.

use std::fmt;

/// Snapshot of runtime preemption telemetry counters.
///
/// Returned by [`Runtime::preempt_stats`] and [`Handle::preempt_stats`].
///
/// **Note**: This is an [unstable API][unstable]. The public API of this type
/// may break in 1.x releases. See [the documentation on unstable
/// features][unstable] for details.
///
/// [unstable]: crate#unstable-features
/// [`Runtime::preempt_stats`]: crate::runtime::Runtime::preempt_stats
/// [`Handle::preempt_stats`]: crate::runtime::Handle::preempt_stats
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PreemptStats {
    inner: ::preempt::Stats,
}

impl PreemptStats {
    pub(super) fn from_raw(inner: ::preempt::Stats) -> Self {
        Self { inner }
    }

    /// Returns the number of preemption signals delivered to worker slots.
    #[must_use]
    pub fn signals_sent(&self) -> u64 {
        self.inner.signals_sent()
    }

    /// Returns the number of asynchronous preemption switches performed.
    #[must_use]
    pub fn switches(&self) -> u64 {
        self.inner.switches()
    }

    /// Returns the number of times a suspended task was resumed on a worker.
    #[must_use]
    pub fn resumes(&self) -> u64 {
        self.inner.resumes()
    }

    /// Returns the number of standby worker OS threads created on demand.
    #[must_use]
    pub fn threads_created(&self) -> u64 {
        self.inner.klts_created()
    }

    /// Returns the number of preemptions skipped because the worker thread pool
    /// was empty or at its configured cap.
    #[must_use]
    pub fn pool_exhausted(&self) -> u64 {
        self.inner.pool_exhausted()
    }

    /// Returns the number of preemption signals deferred because an internal
    /// critical section was active.
    #[must_use]
    pub fn deferred(&self) -> u64 {
        self.inner.deferred()
    }

    /// Returns the number of synchronous handoffs performed upon exiting a
    /// deferred critical section after a pending preemption signal.
    #[must_use]
    pub fn sync_yields(&self) -> u64 {
        self.inner.sync_yields()
    }

    /// Returns the number of synchronous handoffs initiated by
    /// [`tokio::task::block_in_place`].
    #[must_use]
    pub fn block_in_place_handoffs(&self) -> u64 {
        self.inner.block_in_place_handoffs()
    }

    /// Returns the total number of live worker OS threads in the preemption
    /// pool.
    #[must_use]
    pub fn live_threads(&self) -> usize {
        self.inner.live_klts()
    }

    /// Returns the number of OS threads currently parked inside suspended tasks
    /// awaiting resumption.
    #[must_use]
    pub fn suspended_threads(&self) -> usize {
        self.inner.suspended_klts()
    }

    /// Returns the peak number of simultaneously suspended tasks observed.
    #[must_use]
    pub fn peak_suspended_threads(&self) -> usize {
        self.inner.peak_suspended_klts()
    }

    /// Returns the number of idle standby worker OS threads ready for immediate
    /// handoff.
    #[must_use]
    pub fn standby_threads(&self) -> usize {
        self.inner.standby_klts()
    }
}

impl fmt::Debug for PreemptStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreemptStats")
            .field("signals_sent", &self.signals_sent())
            .field("switches", &self.switches())
            .field("resumes", &self.resumes())
            .field("threads_created", &self.threads_created())
            .field("pool_exhausted", &self.pool_exhausted())
            .field("deferred", &self.deferred())
            .field("sync_yields", &self.sync_yields())
            .field("block_in_place_handoffs", &self.block_in_place_handoffs())
            .field("live_threads", &self.live_threads())
            .field("suspended_threads", &self.suspended_threads())
            .field("peak_suspended_threads", &self.peak_suspended_threads())
            .field("standby_threads", &self.standby_threads())
            .finish()
    }
}
