use super::RuntimeMetrics;
cfg_preempt_hard! {
    use super::super::WorkerMetrics;
}

use std::sync::atomic::Ordering::Relaxed;

cfg_preempt_hard! {
    impl WorkerMetrics {
        pub(crate) fn set_suspended_queue_depth(&self, len: usize) {
            self.suspended_queue_depth.store(len, Relaxed);
        }

        pub(crate) fn suspended_queue_depth(&self) -> usize {
            self.suspended_queue_depth.load(Relaxed)
        }

        pub(crate) fn inc_hard_preempt_fallback_count(&self) {
            self.hard_preempt_fallback_count.add(1, Relaxed);
        }
    }
}

impl RuntimeMetrics {
    #[cfg(not(loom))]
    feature! {
        #![all(
            tokio_unstable,
            feature = "preempt"
        )]
        /// Returns the number of soft-preempted tasks currently queued in the
        /// runtime's demoted queue.
        ///
        /// Tasks enter this queue when they yield cooperatively in response to
        /// a soft preemption signal or gate. A persistently growing depth
        /// indicates that CPU-heavy tasks are arriving or yielding faster than
        /// preempted turns can drain them (for example under an aggressive
        /// demotion controller or sustained CPU saturation). When preemption is
        /// not configured on the runtime, this returns zero.
        ///
        /// # Examples
        ///
        /// ```
        /// use tokio::runtime::Handle;
        ///
        /// # #[tokio::main(flavor = "current_thread")]
        /// # async fn main() {
        /// let metrics = Handle::current().metrics();
        ///
        /// let n = metrics.demoted_queue_depth();
        /// println!("{} tasks are currently in the demoted queue", n);
        /// # }
        /// ```
        pub fn demoted_queue_depth(&self) -> usize {
            self.handle.inner.demoted_queue_depth()
        }
    }

    #[cfg(not(loom))]
    feature! {
        #![all(
            tokio_unstable,
            feature = "preempt-hard"
        )]
        /// Returns the number of hard-suspended tasks currently pinned to the
        /// given worker thread.
        ///
        /// Under `Hard` preemption, tasks suspended mid-poll remain pinned to
        /// the OS worker thread that suspended them. A value greater than `1`
        /// indicates that the worker's native OS stack ("Stack #0") is occupied
        /// and overflow detached stacks are live; values approaching the
        /// per-worker cap (`64`) indicate severe CPU-hog pileup where the
        /// worker must resume pinned tasks ahead of ready work to free
        /// detached stacks. When preemption is disabled or running in soft-only
        /// mode, this returns zero.
        ///
        /// # Arguments
        ///
        /// `worker` is the index of the worker being queried. The given value
        /// must be between `0` and `num_workers()`.
        ///
        /// # Panics
        ///
        /// Panics when `worker` is greater than or equal to `num_workers()`.
        ///
        /// # Examples
        ///
        /// ```
        /// use tokio::runtime::Handle;
        ///
        /// # #[tokio::main(flavor = "current_thread")]
        /// # async fn main() {
        /// let metrics = Handle::current().metrics();
        ///
        /// let n = metrics.worker_suspended_queue_depth(0);
        /// println!("worker 0 currently has {} hard-suspended tasks", n);
        /// # }
        /// ```
        #[track_caller]
        pub fn worker_suspended_queue_depth(&self, worker: usize) -> usize {
            self.handle
                .inner
                .worker_metrics(worker)
                .suspended_queue_depth()
        }
    }

    #[cfg(not(loom))]
    feature! {
        #![all(
            tokio_unstable,
            target_has_atomic = "64",
            feature = "preempt"
        )]
        /// Returns the number of task poll slices on the given worker thread
        /// that completed after receiving a soft preemption signal.
        ///
        /// The counter starts at zero when the runtime is created and increases
        /// by one each time a poll slice finishes with a pending soft
        /// preemption request (whether the task yielded cooperatively at a
        /// budget/checkpoint point or finished its poll and demoted any LIFO
        /// successor). When preemption is not configured on the runtime, this
        /// counter remains zero.
        ///
        /// The counter is monotonically increasing. It is never decremented or
        /// reset to zero.
        ///
        /// # Arguments
        ///
        /// `worker` is the index of the worker being queried. The given value
        /// must be between `0` and `num_workers()`.
        ///
        /// # Panics
        ///
        /// Panics when `worker` is greater than or equal to `num_workers()`.
        ///
        /// # Examples
        ///
        /// ```
        /// use tokio::runtime::Handle;
        ///
        /// # #[tokio::main(flavor = "current_thread")]
        /// # async fn main() {
        /// let metrics = Handle::current().metrics();
        ///
        /// let n = metrics.worker_soft_preempt_count(0);
        /// println!("worker 0 experienced {} soft preemptions", n);
        /// # }
        /// ```
        #[track_caller]
        pub fn worker_soft_preempt_count(&self, worker: usize) -> u64 {
            self.handle
                .inner
                .worker_metrics(worker)
                .soft_preempt_count
                .load(Relaxed)
        }
    }

    #[cfg(not(loom))]
    feature! {
        #![all(
            tokio_unstable,
            target_has_atomic = "64",
            feature = "preempt-hard"
        )]
        /// Returns the number of times the given worker thread asynchronously
        /// suspended a task mid-poll via hard preemption.
        ///
        /// The counter starts at zero when the runtime is created and increases
        /// by one each time a task poll or resume on this worker is suspended
        /// mid-poll by a `Hard` [`PreemptionConfig`] pipeline. When preemption
        /// is disabled or running in soft-only mode, this counter remains zero.
        ///
        /// The counter is monotonically increasing. It is never decremented or
        /// reset to zero.
        ///
        /// # Arguments
        ///
        /// `worker` is the index of the worker being queried. The given value
        /// must be between `0` and `num_workers()`.
        ///
        /// # Panics
        ///
        /// Panics when `worker` is greater than or equal to `num_workers()`.
        ///
        /// # Examples
        ///
        /// ```
        /// use tokio::runtime::Handle;
        ///
        /// # #[tokio::main(flavor = "current_thread")]
        /// # async fn main() {
        /// let metrics = Handle::current().metrics();
        ///
        /// let n = metrics.worker_hard_preempt_count(0);
        /// println!("worker 0 experienced {} hard preemptions", n);
        /// # }
        /// ```
        ///
        /// [`PreemptionConfig`]: crate::runtime::preempt::PreemptionConfig
        #[track_caller]
        pub fn worker_hard_preempt_count(&self, worker: usize) -> u64 {
            self.handle
                .inner
                .worker_metrics(worker)
                .hard_preempt_count
                .load(Relaxed)
        }

        /// Returns the number of times the given worker thread fell back from
        /// `Hard` to `Soft` preemption.
        ///
        /// This counts both per-poll inline fallbacks (when acquiring a
        /// detached stack fails, for example due to `ENOMEM` or
        /// `vm.max_map_count` exhaustion) and worker-scope fallbacks (when a
        /// replacement `block_in_place` worker or a nested
        /// `current_thread::block_on` cannot initialize OS hard-preemption
        /// state and degrades to cooperative preemption).
        ///
        /// A non-zero value indicates OS resource pressure or nested worker
        /// state caused degradation from asynchronous preemption to cooperative
        /// preemption. Under normal operation, or when preemption is disabled
        /// or soft-only, this counter remains zero.
        ///
        /// The counter is monotonically increasing. It is never decremented or
        /// reset to zero.
        ///
        /// # Arguments
        ///
        /// `worker` is the index of the worker being queried. The given value
        /// must be between `0` and `num_workers()`.
        ///
        /// # Panics
        ///
        /// Panics when `worker` is greater than or equal to `num_workers()`.
        ///
        /// # Examples
        ///
        /// ```
        /// use tokio::runtime::Handle;
        ///
        /// # #[tokio::main(flavor = "current_thread")]
        /// # async fn main() {
        /// let metrics = Handle::current().metrics();
        ///
        /// let n = metrics.worker_hard_preempt_fallback_count(0);
        /// println!("worker 0 fell back from hard preemption {} times", n);
        /// # }
        /// ```
        #[track_caller]
        pub fn worker_hard_preempt_fallback_count(&self, worker: usize) -> u64 {
            self.handle
                .inner
                .worker_metrics(worker)
                .hard_preempt_fallback_count
                .load(Relaxed)
        }
    }
}
