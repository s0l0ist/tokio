//! Per-task fair-scheduling metadata (`TaskGroupSlot` + sticky `MlfqScore`)
//! and poll-scoped TLS/MLFQ hook enabled under `feature = "preempt-fair"`.

use super::core::Header;
use super::{Id, Schedule};

use crate::loom::cell::UnsafeCell;
use crate::loom::sync::Arc;
use crate::runtime::context::{self, FairPollTls};
use crate::runtime::preempt::task_group::{TaskGroupInner, TaskGroupSlot};

use preempt_sched::mlfq::{MlfqConfig, MlfqScore};

use std::task::Poll;
use std::time::{Duration, Instant};

/// Fair-scheduling metadata embedded in `task::Header`.
pub(super) struct HeaderFair {
    /// Optional scheduling/fairness group bound at spawn time. Set once before
    /// the task is pushed into `OwnedTasks` or scheduled, then strictly
    /// read-only until deallocation.
    group: UnsafeCell<Option<TaskGroupSlot>>,

    /// Sticky MLFQ CPU-bound score (`0` = interactive / ready, `1..=4` =
    /// CPU-bound / demoted). Updated on preemption and decayed on fast
    /// non-preempted polls so known CPU hogs route straight into the stealable
    /// demoted queue across `.await` and channel wakes.
    cpu_score: MlfqScore,
}

impl HeaderFair {
    pub(super) fn new() -> Self {
        Self {
            group: UnsafeCell::new(None),
            cpu_score: MlfqScore::new(),
        }
    }

    #[inline]
    pub(super) fn mark_cpu_bound(&self) {
        self.cpu_score.mark(MlfqConfig::default());
    }

    #[inline]
    pub(super) fn is_cpu_bound(&self) -> bool {
        self.cpu_score.is_demoted()
    }

    #[inline]
    fn record_pending(
        &self,
        poll_fair: FairPollTls,
        mlfq_start: Option<Instant>,
        fast_threshold: Duration,
    ) {
        if (!poll_fair.unconstrained_pending && crate::task::coop::should_preempt())
            || poll_fair.was_hard_suspended()
        {
            self.mark_cpu_bound();
        } else if let Some(start) = mlfq_start {
            let _ = self.cpu_score.maybe_decay(start.elapsed(), fast_threshold);
        }
    }

    /// Binds a `TaskGroup` to a freshly allocated task header.
    ///
    /// # Safety
    ///
    /// The caller must guarantee exclusive access to `self` (before the task
    /// is published to `OwnedTasks` or any scheduler queue).
    #[inline]
    pub(super) unsafe fn set_group(&self, group: Arc<TaskGroupInner>) {
        // SAFETY: Caller guarantees exclusive access to `self` before task publication.
        unsafe { self.group.with_mut(|ptr| *ptr = Some(group.track_task())) };
    }

    #[inline]
    pub(super) fn group(&self) -> Option<&Arc<TaskGroupInner>> {
        // SAFETY: `set_group` only runs once under exclusive ownership during
        // task creation before publication; all subsequent accesses are shared
        // reads.
        unsafe {
            self.group
                .with(|ptr| (*ptr).as_ref().map(TaskGroupSlot::group))
        }
    }
}

/// Runs `f` inside a single `run_scoped` TLS swap that installs both
/// `current_task_id` and `FairPollTls` (`task_group`, `hard_suspended`,
/// `unconstrained_pending`), then updates sticky MLFQ state if the poll
/// returned `Poll::Pending`.
#[inline]
pub(super) fn poll_with_fair_tls<S: Schedule, O>(
    header: &Header,
    scheduler: &S,
    task_id: Id,
    f: impl FnOnce() -> Poll<O>,
) -> Poll<O> {
    let fast_threshold = scheduler.mlfq_fast_poll_threshold();
    let mlfq_start = if fast_threshold.is_some() && header.fair.is_cpu_bound() {
        Some(Instant::now())
    } else {
        None
    };
    let next_group = header.fair.group().map(Arc::as_ptr);
    let mut poll_fair = FairPollTls::default();

    let res = crate::loom::preempt::tls::run_scoped(
        // SAFETY: `header` (and its `TaskGroupSlot`) stays alive for the
        // entire `run_scoped` call until the exit closure restores TLS.
        || unsafe { context::enter_task_poll(Some(task_id), next_group) },
        |prev| {
            // SAFETY: `prev` was captured from TLS in `enter_task_poll`.
            poll_fair = unsafe { context::exit_task_poll(prev) };
        },
        f,
    );

    if res.is_pending() {
        if let Some(fast_threshold) = fast_threshold {
            header
                .fair
                .record_pending(poll_fair, mlfq_start, fast_threshold);
        }
    }

    res
}

impl<S> super::Notified<S> {
    #[inline]
    pub(in super::super) fn mark_cpu_bound(&self) {
        self.0.header().fair.mark_cpu_bound();
    }

    #[inline]
    pub(in super::super) fn is_cpu_bound(&self) -> bool {
        self.0.header().fair.is_cpu_bound()
    }

    #[inline]
    pub(in super::super) fn group(&self) -> Option<&Arc<TaskGroupInner>> {
        self.0.header().fair.group()
    }
}

impl<S> super::LocalNotified<S> {
    #[inline]
    pub(in super::super) fn group(&self) -> Option<&Arc<TaskGroupInner>> {
        self.task.header().fair.group()
    }
}
