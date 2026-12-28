//! Per-task fair-scheduling metadata (`TaskGroupSlot` + sticky `MlfqScore`)
//! and poll/spawn lifecycle hooks enabled under `feature = "preempt-fair"`.

use super::core::Header;
use super::Schedule;

use crate::loom::cell::UnsafeCell;
use crate::loom::sync::Arc;
use crate::runtime::context;
use crate::runtime::preempt::task_group::{TaskGroupInner, TaskGroupSlot};

use preempt_sched::mlfq::{MlfqConfig, MlfqScore};

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Monotonic flag latched to `true` the first time any [`TaskGroup`] is
/// created in this process so ungrouped tasks on runtimes without `TaskGroup`s
/// skip even the TLS check in [`enter_task_group`].
static HAS_ANY_TASK_GROUP: AtomicBool = AtomicBool::new(false);

#[inline]
pub(in crate::runtime) fn note_task_group_created() {
    if !HAS_ANY_TASK_GROUP.load(Ordering::Relaxed) {
        HAS_ANY_TASK_GROUP.store(true, Ordering::Relaxed);
    }
}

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
    pub(super) fn maybe_decay_cpu_score(&self, elapsed: Duration, fast_threshold: Duration) {
        let _ = self.cpu_score.maybe_decay(elapsed, fast_threshold);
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

struct TaskGroupGuard {
    prev: Option<*const TaskGroupInner>,
}

impl Drop for TaskGroupGuard {
    fn drop(&mut self) {
        // SAFETY: `self.prev` was the pointer previously stored in TLS (valid
        // for any outer frame).
        unsafe { context::set_current_task_group(self.prev) };
    }
}

#[inline]
fn enter_task_group(header: &Header) -> Option<TaskGroupGuard> {
    let next = header.fair.group().map(Arc::as_ptr);
    if next.is_none()
        && (!HAS_ANY_TASK_GROUP.load(Ordering::Relaxed) || !context::has_current_task_group())
    {
        return None;
    }
    // SAFETY: When `next` is `Some(ptr)`, `header` (and its `TaskGroupSlot`)
    // stays alive for the entire duration of `poll_future` until the returned
    // guard drops. When `next` is `None`, this clears any outer task's group
    // (for example, inside a nested `LocalSet` or `block_on`) and restores it
    // on drop.
    let prev = unsafe { context::set_current_task_group(next) };
    Some(TaskGroupGuard { prev })
}

pub(super) struct MlfqStart {
    preempt_enabled: bool,
    start: Option<Instant>,
    hard_suspended: bool,
    unconstrained_pending: bool,
}

impl MlfqStart {
    #[inline(always)]
    fn was_hard_suspended(&self) -> bool {
        self.hard_suspended
    }
}

/// Poll-scoped RAII guard managing `TaskGroup` TLS, hard-suspension tracking,
/// and sticky MLFQ poll timing. When preemption is not configured on the
/// scheduler (and no `TaskGroup` has been created), entering and exiting this
/// guard performs zero TLS lookups.
pub(super) struct PollGuard {
    group_guard: Option<TaskGroupGuard>,
    preempt_enabled: bool,
    mlfq_start: Option<Instant>,
    prev_hard_suspended: bool,
    prev_unconstrained_pending: bool,
}

impl PollGuard {
    #[inline]
    pub(super) fn enter(header: &Header, preempt_enabled: bool) -> Self {
        if !preempt_enabled {
            return Self {
                group_guard: enter_task_group(header),
                preempt_enabled: false,
                mlfq_start: None,
                prev_hard_suspended: false,
                prev_unconstrained_pending: false,
            };
        }
        let mlfq_start = header.fair.is_cpu_bound().then(Instant::now);
        let (group_guard, prev_hard_suspended, prev_unconstrained_pending) =
            crate::loom::preempt::defer::scope(|| {
                (
                    enter_task_group(header),
                    context::replace_poll_hard_suspended(false),
                    context::replace_poll_unconstrained_pending(false),
                )
            });
        Self {
            group_guard,
            preempt_enabled: true,
            mlfq_start,
            prev_hard_suspended,
            prev_unconstrained_pending,
        }
    }

    #[inline]
    pub(super) fn exit_poll(mut self) -> MlfqStart {
        let preempt_enabled = self.preempt_enabled;
        let start = self.mlfq_start;
        self.preempt_enabled = false;
        let (hard_suspended, unconstrained_pending) = if preempt_enabled {
            crate::loom::preempt::defer::scope(|| {
                drop(self.group_guard.take());
                (
                    context::replace_poll_hard_suspended(self.prev_hard_suspended),
                    context::replace_poll_unconstrained_pending(self.prev_unconstrained_pending),
                )
            })
        } else {
            drop(self.group_guard.take());
            (false, false)
        };
        MlfqStart {
            preempt_enabled,
            start,
            hard_suspended,
            unconstrained_pending,
        }
    }
}

impl Drop for PollGuard {
    #[inline]
    fn drop(&mut self) {
        if self.preempt_enabled {
            crate::loom::preempt::defer::scope(|| {
                drop(self.group_guard.take());
                context::replace_poll_hard_suspended(self.prev_hard_suspended);
                context::replace_poll_unconstrained_pending(self.prev_unconstrained_pending);
            });
        }
    }
}

#[inline]
pub(super) fn on_pending<S: Schedule>(header: &Header, scheduler: &S, start: MlfqStart) {
    if !start.preempt_enabled {
        return;
    }
    if (!start.unconstrained_pending && crate::task::coop::was_preempted())
        || start.was_hard_suspended()
    {
        header.fair.mark_cpu_bound();
    } else if let Some(start) = start.start {
        let fast_threshold = scheduler.fast_poll_threshold();
        header
            .fair
            .maybe_decay_cpu_score(start.elapsed(), fast_threshold);
    }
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
