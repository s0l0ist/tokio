//! Per-task fair-scheduling metadata (`TaskGroupSlot` + sticky `MlfqScore`)
//! and poll/spawn lifecycle hooks enabled under `feature = "preempt-fair"`.

use super::core::Header;
use super::Schedule;

use crate::loom::cell::UnsafeCell;
use crate::loom::sync::Arc;
use crate::runtime::context;
use crate::runtime::task_group::{TaskGroupInner, TaskGroupSlot};

use preempt_sched::mlfq::{MlfqConfig, MlfqScore};

use std::ptr::NonNull;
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

/// Cloned optional `TaskGroupInner` handle carried across a poll or inside a
/// hard-suspended entry.
#[derive(Clone, Default)]
pub(in super::super) struct GroupHandle(Option<Arc<TaskGroupInner>>);

impl GroupHandle {
    #[inline]
    fn from_header(header: &Header) -> Self {
        Self(header.fair.group().cloned())
    }

    #[inline]
    pub(in super::super) fn as_arc(&self) -> Option<&Arc<TaskGroupInner>> {
        self.0.as_ref()
    }
}

/// Non-owning pointer to a live `Header` captured before polling a task so
/// `Outcome::Suspended` can mark it CPU-bound while its `LocalNotified` stays
/// frozen on the suspended stack. Zero-sized when `feature = "preempt-hard"` is
/// disabled.
#[derive(Clone, Copy)]
pub(in super::super) struct LiveHeader(#[cfg(feature = "preempt-hard")] Option<NonNull<Header>>);

impl LiveHeader {
    #[inline]
    pub(in super::super) const fn none() -> Self {
        Self(
            #[cfg(feature = "preempt-hard")]
            None,
        )
    }

    #[inline]
    const fn some(_ptr: NonNull<Header>) -> Self {
        Self(
            #[cfg(feature = "preempt-hard")]
            Some(_ptr),
        )
    }

    /// Marks the pointed-to `Header` as CPU-bound.
    ///
    /// # Safety
    ///
    /// When `Some`, the `Header` must still be alive for the duration of this call.
    #[inline]
    pub(in super::super) unsafe fn mark_cpu_bound(self) {
        #[cfg(feature = "preempt-hard")]
        if let Some(header) = self.0 {
            unsafe { header.as_ref() }.fair.mark_cpu_bound();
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
    if next.is_none() && !context::has_current_task_group() {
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

pub(super) struct MlfqStart(Option<Instant>);

/// Poll-scoped RAII guard managing `TaskGroup` TLS and sticky MLFQ poll timing.
pub(super) struct PollGuard {
    group_guard: Option<TaskGroupGuard>,
    mlfq_start: Option<Instant>,
}

impl PollGuard {
    #[inline]
    pub(super) fn enter(header: &Header) -> Self {
        let group_guard = enter_task_group(header);
        let mlfq_start = header.fair.is_cpu_bound().then(Instant::now);
        Self {
            group_guard,
            mlfq_start,
        }
    }

    #[inline]
    pub(super) fn exit_poll(self) -> MlfqStart {
        drop(self.group_guard);
        MlfqStart(self.mlfq_start)
    }
}

#[inline]
pub(super) fn on_pending<S: Schedule>(header: &Header, scheduler: &S, start: MlfqStart) {
    if crate::task::coop::was_preempted() {
        header.fair.mark_cpu_bound();
    } else if let Some(start) = start.0 {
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
    pub(in super::super) fn fair_poll_meta(&self) -> (LiveHeader, GroupHandle) {
        (
            LiveHeader::some(self.task.raw.header_ptr()),
            GroupHandle::from_header(self.task.header()),
        )
    }
}
