//! Scheduler-agnostic intrusive [`FairQueue`] storage ([`GroupQueue`]) and
//! type-erased [`ErasedNotified`] wrapper for [`TaskGroup`](super::TaskGroup).

use crate::runtime::scheduler::Inject;
use crate::runtime::task::{Notified, Schedule};

use preempt_sched::wfq::{FairGroup, FairQueue, FairTaskGuard};

/// Scheduler-erased `Notified<S>` backed by `Notified<()>` (an 8-byte
/// `RawTask` whose `Drop` deallocates via the task's type-erased vtable).
#[repr(transparent)]
pub(crate) struct ErasedNotified(Notified<()>);

// SAFETY: Only constructed from `Notified<S>` where `S: Schedule` (which is
// `Send + Sync`), and `Task<()>::drop` uses the task header's vtable.
unsafe impl Send for ErasedNotified {}
unsafe impl Sync for ErasedNotified {}

impl ErasedNotified {
    #[inline]
    pub(in crate::runtime::preempt) fn from_notified<S: Schedule>(task: Notified<S>) -> Self {
        // SAFETY: `Notified<S>` and `Notified<()>` are both `#[repr(transparent)]`
        // wrappers around `RawTask` (`NonNull<Header>`).
        Self(unsafe { Notified::from_raw(task.into_raw()) })
    }

    /// Reconstitutes a typed `Notified<S>`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee this task was originally created for scheduler
    /// `S` (upheld because every [`GroupQueue`] belongs to a single runtime).
    #[inline]
    pub(in crate::runtime::preempt) unsafe fn into_notified<S: Schedule>(self) -> Notified<S> {
        unsafe { Notified::from_raw(self.0.into_raw()) }
    }

    /// Borrows this type-erased notification as `&Notified<S>`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee this task was originally created for scheduler
    /// `S`.
    #[inline]
    pub(in crate::runtime::preempt) unsafe fn as_notified_ref<S: Schedule>(&self) -> &Notified<S> {
        // SAFETY: `ErasedNotified` and `Notified<S>` are both `#[repr(transparent)]`
        // wrappers around `RawTask` (`NonNull<Header>`).
        unsafe { &*(self as *const Self as *const Notified<S>) }
    }
}

/// Scheduler-agnostic intrusive [`FairQueue`] for both ungrouped default
/// demoted queues and per-[`TaskGroup`](super::TaskGroup) queues.
pub(crate) struct GroupQueue {
    runtime_id: Option<crate::runtime::Id>,
    inherit_on_spawn: bool,
    queue: Inject<()>,
}

impl GroupQueue {
    pub(in crate::runtime::preempt) fn new(runtime_id: Option<crate::runtime::Id>) -> Self {
        Self {
            runtime_id,
            inherit_on_spawn: false,
            queue: Inject::new(),
        }
    }

    pub(in crate::runtime::preempt) fn with_inherit_on_spawn(mut self, inherit: bool) -> Self {
        self.inherit_on_spawn = inherit;
        self
    }

    #[inline]
    pub(in crate::runtime) fn runtime_id(&self) -> crate::runtime::Id {
        self.runtime_id
            .expect("TaskGroup queue always carries a runtime_id")
    }

    #[inline]
    pub(in crate::runtime) fn inherit_on_spawn(&self) -> bool {
        self.inherit_on_spawn
    }
}

impl Drop for GroupQueue {
    fn drop(&mut self) {
        while self.queue.pop().is_some() {}
    }
}

impl FairQueue for GroupQueue {
    type Item = ErasedNotified;

    #[inline]
    fn push(&self, item: Self::Item) {
        self.queue.push(item.0);
    }

    #[inline]
    fn pop(&self) -> Option<Self::Item> {
        self.queue.pop().map(ErasedNotified)
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    #[inline]
    fn len(&self) -> usize {
        self.queue.len()
    }

    fn close(&self) {
        self.queue.close();
    }
}

/// Runtime-internal shared state for a [`TaskGroup`](super::TaskGroup).
///
/// Intentionally holds no strong `Arc<Handle>` so storing `FairTaskGuard` on
/// `task::Header` cannot form a reference cycle with `OwnedTasks`.
pub(crate) type TaskGroupInner = FairGroup<GroupQueue>;

/// Owned 8-byte slot stored in `task::Header` that keeps `active_tasks`
/// balanced on task deallocation (including abort, panic, and shutdown).
pub(crate) type TaskGroupSlot = FairTaskGuard<GroupQueue>;

const _: () = {
    assert!(std::mem::size_of::<Option<TaskGroupSlot>>() == std::mem::size_of::<*const ()>());
};
