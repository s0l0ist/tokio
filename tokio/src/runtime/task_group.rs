//! General-purpose weighted fair scheduling groups (`TaskGroup`) for
//! preemptible Tokio runtimes (`feature = "preempt-fair"`).
//!
//! Built atop [`preempt_sched::wfq::FairGroup`] and
//! [`preempt_sched::wfq::FairTaskGuard`] using a scheduler-agnostic intrusive
//! [`GroupQueue`] backed by [`Inject<()>`] so `Option<TaskGroupSlot>` stays
//! 8 bytes on `task::Header` across both `current_thread` and `multi_thread`
//! schedulers.

use crate::loom::sync::Arc;
use crate::runtime::handle::Handle;
use crate::runtime::scheduler::Inject;
use crate::runtime::task::{JoinHandle, Notified, Schedule};

use std::fmt;
use std::future::Future;
use std::time::Duration;

use preempt_sched::wfq::{FairConfig, FairGroup, FairQueue, FairTaskGuard};

/// Configuration for creating a [`TaskGroup`] via
/// [`Handle::create_task_group`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TaskGroupConfig(FairConfig);

impl TaskGroupConfig {
    /// Creates a default configuration with weight `100`.
    pub const fn new() -> Self {
        Self(FairConfig::new())
    }

    /// Sets the relative CPU weight for the group (`1..=10_000`, default `100`).
    ///
    /// Higher weights receive proportionally more demoted/preempted CPU share under
    /// contention (for example, weight `200` receives 2x the CPU share of
    /// weight `100`).
    ///
    /// # Panics
    ///
    /// Panics if `weight` is `0` or greater than `10_000`.
    #[track_caller]
    pub const fn weight(self, weight: u32) -> Self {
        Self(self.0.with_weight(weight))
    }

    const fn into_fair_config(self) -> FairConfig {
        self.0
    }
}

/// Scheduler-erased `Notified<S>` backed by `Notified<()>` (an 8-byte
/// `RawTask` whose `Drop` deallocates via the task's type-erased vtable).
#[repr(transparent)]
pub(super) struct ErasedNotified(Notified<()>);

// SAFETY: Only constructed from `Notified<S>` where `S: Schedule` (which is
// `Send + Sync`), and `Task<()>::drop` uses the task header's vtable.
unsafe impl Send for ErasedNotified {}
unsafe impl Sync for ErasedNotified {}

impl ErasedNotified {
    #[inline]
    pub(super) fn from_notified<S: Schedule>(task: Notified<S>) -> Self {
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
    pub(super) unsafe fn into_notified<S: Schedule>(self) -> Notified<S> {
        unsafe { Notified::from_raw(self.0.into_raw()) }
    }
}

/// Scheduler-agnostic intrusive [`FairQueue`] for both ungrouped default
/// demoted queues and per-[`TaskGroup`] queues.
pub(super) struct GroupQueue {
    runtime_id: Option<crate::runtime::Id>,
    queue: Inject<()>,
}

impl GroupQueue {
    pub(super) fn new(runtime_id: Option<crate::runtime::Id>) -> Self {
        Self {
            runtime_id,
            queue: Inject::new(),
        }
    }

    #[inline]
    fn runtime_id(&self) -> crate::runtime::Id {
        self.runtime_id
            .expect("TaskGroup queue always carries a runtime_id")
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

/// Runtime-internal shared state for a [`TaskGroup`].
///
/// Intentionally holds no strong `Arc<Handle>` so storing `FairTaskGuard` on
/// `task::Header` cannot form a reference cycle with `OwnedTasks`.
pub(super) type TaskGroupInner = FairGroup<GroupQueue>;

/// Owned 8-byte slot stored in `task::Header` that keeps `active_tasks`
/// balanced on task deallocation (including abort, panic, and shutdown).
pub(super) type TaskGroupSlot = FairTaskGuard<GroupQueue>;

const _: () = {
    assert!(std::mem::size_of::<Option<TaskGroupSlot>>() == std::mem::size_of::<*const ()>());
};

/// A weighted fair scheduling group bound to a Tokio runtime.
///
/// Tasks spawned into a `TaskGroup` share a weighted CFS virtual runtime
/// (`vruntime`). When a group burns ahead of other active groups, its newly
/// woken and spawned tasks route directly into its stealable demoted queue so
/// interactive ready tasks remain responsive and competing groups share CPU
/// proportionally to their weights regardless of per-group task fan-out.
#[derive(Clone)]
pub struct TaskGroup {
    handle: Handle,
    inner: Arc<TaskGroupInner>,
}

impl TaskGroup {
    fn new(handle: Handle, inner: Arc<TaskGroupInner>) -> Self {
        Self { handle, inner }
    }

    fn inner(&self) -> &Arc<TaskGroupInner> {
        &self.inner
    }

    /// Spawns a future onto this group's runtime, attributed to this group.
    #[track_caller]
    pub fn spawn<F>(&self, future: F) -> JoinHandle<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        self.handle.spawn_in_group(self, future)
    }

    /// Returns the [`TaskGroup`] attached to the currently executing task, if
    /// any.
    ///
    /// Returns `None` outside a grouped task or if called inside an `enter()`
    /// guard belonging to a different runtime.
    pub fn try_current() -> Option<Self> {
        let handle = Handle::try_current().ok()?;
        let inner = crate::runtime::context::current_task_group()?;
        if inner.queue().runtime_id() != handle.id() {
            return None;
        }
        Some(Self { handle, inner })
    }

    /// Returns the group's current relative CPU weight.
    pub fn weight(&self) -> u32 {
        self.inner.weight()
    }

    /// Dynamically updates the group's relative CPU weight (`1..=10_000`).
    ///
    /// # Panics
    ///
    /// Panics if `weight` is `0` or greater than `10_000`.
    #[track_caller]
    pub fn set_weight(&self, weight: u32) {
        self.inner.set_weight(weight);
    }

    /// Returns total unweighted execution time billed to tasks in this group.
    pub fn cpu_time(&self) -> Duration {
        self.inner.usage_duration()
    }

    /// Returns the group's current weighted virtual runtime.
    pub fn vruntime(&self) -> Duration {
        self.inner.vruntime_duration()
    }

    /// Returns the number of live (not yet deallocated) tasks bound to this
    /// group.
    pub fn active_tasks(&self) -> usize {
        self.inner.active_tasks()
    }

    /// Returns `true` if two `TaskGroup` handles refer to the same underlying
    /// group.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl fmt::Debug for TaskGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TaskGroup")
            .field("runtime_id", &self.inner.queue().runtime_id())
            .field("weight", &self.weight())
            .field("cpu_time", &self.cpu_time())
            .field("vruntime", &self.vruntime())
            .field("active_tasks", &self.active_tasks())
            .finish()
    }
}

impl Handle {
    /// Creates a new weighted fair scheduling [`TaskGroup`] bound to this
    /// runtime.
    pub fn create_task_group(&self, config: TaskGroupConfig) -> TaskGroup {
        let initial_vruntime = self.inner.min_vruntime_ns();
        let queue = GroupQueue::new(Some(self.id()));
        let inner = Arc::new(TaskGroupInner::new(
            queue,
            config.into_fair_config(),
            initial_vruntime,
        ));
        TaskGroup::new(self.clone(), inner)
    }

    /// Spawns a future onto this runtime, attributed to `group`.
    ///
    /// # Panics
    ///
    /// Panics if `group` was created on a different runtime.
    #[track_caller]
    pub fn spawn_in_group<F>(&self, group: &TaskGroup, future: F) -> JoinHandle<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        assert_eq!(
            group.inner().queue().runtime_id(),
            self.id(),
            "TaskGroup belongs to a different Tokio runtime"
        );
        let fut_size = size_of::<F>();
        let meta = crate::util::trace::SpawnMeta::new_unnamed(fut_size);
        if crate::runtime::AutoBox::<F>::SHOULD_BOX {
            self.spawn_in_group_named(group, Box::pin(future), meta)
        } else {
            self.spawn_in_group_named(group, future, meta)
        }
    }

    #[track_caller]
    fn spawn_in_group_named<F>(
        &self,
        group: &TaskGroup,
        future: F,
        _meta: crate::util::trace::SpawnMeta<'_>,
    ) -> JoinHandle<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        let id = crate::runtime::task::Id::next();
        #[cfg(all(
            tokio_unstable,
            feature = "taskdump",
            feature = "rt",
            target_os = "linux",
            any(
                target_arch = "aarch64",
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "s390x"
            )
        ))]
        let future = super::task::trace::Trace::root(future);
        #[cfg(all(tokio_unstable, feature = "tracing"))]
        let future = crate::util::trace::task(future, "task", _meta, id.as_u64());
        self.inner
            .spawn_in_group(future, id, _meta.spawned_at, Arc::clone(group.inner()))
    }
}
