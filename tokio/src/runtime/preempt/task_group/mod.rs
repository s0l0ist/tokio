//! General-purpose weighted fair scheduling groups (`TaskGroup`) for
//! preemptible Tokio runtimes (`feature = "preempt-fair"`).
//!
//! Built atop [`preempt_sched::wfq::FairGroup`] and
//! [`preempt_sched::wfq::FairTaskGuard`] using a scheduler-agnostic intrusive
//! [`GroupQueue`] backed by [`Inject<()>`](crate::runtime::scheduler::Inject)
//! so `Option<TaskGroupSlot>` stays 8 bytes on `task::Header` across both
//! `current_thread` and `multi_thread` schedulers.

mod queue;

pub(crate) use queue::{ErasedNotified, GroupQueue, TaskGroupInner, TaskGroupSlot};

use crate::loom::sync::Arc;
use crate::runtime::handle::Handle;
use crate::runtime::task::JoinHandle;

use std::fmt;
use std::future::Future;
use std::time::Duration;

use preempt_sched::wfq::FairConfig;

tokio_thread_local! {
    static PENDING_SPAWN_GROUP: std::cell::Cell<Option<*const TaskGroupInner>> =
        const { std::cell::Cell::new(None) };
}

struct PendingSpawnGroupGuard(Option<*const TaskGroupInner>);

impl PendingSpawnGroupGuard {
    fn enter(ptr: *const TaskGroupInner) -> Self {
        let prev = PENDING_SPAWN_GROUP.with(|cell| cell.replace(Some(ptr)));
        Self(prev)
    }
}

impl Drop for PendingSpawnGroupGuard {
    fn drop(&mut self) {
        let _ = PENDING_SPAWN_GROUP.try_with(|cell| cell.set(self.0));
    }
}

/// Claims the pending [`TaskGroupInner`] installed by [`Handle::spawn_in_group`]
/// during [`OwnedTasks::bind_inner`](crate::runtime::task::OwnedTasks).
#[inline]
pub(in crate::runtime) fn take_pending_spawn_group() -> Option<Arc<TaskGroupInner>> {
    let ptr = PENDING_SPAWN_GROUP
        .try_with(|cell| cell.take())
        .ok()
        .flatten()?;
    // SAFETY: `ptr` comes from `Arc::as_ptr(group.inner())` of a `&TaskGroup`
    // kept alive on the stack for the entire `PendingSpawnGroupGuard` scope
    // around `Handle::spawn_named` (with hard preemption deferred).
    unsafe {
        Arc::increment_strong_count(ptr);
        Some(Arc::from_raw(ptr))
    }
}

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
        crate::runtime::task::fair::note_task_group_created();
        let queue = GroupQueue::new(Some(self.id()));
        let inner = self
            .inner
            .create_task_group(queue, config.into_fair_config());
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
        crate::loom::preempt::defer::scope(|| {
            let _guard = PendingSpawnGroupGuard::enter(Arc::as_ptr(group.inner()));
            if crate::runtime::AutoBox::<F>::SHOULD_BOX {
                self.spawn_named(Box::pin(future), meta)
            } else {
                self.spawn_named(future, meta)
            }
        })
    }
}
