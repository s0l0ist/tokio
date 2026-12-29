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

/// Configuration for creating a [`TaskGroup`] via
/// [`Handle::create_task_group`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TaskGroupConfig {
    fair: FairConfig,
    inherit_on_spawn: bool,
}

impl TaskGroupConfig {
    /// Creates a default configuration with weight `100` and spawn
    /// inheritance disabled.
    pub const fn new() -> Self {
        Self {
            fair: FairConfig::new(),
            inherit_on_spawn: false,
        }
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
    pub const fn weight(mut self, weight: u32) -> Self {
        self.fair = self.fair.with_weight(weight);
        self
    }

    /// Controls whether tasks running in this group automatically attribute
    /// child tasks spawned on the same runtime via plain `tokio::spawn`,
    /// `Handle::spawn`, `Runtime::spawn`, `JoinSet::spawn`, `JoinSet::spawn_on`,
    /// or `task::Builder::spawn` / `spawn_on` to this group.
    ///
    /// Defaults to `false`, requiring explicit [`TaskGroup::spawn`],
    /// [`Handle::spawn_in_group`], or [`JoinSet::spawn_in_group`](crate::task::JoinSet::spawn_in_group)
    /// calls.
    ///
    /// Cross-runtime spawns (via another runtime's [`Handle`] or inside another
    /// runtime's `enter()` guard), `LocalSet::spawn_local`,
    /// `LocalRuntime::spawn_local`, and `spawn_blocking` never inherit a group.
    /// Code inside an inheriting group can opt out via
    /// [`Handle::spawn_ungrouped`], [`JoinSet::spawn_ungrouped`](crate::task::JoinSet::spawn_ungrouped),
    /// [`JoinSet::spawn_ungrouped_on`](crate::task::JoinSet::spawn_ungrouped_on),
    /// or [`TaskGroup::without_current`].
    pub const fn inherit_on_spawn(mut self, inherit: bool) -> Self {
        self.inherit_on_spawn = inherit;
        self
    }

    const fn into_fair_config(self) -> FairConfig {
        self.fair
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

    /// Runs `f` with no current [`TaskGroup`] visible in task-local context.
    ///
    /// Inside `f`, [`TaskGroup::try_current`] returns `None` and plain
    /// `tokio::spawn` / `Handle::spawn` / `JoinSet::spawn` calls spawn
    /// ungrouped even when invoked from a task in an inheriting group. The
    /// outer task's group is restored when `f` returns or unwinds (and the
    /// outer task itself continues to be billed to its own group).
    pub fn without_current<R>(f: impl FnOnce() -> R) -> R {
        crate::runtime::context::without_task_group(f)
    }

    /// Returns whether plain spawns from tasks in this group inherit group
    /// membership on the same runtime.
    pub fn inherits_on_spawn(&self) -> bool {
        self.inner.queue().inherit_on_spawn()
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
            .field("inherit_on_spawn", &self.inherits_on_spawn())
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
        let queue = GroupQueue::new(Some(self.id())).with_inherit_on_spawn(config.inherit_on_spawn);
        let inner = self
            .inner
            .create_task_group(queue, config.into_fair_config());
        TaskGroup::new(self.clone(), inner)
    }

    /// Spawns a future onto this runtime without attributing it to any
    /// [`TaskGroup`], even when called from inside a group configured with
    /// [`TaskGroupConfig::inherit_on_spawn`].
    #[track_caller]
    pub fn spawn_ungrouped<F>(&self, future: F) -> JoinHandle<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        let fut_size = size_of::<F>();
        let meta = crate::util::trace::SpawnMeta::new_unnamed(fut_size);
        if crate::runtime::AutoBox::<F>::SHOULD_BOX {
            self.spawn_named_ungrouped(Box::pin(future), meta)
        } else {
            self.spawn_named_ungrouped(future, meta)
        }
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
        let group = Arc::clone(group.inner());
        if crate::runtime::AutoBox::<F>::SHOULD_BOX {
            self.spawn_named_in_group(Box::pin(future), meta, group)
        } else {
            self.spawn_named_in_group(future, meta, group)
        }
    }
}
