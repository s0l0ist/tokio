use super::OwnedTasks;
use crate::future::Future;
use crate::loom::sync::Arc;
use crate::runtime::task::{Id, JoinHandle, Notified, Schedule, SpawnLocation};
use crate::runtime::preempt::task_group::TaskGroupInner;

impl<S: 'static> OwnedTasks<S> {
    /// Binds the provided task to this `OwnedTasks` instance, attaching a
    /// fair-scheduling group before publication.
    pub(in crate::runtime) fn bind_with_group<T>(
        &self,
        task: T,
        scheduler: S,
        id: Id,
        spawned_at: SpawnLocation,
        group: Arc<TaskGroupInner>,
    ) -> (JoinHandle<T::Output>, Option<Notified<S>>)
    where
        S: Schedule,
        T: Future + Send + 'static,
        T::Output: Send + 'static,
    {
        let (task, notified, join) = super::super::new_task(task, scheduler, id, spawned_at);
        unsafe {
            // SAFETY: We just created the task and have exclusive ownership
            // before publishing it to `OwnedTasks` or any scheduler queue.
            task.header().fair.set_group(group);
        }
        let notified = unsafe { self.bind_inner(task, notified) };
        (join, notified)
    }
}
