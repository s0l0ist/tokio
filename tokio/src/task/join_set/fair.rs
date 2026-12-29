use super::JoinSet;
use crate::runtime::Handle;
use crate::task::AbortHandle;
use std::future::Future;

impl<T: 'static> JoinSet<T> {
    /// Spawn the provided task into `group` (on the runtime that created
    /// `group`) and store it in this `JoinSet`, returning an [`AbortHandle`]
    /// that can be used to remotely cancel it.
    #[track_caller]
    pub fn spawn_in_group<F>(
        &mut self,
        group: &crate::runtime::TaskGroup,
        task: F,
    ) -> AbortHandle
    where
        F: Future<Output = T>,
        F: Send + 'static,
        T: Send,
    {
        self.insert(group.spawn(task))
    }

    /// Spawn the provided task on the current runtime without attributing it
    /// to any [`TaskGroup`](crate::runtime::TaskGroup), even when called from
    /// inside a group configured with
    /// [`TaskGroupConfig::inherit_on_spawn`](crate::runtime::TaskGroupConfig::inherit_on_spawn),
    /// and store it in this `JoinSet`.
    ///
    /// # Panics
    ///
    /// This method panics if called outside of a Tokio runtime.
    #[track_caller]
    pub fn spawn_ungrouped<F>(&mut self, task: F) -> AbortHandle
    where
        F: Future<Output = T>,
        F: Send + 'static,
        T: Send,
    {
        self.insert(crate::task::spawn::spawn_ungrouped(task))
    }

    /// Spawn the provided task on the provided runtime without attributing it
    /// to any [`TaskGroup`](crate::runtime::TaskGroup), even when called from
    /// inside a group configured with
    /// [`TaskGroupConfig::inherit_on_spawn`](crate::runtime::TaskGroupConfig::inherit_on_spawn),
    /// and store it in this `JoinSet`.
    #[track_caller]
    pub fn spawn_ungrouped_on<F>(&mut self, task: F, handle: &Handle) -> AbortHandle
    where
        F: Future<Output = T>,
        F: Send + 'static,
        T: Send,
    {
        self.insert(handle.spawn_ungrouped(task))
    }
}
