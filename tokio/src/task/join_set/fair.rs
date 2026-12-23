use super::JoinSet;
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
}
