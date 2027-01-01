//! Weighted fair scheduling groups for the preemptive multi-threaded runtime.

use std::fmt;
use std::future::Future;
use std::time::Duration;

use preempt_sched::Group;

use super::super::{Handle, Notified};
use crate::loom::sync::Arc;
use crate::runtime::scheduler;
use crate::runtime::task::JoinHandle;

/// Weighted fair scheduling group attached to a preemptive Tokio
/// [`Runtime`](crate::runtime::Runtime).
///
/// Tasks spawned via [`FairGroup::spawn`], along with child tasks they spawn
/// using [`tokio::spawn`](crate::spawn), share this group's relative CPU weight
/// under contention.
///
/// **Note**: This is an [unstable API][unstable]. The public API of this type
/// may break in 1.x releases. See [the documentation on unstable
/// features][unstable] for details.
///
/// [unstable]: crate#unstable-features
#[derive(Clone)]
pub struct FairGroup {
    handle: Arc<Handle>,
    group: Group<Notified>,
}

impl FairGroup {
    pub(super) fn new(handle: Arc<Handle>, group: Group<Notified>) -> Self {
        Self { handle, group }
    }

    /// Spawns `future` into this weighted fair scheduling group.
    ///
    /// Child tasks subsequently spawned via [`tokio::spawn`](crate::spawn)
    /// while `future` is executing inherit this group unless explicitly spawned
    /// into another [`FairGroup`].
    #[track_caller]
    pub fn spawn<F>(&self, future: F) -> JoinHandle<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        let _spawn = self.group.enter_spawn();
        crate::runtime::Handle {
            inner: scheduler::Handle::MultiThread(Arc::clone(&self.handle)),
        }
        .spawn(future)
    }

    /// Returns this group's relative scheduling weight (`1..=10_000`).
    #[must_use]
    pub fn weight(&self) -> u32 {
        self.group.weight().get()
    }

    /// Returns total unweighted resource usage billed to this group.
    #[must_use]
    pub fn usage(&self) -> Duration {
        self.group.usage()
    }

    /// Returns weighted virtual runtime accrued by this group.
    #[must_use]
    pub fn vruntime(&self) -> u64 {
        self.group.vruntime()
    }
}

impl fmt::Debug for FairGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FairGroup")
            .field("weight", &self.weight())
            .field("usage", &self.usage())
            .finish_non_exhaustive()
    }
}
