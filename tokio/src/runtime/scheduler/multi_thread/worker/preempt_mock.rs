//! Zero-sized no-op stubs matching [`super::preempt`] when the experimental
//! `preempt` feature is compiled out.

use std::io;
use std::time::Duration;

use super::{Handle, Notified, Worker};
use crate::loom::sync::Arc;
use crate::runtime::task::PreemptTaskMeta;

/// Zero-sized placeholder for [`super::preempt::PreemptPool`].
#[derive(Debug)]
pub(crate) struct PreemptPool;

impl PreemptPool {
    #[inline]
    pub(crate) fn none() -> Self {
        Self
    }

    #[inline]
    pub(crate) fn shutdown_timeout(&mut self, duration: Duration) -> Duration {
        duration
    }
}

/// Zero-sized placeholder for [`super::preempt::PreemptSlot`].
pub(crate) struct PreemptSlot;

impl PreemptSlot {
    #[inline]
    pub(super) fn new(_config: crate::runtime::builder::PreemptConfigSlot) -> Self {
        Self
    }

    #[inline]
    pub(super) fn is_enabled(&self) -> bool {
        false
    }

    #[inline]
    pub(super) fn launch(
        &self,
        _workers: Vec<Arc<Worker>>,
        _handle: &Arc<Handle>,
    ) -> io::Result<PreemptPool> {
        Ok(PreemptPool)
    }

    #[inline]
    pub(super) fn try_schedule(&self, _handle: &Handle, task: Notified) -> Result<(), Notified> {
        Err(task)
    }

    #[inline]
    pub(super) fn close_fair(&self) {}

    #[inline]
    pub(super) fn drain_fair(&self) {}

    #[inline]
    pub(super) fn has_fair_work(&self) -> bool {
        false
    }

    #[inline]
    pub(super) fn fair_queue_depth(&self) -> usize {
        0
    }

    #[inline]
    pub(crate) fn new_task_meta(&self) -> PreemptTaskMeta {
        PreemptTaskMeta::new()
    }

    #[inline]
    pub(crate) fn record_poll_end(&self, _meta: &PreemptTaskMeta) {}

    cfg_taskdump! {
        #[inline]
        pub(super) fn drain_fair_ready(&self, _out: &mut Vec<Notified>) {}
    }
}

#[inline]
pub(crate) fn current_worker_index() -> Option<usize> {
    None
}

#[inline]
pub(super) fn is_active_worker() -> bool {
    false
}

#[inline]
pub(super) fn block_in_place<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    f()
}

const _: () = {
    assert!(size_of::<PreemptPool>() == 0);
    assert!(size_of::<PreemptSlot>() == 0);
};
