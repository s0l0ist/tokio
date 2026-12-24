//! Zero-cost no-op preemption stubs for the `multi_thread` worker scheduler
//! when preemption is not enabled.

use super::{Context, Core, Handle, Launch, Notified, Shared};

use crate::loom::sync::Arc;
use crate::runtime::{self, Config};
cfg_taskdump! {
    use crate::runtime::scheduler::inject::InjectQueue;
}

use std::io;
use std::time::Duration;

#[repr(transparent)]
pub(super) struct LifoSlot(Option<Notified>);

impl LifoSlot {
    #[inline(always)]
    pub(super) fn new() -> Self {
        Self(None)
    }

    #[inline(always)]
    pub(super) fn take(&mut self) -> Option<Notified> {
        self.0.take()
    }

    #[inline(always)]
    pub(super) fn replace(&mut self, task: Notified) -> Option<Notified> {
        self.0.replace(task)
    }

    #[inline(always)]
    pub(super) fn is_some(&self) -> bool {
        self.0.is_some()
    }
}

pub(in super::super) struct SharedPreempt;

pub(super) struct ParkGuard;

impl SharedPreempt {
    #[inline(always)]
    pub(super) fn new(_size: usize, _config: &Config) -> Self {
        Self
    }

    #[inline(always)]
    pub(super) fn start(&self, _handle: &Arc<Handle>, _size: usize) -> io::Result<()> {
        Ok(())
    }

    #[inline(always)]
    pub(super) fn park_guard(&self, _duration: Option<Duration>) -> ParkGuard {
        ParkGuard
    }

    #[inline(always)]
    pub(super) fn try_schedule_demoted(
        &self,
        task: Notified,
        _is_yield: bool,
    ) -> Result<(), Notified> {
        Err(task)
    }

    #[inline(always)]
    pub(super) fn try_demote_sticky(&self, task: Notified) -> Result<(), Notified> {
        Err(task)
    }

    #[inline(always)]
    pub(super) const fn has_demoted(&self) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn close_demoted(&self) {}

    #[inline(always)]
    pub(super) fn drain_demoted(&self) {}

    cfg_taskdump! {
        #[inline(always)]
        pub(super) fn drain_demoted_into(&self, _dst: &InjectQueue<Arc<Handle>>) {}
    }
}

pub(super) struct ContextPreempt;

impl ContextPreempt {
    #[inline(always)]
    pub(super) fn new() -> Self {
        Self
    }

    #[inline(always)]
    pub(super) fn before_core_handoff(&self, _shared: &Shared, _worker_index: usize) {}

    #[inline(always)]
    pub(super) fn on_core_lost(&self, _shared: &SharedPreempt) {}
}

pub(super) struct BlockInPlaceGuard;

impl BlockInPlaceGuard {
    #[inline(always)]
    pub(super) fn park(&mut self) {}
}

#[inline(always)]
pub(super) fn block_in_place_guard() -> BlockInPlaceGuard {
    BlockInPlaceGuard
}

impl Launch {
    #[inline(always)]
    pub(super) fn try_launch_preempt(self, _rt: &runtime::Handle) -> Result<io::Result<()>, Self> {
        Err(self)
    }
}

impl Handle {
    #[inline(always)]
    pub(crate) fn unregister_preempt(&self) {}
}

impl Context {
    #[inline(always)]
    pub(super) fn after_park(&self) {
        self.defer.wake();
    }

    #[inline(always)]
    pub(super) fn try_run_preempt(&self, core: Box<Core>) -> Option<Box<Core>> {
        Some(core)
    }
}
