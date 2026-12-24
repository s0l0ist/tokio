//! Zero-cost no-op preemption stubs for the `current_thread` scheduler when
//! preemption is not enabled.

use super::{Context, Core, Handle, Notified};

use crate::loom::sync::Arc;
use crate::runtime::scheduler::Defer;
use crate::runtime::task::Schedule;
use crate::runtime::Config;
use crate::util::WakerRef;

cfg_taskdump! {
    use std::collections::VecDeque;
}
use std::future::Future;
use std::io;
use std::pin::Pin;
use std::time::Duration;

#[inline(always)]
pub(super) fn flush_deferred(_defer: &Defer) {}

pub(super) struct SharedPreempt;

pub(super) struct ParkGuard;

impl SharedPreempt {
    #[inline(always)]
    pub(super) fn new(_config: &Config) -> Self {
        Self
    }

    #[inline(always)]
    pub(super) fn start(&self, _handle: &Arc<Handle>) -> io::Result<()> {
        Ok(())
    }

    #[inline(always)]
    pub(super) fn unregister(&self) {}

    #[inline(always)]
    pub(super) fn park_guard(&self, _duration: Option<Duration>) -> ParkGuard {
        ParkGuard
    }

    #[inline(always)]
    pub(super) fn yield_now(&self, handle: &Arc<Handle>, task: Notified) {
        handle.schedule(task);
    }

    #[inline(always)]
    pub(super) fn try_schedule_sticky(
        &self,
        _handle: &Arc<Handle>,
        task: Notified,
    ) -> Result<(), Notified> {
        Err(task)
    }

    #[inline(always)]
    pub(super) const fn has_demoted(&self) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn close_and_drain_demoted(&self) {}

    cfg_taskdump! {
        #[inline(always)]
        pub(super) fn drain_demoted_into(&self, _dst: &mut VecDeque<Notified>) {}
    }
}

impl Context {
    #[inline(always)]
    #[allow(clippy::type_complexity)]
    pub(super) fn try_block_on_preempt<'ctx, 'w, 'fut: 'w, F: Future>(
        &'ctx self,
        core: Box<Core>,
        future: Pin<&'fut mut F>,
        _waker: &'w WakerRef<'ctx>,
    ) -> Result<(Box<Core>, Option<F::Output>), (Box<Core>, Pin<&'fut mut F>)> {
        Err((core, future))
    }
}
