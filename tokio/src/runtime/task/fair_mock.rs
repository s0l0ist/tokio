//! Zero-cost no-op stubs for per-task fair-scheduling hooks when
//! `feature = "preempt-fair"` is not enabled.

use super::core::Header;
use super::Schedule;

#[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
use std::ptr::NonNull;

pub(super) struct HeaderFair;

impl HeaderFair {
    #[inline(always)]
    pub(super) fn new() -> Self {
        Self
    }
}

#[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
#[derive(Clone, Default)]
pub(in super::super) struct GroupHandle;

#[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
impl GroupHandle {
    #[inline(always)]
    fn from_header(_header: &Header) -> Self {
        Self
    }
}

#[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
#[derive(Clone, Copy)]
pub(in super::super) struct LiveHeader;

#[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
impl LiveHeader {
    #[inline(always)]
    pub(in super::super) const fn none() -> Self {
        Self
    }

    #[inline(always)]
    const fn some(_ptr: NonNull<Header>) -> Self {
        Self
    }

    #[inline(always)]
    pub(in super::super) unsafe fn mark_cpu_bound(self) {}
}

pub(super) struct MlfqStart;

pub(super) struct PollGuard;

impl PollGuard {
    #[inline(always)]
    pub(super) fn enter(_header: &Header) -> Self {
        Self
    }

    #[inline(always)]
    pub(super) fn exit_poll(self) -> MlfqStart {
        MlfqStart
    }
}

#[inline(always)]
pub(super) fn on_pending<S: Schedule>(_header: &Header, _scheduler: &S, _start: MlfqStart) {}

#[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
impl<S> super::LocalNotified<S> {
    #[inline(always)]
    pub(in super::super) fn fair_poll_meta(&self) -> (LiveHeader, GroupHandle) {
        (
            LiveHeader::some(self.task.raw.header_ptr()),
            GroupHandle::from_header(self.task.header()),
        )
    }
}
