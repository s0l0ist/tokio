//! Zero-cost no-op stubs for per-task fair-scheduling hooks when
//! `feature = "preempt-fair"` is not enabled.

use super::core::Header;
use super::Schedule;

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
