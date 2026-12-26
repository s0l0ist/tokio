use super::super::Handle;

use crate::runtime::preempt::{LocalDemoted, SuspendedEntryGroup, SuspendedTask};
use crate::runtime::scheduler::Defer;
use crate::runtime::task::fair::GroupHandle;

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::Ordering::Acquire;
use std::task::Poll::{Pending, Ready};

/// Flushes any deferred wakers left behind when `CoreGuard` drops (e.g. if
/// `block_on` unwound mid-poll or while draining hard-suspended tasks) so tasks
/// are never stranded without a wakeup.
pub(in super::super) fn flush_deferred(defer: &Defer) {
    if !defer.is_empty() {
        if std::thread::panicking() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                defer.wake();
            }));
        } else {
            defer.wake();
        }
    }
}

pub(super) enum SuspendedEntry<'ctx, 'w, 'fut, F: Future> {
    Root(SuspendedTask<'w, (Pin<&'fut mut F>, std::task::Poll<F::Output>)>),
    Task {
        task: SuspendedTask<'ctx, ()>,
        group: GroupHandle,
    },
}

impl<F: Future> SuspendedEntryGroup for SuspendedEntry<'_, '_, '_, F> {
    #[inline]
    fn group(&self) -> Option<&GroupHandle> {
        match self {
            Self::Task { group, .. } => Some(group),
            Self::Root(_) => None,
        }
    }
}

/// Linear token holding `current_thread::block_on`'s demoted root future once
/// claimed for a preempted turn.
pub(super) struct DemotedRoot<'fut, F>(Pin<&'fut mut F>);

impl<'fut, F> DemotedRoot<'fut, F> {
    #[inline]
    pub(super) fn into_pin(self) -> Pin<&'fut mut F> {
        self.0
    }
}

enum RootState<'fut, F> {
    Ready(Pin<&'fut mut F>),
    Demoted(Pin<&'fut mut F>),
    Suspended,
    InFlight,
}

impl<'fut, F: Future> RootState<'fut, F> {
    #[inline]
    fn is_ready(&self) -> bool {
        matches!(self, Self::Ready(_))
    }

    #[inline]
    fn is_demoted(&self) -> bool {
        matches!(self, Self::Demoted(_))
    }

    fn take_for_poll(&mut self) -> Pin<&'fut mut F> {
        match std::mem::replace(self, Self::InFlight) {
            Self::Ready(fut) | Self::Demoted(fut) => fut,
            Self::Suspended | Self::InFlight => unreachable!("root future not pollable"),
        }
    }

    fn promote(&mut self) {
        if let Self::Demoted(fut) = std::mem::replace(self, Self::InFlight) {
            *self = Self::Ready(fut);
        }
    }
}

/// Encapsulates `current_thread::block_on`'s root-future lifecycle and
/// `prefer_spawned` anti-starvation toggle, implementing [`LocalDemoted`] so
/// [`PreemptTurn`](crate::runtime::preempt::PreemptTurn) arbitrates fairly
/// between the demoted root future and shared demoted tasks.
pub(super) struct RootSlot<'ctx, 'fut, F> {
    state: RootState<'fut, F>,
    handle: &'ctx Handle,
    /// Ensures spawned tasks cannot starve behind a self-yielding root future
    /// when a strict demotion controller yields to preempted work after 1
    /// ready poll.
    prefer_spawned: bool,
}

impl<'ctx, 'fut, F: Future> RootSlot<'ctx, 'fut, F> {
    pub(super) fn new(handle: &'ctx Handle, future: Pin<&'fut mut F>) -> Self {
        Self {
            state: RootState::Ready(future),
            handle,
            prefer_spawned: false,
        }
    }

    #[inline]
    pub(super) fn can_poll_ready(&self, has_spawned: bool) -> bool {
        self.state.is_ready() && !(self.prefer_spawned && has_spawned)
    }

    #[inline]
    pub(super) fn clear_prefer_spawned(&mut self) {
        self.prefer_spawned = false;
    }

    pub(super) fn take_ready(&mut self, has_preempted: bool) -> Pin<&'fut mut F> {
        if has_preempted {
            self.prefer_spawned = true;
        }
        self.state.take_for_poll()
    }

    pub(super) fn on_suspended(&mut self) {
        debug_assert!(matches!(self.state, RootState::InFlight));
        self.state = RootState::Suspended;
    }

    pub(super) fn on_popped_suspended(&mut self) {
        debug_assert!(matches!(self.state, RootState::Suspended));
        self.state = RootState::InFlight;
    }

    /// Transitions root state after a completed poll and returns
    /// `(maybe_output, root_was_demoted)`.
    pub(super) fn complete(
        &mut self,
        fut: Pin<&'fut mut F>,
        res: std::task::Poll<F::Output>,
        soft_signaled: bool,
    ) -> (Option<F::Output>, bool) {
        match res {
            Ready(v) => (Some(v), false),
            Pending => {
                let demoted = soft_signaled && self.handle.shared.woken.load(Acquire);
                self.state = if demoted {
                    RootState::Demoted(fut)
                } else {
                    RootState::Ready(fut)
                };
                (None, demoted)
            }
        }
    }
}

impl<'fut, F: Future> LocalDemoted for RootSlot<'_, 'fut, F> {
    type Item = DemotedRoot<'fut, F>;

    #[inline]
    fn is_demoted(&self) -> bool {
        self.state.is_demoted()
    }

    #[inline]
    fn prefer_shared(&self) -> bool {
        self.prefer_spawned
    }

    fn try_take(&mut self) -> Option<Self::Item> {
        if !self.state.is_demoted() {
            return None;
        }
        if self.handle.reset_woken() {
            self.prefer_spawned = true;
            Some(DemotedRoot(self.state.take_for_poll()))
        } else {
            self.state.promote();
            None
        }
    }
}
