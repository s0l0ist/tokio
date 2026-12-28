use super::super::{with_current, Context, Core, Shared};
use super::SharedPreempt;

use crate::loom::preempt::defer::{self, DeferGuard};
use crate::runtime::preempt::OwnedActivityParkGuard;

use std::cell::{Cell, RefCell};

/// Publishes whether this worker has pending local ready work on the active
/// preemption slot.
#[inline]
pub(in super::super) fn sync_local_work(has_local: bool) {
    preempt::slot::set_local_work(has_local);
}

/// Lifecycle of this worker thread's `Core` across `block_in_place` handoffs.
#[derive(Copy, Clone, Eq, PartialEq)]
enum HandoffState {
    /// This worker owns its `Core` and shared per-worker preemption slots.
    Attached,
    /// `block_in_place` temporarily published `Core` for a replacement worker;
    /// if reclaimed, shared slots must be re-synced before resuming normal work.
    HandedOff,
    /// A replacement worker permanently claimed `Core`; keep this exiting
    /// thread hard-deferred until `run_preempt` finishes unwinding.
    Lost,
}

/// Thread-local preemption state stored inside `multi_thread::worker::Context`.
pub(in super::super) struct ContextPreempt {
    /// Whether this worker thread has already parked its preemption `Activity`
    /// inside an enclosing `block_in_place` call.
    parked: Cell<bool>,
    handoff: Cell<HandoffState>,
    #[cfg(feature = "preempt-fair")]
    fair_worker_index: Cell<Option<usize>>,
    #[cfg(feature = "preempt-hard")]
    suspended_depth: Cell<usize>,
    lost_defer: RefCell<Option<DeferGuard>>,
}

impl ContextPreempt {
    pub(in super::super) fn new() -> Self {
        Self {
            parked: Cell::new(false),
            handoff: Cell::new(HandoffState::Attached),
            #[cfg(feature = "preempt-fair")]
            fair_worker_index: Cell::new(None),
            #[cfg(feature = "preempt-hard")]
            suspended_depth: Cell::new(0),
            lost_defer: RefCell::new(None),
        }
    }

    #[cfg(feature = "preempt-fair")]
    #[inline]
    pub(super) fn set_fair_worker_index(&self, idx: Option<usize>) {
        self.fair_worker_index.set(idx);
    }

    #[cfg(feature = "preempt-hard")]
    #[inline]
    pub(super) fn set_suspended_depth(&self, depth: usize) {
        self.suspended_depth.set(depth);
    }

    /// Detaches this worker thread's shared per-worker preemption state
    /// (`FairWorker` running/suspended floor and `suspended_queue_depth`)
    /// immediately before `block_in_place` publishes `Core` for a replacement
    /// thread sharing `worker_index`.
    pub(in super::super) fn before_core_handoff(&self, shared: &Shared, worker_index: usize) {
        if shared.preempt.is_enabled() {
            self.handoff.set(HandoffState::HandedOff);
            sync_local_work(false);
            #[cfg(feature = "preempt-fair")]
            if let Some(fair_idx) = self.fair_worker_index.get() {
                shared.preempt.detach_worker(fair_idx);
            }
            #[cfg(feature = "preempt-hard")]
            shared.worker_metrics[worker_index].set_suspended_queue_depth(0);
            #[cfg(not(feature = "preempt-hard"))]
            let _ = worker_index;
        }
    }

    /// Immediately restores local-work publication and `suspended_queue_depth`
    /// when `block_in_place` reclaims `Core`, while `block_in_place_scope`
    /// still holds preemption deferred.
    pub(in super::super) fn on_core_reclaimed(
        &self,
        core: &Core,
        shared: &Shared,
        worker_index: usize,
    ) {
        if shared.preempt.is_enabled() && self.handoff.get() == HandoffState::HandedOff {
            sync_local_work(core.has_tasks());
            #[cfg(feature = "preempt-hard")]
            shared.worker_metrics[worker_index]
                .set_suspended_queue_depth(self.suspended_depth.get());
            #[cfg(not(feature = "preempt-hard"))]
            let _ = worker_index;
        }
    }

    #[cfg(feature = "preempt-hard")]
    #[inline]
    pub(super) fn is_attached(&self) -> bool {
        self.handoff.get() == HandoffState::Attached
    }

    #[inline]
    pub(super) fn take_reclaimed_handoff(&self) -> bool {
        if self.handoff.get() == HandoffState::HandedOff {
            self.handoff.set(HandoffState::Attached);
            true
        } else {
            false
        }
    }

    pub(in super::super) fn on_core_lost(&self, shared: &SharedPreempt) {
        if shared.is_enabled() {
            self.handoff.set(HandoffState::Lost);
            *self.lost_defer.borrow_mut() = Some(defer::guard());
        }
    }

    pub(super) fn reset_handoff(&self) {
        self.handoff.set(HandoffState::Attached);
        #[cfg(feature = "preempt-fair")]
        self.fair_worker_index.set(None);
        #[cfg(feature = "preempt-hard")]
        self.suspended_depth.set(0);
        *self.lost_defer.borrow_mut() = None;
    }

    fn try_mark_parked(&self, shared: &SharedPreempt) -> bool {
        shared.is_enabled() && !self.parked.replace(true)
    }

    fn clear_parked(&self) {
        self.parked.set(false);
    }
}

struct BlockInPlacePark {
    // Drop the owned `Activity` park guard before clearing `ContextPreempt::parked`.
    _activity: Option<OwnedActivityParkGuard>,
}

impl Drop for BlockInPlacePark {
    fn drop(&mut self) {
        with_current(|maybe_cx| {
            if let Some(cx) = maybe_cx {
                cx.preempt.clear_parked();
            }
        });
    }
}

/// Handle passed into [`block_in_place_scope`] allowing the caller to mark
/// `Sysmon` worker activity parked once runtime entry is confirmed.
pub(in super::super) struct BlockInPlaceParkState {
    park: Option<BlockInPlacePark>,
}

impl BlockInPlaceParkState {
    /// Parks the calling worker thread's preemption `Activity` (if preemption
    /// is enabled and not already parked by an enclosing `block_in_place`).
    pub(in super::super) fn park(&mut self) {
        let activity = with_current(|maybe_cx| match maybe_cx {
            Some(cx) if cx.preempt.try_mark_parked(&cx.worker.handle.shared.preempt) => {
                Some(cx.worker.handle.shared.preempt.owned_park_guard())
            }
            _ => None,
        });
        if let Some(guard) = activity {
            self.park = Some(BlockInPlacePark { _activity: guard });
        }
    }
}

/// Runs `f` with hard preemption deferred and the active worker slot exempted,
/// enforcing canonical exit order (`unpark activity` -> `release exempt` ->
/// `release defer`).
#[inline]
pub(in super::super) fn block_in_place_scope<R>(
    f: impl FnOnce(&mut BlockInPlaceParkState) -> R,
) -> R {
    crate::loom::preempt::exempt_and_defer(|| {
        let mut state = BlockInPlaceParkState { park: None };
        f(&mut state)
    })
}

impl Context {
    pub(in super::super) fn wake_deferred_after_park(&self) {
        struct RestoreLifo<'a>(&'a Context, Option<bool>);
        impl Drop for RestoreLifo<'_> {
            fn drop(&mut self) {
                if let Some(prev) = self.1 {
                    if let Some(c) = self.0.core.borrow_mut().as_mut() {
                        c.lifo_enabled = prev;
                    }
                }
            }
        }

        let prev_lifo = if self.worker.handle.shared.preempt.is_enabled() {
            self.core.borrow_mut().as_mut().and_then(|c| {
                c.has_tasks()
                    .then(|| std::mem::replace(&mut c.lifo_enabled, false))
            })
        } else {
            None
        };
        let _restore_lifo = RestoreLifo(self, prev_lifo);
        self.defer.wake();
    }
}
