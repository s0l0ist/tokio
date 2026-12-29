use super::super::{Context, Core, Shared};

use preempt_sched::driver::{HandoffGuard, LostHandoffGuard};

#[cfg(any(feature = "preempt-fair", feature = "preempt-hard"))]
use std::cell::Cell;
use std::cell::RefCell;

/// Publishes whether this worker has pending local ready work on the active
/// preemption slot.
#[inline]
pub(in super::super) fn sync_local_work(has_local: bool) {
    preempt::slot::set_local_work(has_local);
}

/// Lifecycle of this worker thread's `Core` across `block_in_place` handoffs.
enum HandoffSlot {
    /// This worker owns its `Core` and shared per-worker preemption slots.
    Attached,
    /// `block_in_place` temporarily published `Core` for a replacement worker;
    /// `HandoffGuard` keeps preemption deferred, `Sysmon` and `Cluster`
    /// detached, and the worker's slot exempted until reclaimed or abandoned.
    HandedOff(HandoffGuard),
    /// `block_in_place` reclaimed `Core`; `PreemptRunner::finish_poll` must
    /// call `WorkerSched::resync_after_handoff` before resuming normal turns.
    Reclaimed,
    /// A replacement worker permanently claimed `Core`; `LostHandoffGuard`
    /// keeps this exiting thread deferred, slot-exempted, and detached in
    /// `Sysmon` and `Cluster` until `run_preempt` finishes unwinding.
    Lost(#[allow(dead_code)] LostHandoffGuard),
}

/// Thread-local preemption state stored inside `multi_thread::worker::Context`.
pub(in super::super) struct ContextPreempt {
    handoff: RefCell<HandoffSlot>,
    #[cfg(feature = "preempt-fair")]
    fair_worker_index: Cell<Option<usize>>,
    #[cfg(feature = "preempt-hard")]
    suspended_depth: Cell<usize>,
}

impl ContextPreempt {
    pub(in super::super) fn new() -> Self {
        Self {
            handoff: RefCell::new(HandoffSlot::Attached),
            #[cfg(feature = "preempt-fair")]
            fair_worker_index: Cell::new(None),
            #[cfg(feature = "preempt-hard")]
            suspended_depth: Cell::new(0),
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

    /// Begins a [`HandoffGuard`] (deferring hard preemption, detaching `Sysmon`
    /// and `Cluster`, exempting the slot, clearing `local_work`/`has_suspended`,
    /// and detaching any `FairWorker` floor) immediately before `block_in_place`
    /// publishes `Core` for a replacement thread sharing `worker_index`.
    pub(in super::super) fn before_core_handoff(&self, shared: &Shared, worker_index: usize) {
        let handoff = shared.preempt.begin_handoff(
            #[cfg(feature = "preempt-fair")]
            self.fair_worker_index.get(),
        );
        if let Some(handoff) = handoff {
            let prev = std::mem::replace(
                &mut *self.handoff.borrow_mut(),
                HandoffSlot::HandedOff(handoff),
            );
            drop(prev);
            #[cfg(feature = "preempt-hard")]
            shared.worker_metrics[worker_index].set_suspended_queue_depth(0);
            #[cfg(not(feature = "preempt-hard"))]
            let _ = worker_index;
        }
    }

    /// Restores local-work publication and `suspended_queue_depth` and releases
    /// [`HandoffGuard`] when `block_in_place` reclaims `Core` (while
    /// `block_in_place`'s outer `defer::scope` still protects `Reset::drop`).
    pub(in super::super) fn on_core_reclaimed(
        &self,
        core: &Core,
        shared: &Shared,
        worker_index: usize,
    ) {
        let handoff = {
            let mut slot = self.handoff.borrow_mut();
            match std::mem::replace(&mut *slot, HandoffSlot::Attached) {
                HandoffSlot::HandedOff(handoff) => {
                    *slot = HandoffSlot::Reclaimed;
                    Some(handoff)
                }
                other => {
                    *slot = other;
                    None
                }
            }
        };
        if let Some(handoff) = handoff {
            sync_local_work(core.has_tasks());
            #[cfg(feature = "preempt-hard")]
            shared.worker_metrics[worker_index]
                .set_suspended_queue_depth(self.suspended_depth.get());
            #[cfg(not(feature = "preempt-hard"))]
            let _ = (shared, worker_index);
            handoff.reclaim_detached();
        }
    }

    #[cfg(feature = "preempt-hard")]
    #[inline]
    pub(super) fn is_attached(&self) -> bool {
        matches!(
            *self.handoff.borrow(),
            HandoffSlot::Attached | HandoffSlot::Reclaimed
        )
    }

    #[inline]
    pub(super) fn take_reclaimed_handoff(&self) -> bool {
        let mut slot = self.handoff.borrow_mut();
        if matches!(*slot, HandoffSlot::Reclaimed) {
            *slot = HandoffSlot::Attached;
            true
        } else {
            false
        }
    }

    pub(in super::super) fn on_core_lost(&self) {
        let mut slot = self.handoff.borrow_mut();
        if let HandoffSlot::HandedOff(handoff) =
            std::mem::replace(&mut *slot, HandoffSlot::Attached)
        {
            *slot = HandoffSlot::Lost(handoff.abandon());
        }
    }

    pub(super) fn reset_handoff(&self) {
        let prev = std::mem::replace(&mut *self.handoff.borrow_mut(), HandoffSlot::Attached);
        drop(prev);
        #[cfg(feature = "preempt-fair")]
        self.fair_worker_index.set(None);
        #[cfg(feature = "preempt-hard")]
        self.suspended_depth.set(0);
    }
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
