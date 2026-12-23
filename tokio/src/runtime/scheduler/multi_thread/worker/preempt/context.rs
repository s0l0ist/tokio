use super::super::{with_current, Context, Shared};
use super::SharedPreempt;

use crate::loom::preempt::defer::DeferGuard;
use crate::loom::preempt::slot::CurrentExemptGuard;
use crate::runtime::preempt::OwnedActivityParkGuard;

use std::cell::Cell;

/// Thread-local preemption state stored inside `multi_thread::worker::Context`.
pub(in super::super) struct ContextPreempt {
    /// Whether this worker thread has already parked its preemption `Activity`
    /// inside an enclosing `block_in_place` call.
    parked: Cell<bool>,
    /// Held once `block_in_place` loses `Core` to a replacement thread so the
    /// remainder of the current poll on this exiting worker thread neither
    /// hard-suspends nor triggers redundant preemption.
    core_lost: Cell<Option<(CurrentExemptGuard, DeferGuard)>>,
    /// Set right before `block_in_place` publishes `Core` to a replacement
    /// worker so this thread avoids overwriting the replacement's shared
    /// per-worker fair/suspended slots on exit, and re-syncs if it reclaims
    /// `Core`.
    core_handed_off: Cell<bool>,
    /// Set by `SharedPreempt::try_schedule_demoted` when the task currently
    /// polled on this worker yields into the demoted queue.
    demoted_this_poll: Cell<bool>,
    /// Suppresses `Context::after_park`'s deferred-waker flush during a
    /// preemption-triggered zero-timeout maintenance poll.
    skip_defer_wake: Cell<bool>,
}

impl ContextPreempt {
    pub(in super::super) fn new() -> Self {
        Self {
            parked: Cell::new(false),
            core_lost: Cell::new(None),
            core_handed_off: Cell::new(false),
            demoted_this_poll: Cell::new(false),
            skip_defer_wake: Cell::new(false),
        }
    }

    pub(super) fn without_defer_wake<R>(&self, f: impl FnOnce() -> R) -> R {
        struct Reset<'a>(&'a Cell<bool>, bool);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        let prev = self.skip_defer_wake.replace(true);
        let _reset = Reset(&self.skip_defer_wake, prev);
        f()
    }

    #[inline]
    pub(super) fn mark_demoted(&self) {
        self.demoted_this_poll.set(true);
    }

    #[inline]
    pub(super) fn take_demoted(&self) -> bool {
        self.demoted_this_poll.replace(false)
    }

    /// Detaches this worker thread's shared per-worker preemption state
    /// (`FairRunGuard` running floor, `worker_min_vruntime`, and
    /// `suspended_queue_depth`) immediately before `block_in_place` publishes
    /// `Core` for a replacement thread sharing `worker_index`.
    pub(in super::super) fn before_core_handoff(&self, shared: &Shared, worker_index: usize) {
        if shared.preempt.is_enabled() {
            self.core_handed_off.set(true);
            crate::runtime::context::clear_preempt_hint(crate::runtime::preempt::HINT_LIFO);
            shared.preempt.detach_worker(worker_index);
            #[cfg(feature = "preempt-hard")]
            shared.worker_metrics[worker_index].set_suspended_queue_depth(0);
        }
    }

    #[inline]
    pub(super) fn core_handed_off(&self) -> bool {
        self.core_handed_off.get()
    }

    #[inline]
    pub(super) fn take_core_handed_off(&self) -> bool {
        self.core_handed_off.replace(false)
    }

    pub(in super::super) fn on_core_lost(&self, shared: &SharedPreempt) {
        if shared.is_enabled() {
            self.core_lost.set(Some((
                crate::loom::preempt::slot::exempt_guard(),
                crate::loom::preempt::defer::guard(),
            )));
        }
    }

    pub(super) fn clear_core_lost(&self) {
        self.core_lost.set(None);
        self.core_handed_off.set(false);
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

/// Defers hard preemption, exempts the worker slot, and (once [`park`](Self::park)
/// is called) marks worker `Activity` parked across `block_in_place` and its
/// `Reset` core-reclaim sequence.
pub(in super::super) struct BlockInPlaceGuard {
    // Field drop order: unpark activity -> release exempt -> release defer.
    park: Option<BlockInPlacePark>,
    _exempt: CurrentExemptGuard,
    _defer: DeferGuard,
}

impl BlockInPlaceGuard {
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

#[inline]
pub(in super::super) fn block_in_place_guard() -> BlockInPlaceGuard {
    let _defer = crate::loom::preempt::defer::guard();
    let _exempt = crate::loom::preempt::slot::exempt_guard();
    BlockInPlaceGuard {
        park: None,
        _exempt,
        _defer,
    }
}

impl Context {
    pub(in super::super) fn after_park(&self) {
        if !self.preempt.skip_defer_wake.get() {
            self.wake_deferred_after_park();
        }
    }

    pub(super) fn wake_deferred_after_park(&self) {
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
