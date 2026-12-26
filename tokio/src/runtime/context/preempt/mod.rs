use super::{EnterRuntime, CONTEXT};

use crate::loom::thread::AccessError;
use crate::runtime::preempt::ActiveGate;
use crate::task::coop;

use std::cell::Cell;
use std::ptr::NonNull;

mod hard;
pub(crate) use self::hard::defer_outer_tls;
#[cfg_attr(not(feature = "preempt-fair"), allow(unused_imports))]
pub(crate) use self::hard::replace_poll_hard_suspended;

cfg_preempt_hard! {
    pub(crate) use self::hard::{restore_task_tls, save_and_reset_task_tls, SavedTokioTaskTls};
}

cfg_preempt_fair! {
    mod fair;
    pub(in crate::runtime) use self::fair::{
        current_task_group, has_current_task_group, set_current_task_group,
    };
}

struct ActivePreempt<'a> {
    slot: &'a preempt::slot::Slot,
    gate: Option<&'a ActiveGate>,
}

/// Worker-scoped preemption TLS embedded in `context::Context` (not saved or
/// restored across hard-preempted tasks on the same worker).
pub(super) struct PreemptTls {
    active: Cell<Option<NonNull<ActivePreempt<'static>>>>,
    demoted_this_poll: Cell<bool>,
}

impl PreemptTls {
    pub(super) const fn new() -> Self {
        Self {
            active: Cell::new(None),
            demoted_this_poll: Cell::new(false),
        }
    }

    #[cfg(feature = "preempt-hard")]
    #[inline(always)]
    pub(super) fn is_active(&self) -> bool {
        self.active.get().is_some()
    }

    #[inline(always)]
    fn active(&self) -> Option<&ActivePreempt<'_>> {
        // SAFETY: `with_active_preempt` keeps `ActivePreempt` (and the `Slot`
        // and `ActiveGate` references it holds) live on this OS thread for the
        // entire closure and restores `active` via an RAII guard on exit or
        // unwind. Returning `&ActivePreempt<'_>` binds the inner lifetime to
        // `&self` so no `'static` reference can escape.
        self.active.get().map(|ptr| unsafe { ptr.as_ref() })
    }
}

#[inline(always)]
pub(crate) fn budget_and_preempt<R>(
    f: impl FnOnce(&Cell<coop::Budget>, Option<&preempt::slot::Slot>, Option<&ActiveGate>, bool) -> R,
) -> Result<R, AccessError> {
    CONTEXT.try_with(|ctx| {
        let (slot, gate) = match ctx.preempt.active() {
            Some(active) => (Some(active.slot), active.gate),
            None => (None, None),
        };
        let in_runtime = matches!(ctx.runtime.get(), EnterRuntime::Entered { .. });
        f(&ctx.poll.budget, slot, gate, in_runtime)
    })
}

/// Records one completed unit of cooperative progress on the worker's active
/// runtime `Gate` (if configured and not exempt).
///
/// Fast-exits in a single TLS load when no runtime `Gate` is active.
#[inline(always)]
pub(crate) fn on_preempt_progress() {
    let _ = CONTEXT.try_with(|ctx| {
        let Some(active) = ctx.preempt.active() else {
            return;
        };
        let Some(gate) = active.gate else {
            return;
        };
        if !active.slot.is_exempt() {
            gate.on_progress();
        }
    });
}

/// Sets `bits` in the current worker thread's preemption `Slot::hint` word, if
/// a preemption slot is active on this thread.
#[inline(always)]
pub(crate) fn set_preempt_hint(bits: u32) {
    let _ = CONTEXT.try_with(|ctx| {
        if let Some(active) = ctx.preempt.active() {
            active.slot.set_hint_bits(bits);
        }
    });
}

/// Clears `bits` in the current worker thread's preemption `Slot::hint` word,
/// if a preemption slot is active on this thread.
#[inline(always)]
pub(crate) fn clear_preempt_hint(bits: u32) {
    let _ = CONTEXT.try_with(|ctx| {
        if let Some(active) = ctx.preempt.active() {
            active.slot.clear_hint_bits(bits);
        }
    });
}

/// RAII scope tracking whether the currently polling task yielded into a
/// demoted queue during this poll slice. Restores any outer poll's state on
/// exit or unwind (e.g. nested `block_in_place` + `block_on`).
pub(crate) struct DemotionScope {
    prev: bool,
}

impl DemotionScope {
    #[inline]
    pub(crate) fn enter() -> Self {
        let prev = CONTEXT
            .try_with(|ctx| ctx.preempt.demoted_this_poll.replace(false))
            .unwrap_or(false);
        Self { prev }
    }

    #[inline]
    pub(crate) fn finish(self) -> bool {
        let demoted = CONTEXT
            .try_with(|ctx| ctx.preempt.demoted_this_poll.replace(self.prev))
            .unwrap_or(false);
        std::mem::forget(self);
        demoted
    }
}

impl Drop for DemotionScope {
    fn drop(&mut self) {
        let _ = CONTEXT.try_with(|ctx| ctx.preempt.demoted_this_poll.set(self.prev));
    }
}

/// Records that the task currently polling on this thread yielded into a
/// demoted queue.
#[inline]
pub(crate) fn mark_poll_demoted() {
    let _ = CONTEXT.try_with(|ctx| ctx.preempt.demoted_this_poll.set(true));
}

#[inline(always)]
pub(crate) fn with_active_preempt<R>(
    slot: &preempt::slot::Slot,
    gate: Option<&ActiveGate>,
    f: impl FnOnce() -> R,
) -> R {
    struct RestorePreempt(Option<NonNull<ActivePreempt<'static>>>);

    impl Drop for RestorePreempt {
        fn drop(&mut self) {
            let _ = CONTEXT.try_with(|ctx| {
                ctx.preempt.active.set(self.0);
            });
        }
    }

    let active = ActivePreempt { slot, gate };
    let ptr = NonNull::from(&active).cast::<ActivePreempt<'static>>();
    let prev = CONTEXT
        .try_with(|ctx| ctx.preempt.active.replace(Some(ptr)))
        .ok();
    let _restore = prev.map(RestorePreempt);
    f()
}
