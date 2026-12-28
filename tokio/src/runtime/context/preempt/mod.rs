use super::CONTEXT;

use std::cell::Cell;

mod hard;
#[cfg_attr(not(feature = "preempt-fair"), allow(unused_imports))]
pub(crate) use self::hard::replace_poll_hard_suspended;

cfg_preempt_hard! {
    pub(crate) use self::hard::{
        has_outer_tls, restore_task_tls, save_and_reset_task_tls, SavedTokioTaskTls,
    };
}

cfg_preempt_fair! {
    mod fair;
    pub(in crate::runtime) use self::fair::{
        current_task_group, has_current_task_group, set_current_task_group,
    };
}

/// Worker-scoped preemption TLS embedded in `context::Context` (not saved or
/// restored across hard-preempted tasks on the same worker).
pub(super) struct PreemptTls {
    demoted_this_poll: Cell<bool>,
    #[cfg(feature = "preempt-fair")]
    unconstrained_pending: Cell<bool>,
}

impl PreemptTls {
    pub(super) const fn new() -> Self {
        Self {
            demoted_this_poll: Cell::new(false),
            #[cfg(feature = "preempt-fair")]
            unconstrained_pending: Cell::new(false),
        }
    }

    #[cfg(feature = "preempt-hard")]
    #[inline(always)]
    pub(super) fn is_active(&self) -> bool {
        preempt::slot::with_current(|slot| slot.is_some())
    }
}

/// RAII scope tracking whether the currently polling task yielded into a
/// demoted queue during this poll slice. Restores any outer poll's state on
/// exit or unwind (e.g. nested `block_in_place` + `block_on`).
pub(crate) struct DemotionScope {
    prev: Option<bool>,
}

impl DemotionScope {
    #[inline]
    pub(crate) fn enter() -> Self {
        let prev = CONTEXT
            .try_with(|ctx| ctx.preempt.demoted_this_poll.replace(false))
            .unwrap_or(false);
        Self { prev: Some(prev) }
    }

    #[inline]
    pub(crate) fn finish(mut self) -> bool {
        let prev = self.prev.take().unwrap_or(false);
        let demoted = CONTEXT
            .try_with(|ctx| ctx.preempt.demoted_this_poll.replace(prev))
            .unwrap_or(false);
        demoted
    }
}

impl Drop for DemotionScope {
    fn drop(&mut self) {
        if let Some(prev) = self.prev.take() {
            let _ = CONTEXT.try_with(|ctx| ctx.preempt.demoted_this_poll.set(prev));
        }
    }
}

/// Records that the task currently polling on this thread yielded into a
/// demoted queue.
#[inline]
pub(crate) fn mark_poll_demoted() {
    let _ = CONTEXT.try_with(|ctx| ctx.preempt.demoted_this_poll.set(true));
}

/// Returns `true` if the task currently polling on this thread yielded into a
/// demoted queue within the active [`DemotionScope`].
#[inline]
pub(crate) fn is_poll_demoted() -> bool {
    CONTEXT
        .try_with(|ctx| ctx.preempt.demoted_this_poll.get())
        .unwrap_or(false)
}

#[cfg(feature = "preempt-fair")]
#[inline]
pub(crate) fn replace_poll_unconstrained_pending(val: bool) -> bool {
    CONTEXT
        .try_with(|ctx| ctx.preempt.unconstrained_pending.replace(val))
        .unwrap_or(false)
}

#[cfg(feature = "preempt-fair")]
#[inline]
pub(crate) fn set_poll_unconstrained_pending(val: bool) {
    let _ = CONTEXT.try_with(|ctx| ctx.preempt.unconstrained_pending.set(val));
}
