use super::CONTEXT;

use std::cell::Cell;

cfg_preempt_hard! {
    mod hard;
    pub(crate) use self::hard::{
        has_outer_tls, on_suspend_task_tls, restore_task_tls, save_and_reset_task_tls,
        SavedTokioTaskTls,
    };
}

cfg_preempt_fair! {
    mod fair;
    pub(crate) use self::fair::{set_poll_unconstrained_pending, FairPollTls};
    #[cfg(all(test, feature = "preempt-hard"))]
    pub(crate) use self::fair::replace_fair_poll_tls;
    pub(in crate::runtime) use self::fair::{
        current_task_group, enter_task_poll, exit_task_poll, inherited_task_group,
        without_task_group,
    };
}

/// Worker-scoped preemption TLS embedded in `context::Context` (not saved or
/// restored across hard-preempted tasks on the same worker).
pub(super) struct PreemptTls {
    demoted_this_poll: Cell<bool>,
}

impl PreemptTls {
    pub(super) const fn new() -> Self {
        Self {
            demoted_this_poll: Cell::new(false),
        }
    }
}

#[cfg(feature = "preempt-hard")]
#[inline(always)]
pub(super) fn is_worker_active() -> bool {
    preempt::slot::with_current(|slot| slot.is_some())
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
}

impl Drop for DemotionScope {
    #[inline]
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

/// Returns `true` if the task currently polling on this thread yielded into a
/// demoted queue within the active [`DemotionScope`].
#[inline]
pub(crate) fn is_poll_demoted() -> bool {
    CONTEXT
        .try_with(|ctx| ctx.preempt.demoted_this_poll.get())
        .unwrap_or(false)
}
