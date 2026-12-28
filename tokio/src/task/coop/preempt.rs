use super::{inc_budget_forced_yield_count, register_waker, Budget, RestoreOnPending};
use crate::runtime::context;

use std::task::{Context, Poll};

#[inline(always)]
fn slot_signaled() -> bool {
    preempt::slot::with_current(|slot| slot.is_some_and(|s| s.is_requested() && !s.is_exempt()))
}

#[inline(always)]
pub(super) fn has_budget_remaining() -> bool {
    context::budget(|cell| {
        let budget = cell.get();
        budget.is_unconstrained() || (budget.has_remaining() && !slot_signaled())
    })
    .unwrap_or(true)
}

#[inline]
pub(super) fn poll_proceed(cx: &mut Context<'_>) -> Poll<RestoreOnPending> {
    context::budget(|cell| {
        let mut budget = cell.get();

        if !budget.is_unconstrained() && budget.has_remaining() && slot_signaled() {
            // Wake directly so the task harness invokes `Schedule::yield_now`
            // while soft preemption is still signaled, routing the task into
            // the scheduler's demoted queue without going through `defer`.
            cx.waker().wake_by_ref();
            return Poll::Pending;
        }

        let decrement = budget.decrement();

        if decrement.success {
            let restore = RestoreOnPending::new(cell.get());
            cell.set(budget);

            // avoid double counting
            if decrement.hit_zero {
                inc_budget_forced_yield_count();
            }

            Poll::Ready(restore)
        } else {
            register_waker(cx);
            Poll::Pending
        }
    })
    .unwrap_or(Poll::Ready(RestoreOnPending::new(Budget::unconstrained())))
}

/// Returns `true` when soft preemption has been requested for the current
/// worker turn and the current budget is constrained.
#[inline(always)]
pub(crate) fn should_preempt() -> bool {
    context::budget(|cell| !cell.get().is_unconstrained() && slot_signaled()).unwrap_or(false)
}

/// Read-only check returning `true` when soft preemption is currently active on
/// this poll.
#[inline(always)]
pub(crate) fn was_preempted() -> bool {
    should_preempt()
}

#[cfg(feature = "rt-multi-thread")]
impl Budget {
    #[inline(always)]
    pub(crate) const fn preempt_initial() -> Self {
        Self::initial()
    }

    #[inline(always)]
    pub(crate) fn preempt_has_remaining(self) -> bool {
        self.has_remaining()
    }

    /// Runs `f` with this budget, returning both `f`'s output and the remaining
    /// budget while restoring the outer budget in a single exit TLS touch (and
    /// safely on unwind).
    #[inline(always)]
    pub(crate) fn run_returning_remaining<R>(self, f: impl FnOnce() -> R) -> (R, Self) {
        let mut remaining = Budget::unconstrained();
        let ret = crate::loom::preempt::tls::run_scoped(
            || context::budget(|cell| cell.replace(self)),
            |prev| {
                if let Ok(prev) = prev {
                    remaining = context::budget(|cell| cell.replace(prev))
                        .unwrap_or(Budget::unconstrained());
                }
            },
            f,
        );
        (ret, remaining)
    }
}
