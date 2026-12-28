use super::{poll_proceed_budget, Budget, RestoreOnPending};
use crate::runtime::context;

use std::cell::Cell;
use std::task::{Context, Poll};

#[inline(always)]
pub(super) fn has_budget_remaining() -> bool {
    let Ok(budget) = context::budget(Cell::get) else {
        return true;
    };
    budget.is_unconstrained() || (budget.has_remaining() && !preempt::slot::should_yield())
}

#[inline]
pub(super) fn poll_proceed(cx: &mut Context<'_>) -> Poll<RestoreOnPending> {
    if preempt::slot::should_yield() {
        let should_yield_budget = context::budget(|cell| {
            let budget = cell.get();
            !budget.is_unconstrained() && budget.has_remaining()
        })
        .unwrap_or(false);

        if should_yield_budget {
            // Wake directly so the task harness invokes `Schedule::yield_now`
            // while soft preemption is still signaled, routing the task into
            // the scheduler's demoted queue without going through `defer`.
            cx.waker().wake_by_ref();
            return Poll::Pending;
        }
    }

    poll_proceed_budget(cx)
}

/// Returns `true` when soft preemption has been requested for the current
/// worker turn and the current budget is constrained.
#[inline(always)]
pub(crate) fn should_preempt() -> bool {
    let Ok(budget) = context::budget(Cell::get) else {
        return false;
    };
    !budget.is_unconstrained() && preempt::slot::should_yield()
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
