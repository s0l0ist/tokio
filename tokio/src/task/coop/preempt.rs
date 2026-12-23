use super::Budget;
use crate::loom::thread::AccessError;
use crate::runtime::context;
use crate::runtime::preempt::ActiveGate;

use std::cell::Cell;

pub(super) struct PreemptView<'a> {
    slot: Option<&'a preempt::slot::Slot>,
    gate: Option<&'a ActiveGate>,
    in_runtime: bool,
}

impl PreemptView<'_> {
    #[inline(always)]
    fn check(&self, gate_check: impl FnOnce(&ActiveGate) -> bool) -> bool {
        let Some(s) = self.slot else {
            return !self.in_runtime
                && preempt::slot::with_current(|slot| {
                    slot.is_some_and(|s| s.is_requested() && !s.is_exempt())
                });
        };
        if s.is_exempt() {
            return false;
        }
        s.is_requested() || self.gate.is_some_and(gate_check)
    }

    /// Read-only check used by `has_budget_remaining()` /
    /// `poll_budget_available()`. Never advances stateful `Gate`s or
    /// latches `PollGate`.
    #[inline(always)]
    fn is_signaled_after_progress(&self) -> bool {
        self.check(ActiveGate::is_signaled_after_progress)
    }

    /// Evaluates soft preemption on a cooperative checkpoint, latching the
    /// runtime `Gate` once at least one cooperative unit has completed in
    /// the current poll slice.
    #[inline(always)]
    pub(super) fn should_yield_after_progress(&self) -> bool {
        self.check(ActiveGate::should_yield_after_progress)
    }

    /// Read-only check returning `true` if soft preemption has actually
    /// triggered on this poll (via `Slot` signal or a latched `PollGate`).
    #[inline(always)]
    fn was_triggered(&self) -> bool {
        self.check(ActiveGate::is_triggered)
    }

    /// Evaluates soft preemption unconditionally (used at `LocalSet::tick`
    /// boundaries between local tasks).
    #[inline(always)]
    fn should_yield(&self) -> bool {
        self.check(ActiveGate::should_yield)
    }
}

#[inline(always)]
pub(super) fn with_budget_and_preempt<R>(
    f: impl FnOnce(&Cell<Budget>, PreemptView<'_>) -> R,
) -> Result<R, AccessError> {
    context::budget_and_preempt(|cell, slot, gate, in_runtime| {
        f(
            cell,
            PreemptView {
                slot,
                gate,
                in_runtime,
            },
        )
    })
}

#[inline(always)]
pub(super) fn on_progress() {
    context::on_preempt_progress();
}

#[inline(always)]
pub(super) fn has_budget_remaining() -> bool {
    with_budget_and_preempt(|cell, view| {
        let budget = cell.get();
        budget.is_unconstrained()
            || (budget.has_remaining() && !view.is_signaled_after_progress())
    })
    .unwrap_or(true)
}

/// Returns `true` when soft preemption has been requested for the current
/// worker turn and the current budget is constrained.
#[inline(always)]
pub(crate) fn should_preempt() -> bool {
    with_budget_and_preempt(|cell, view| {
        let budget = cell.get();
        !budget.is_unconstrained() && view.should_yield()
    })
    .unwrap_or(false)
}

/// Read-only check returning `true` when soft preemption is currently
/// active on this poll (via `Slot` signal or an already-latched runtime
/// `Gate`) without stepping stateful `Gate`s.
#[inline(always)]
pub(crate) fn was_preempted() -> bool {
    with_budget_and_preempt(|cell, view| {
        let budget = cell.get();
        !budget.is_unconstrained() && view.was_triggered()
    })
    .unwrap_or(false)
}

/// Carried-over cooperative budget across polls in a multi-thread LIFO burst.
#[cfg(feature = "rt-multi-thread")]
#[derive(Debug, Copy, Clone)]
pub(crate) struct BurstBudget(Budget);

#[cfg(feature = "rt-multi-thread")]
impl BurstBudget {
    #[inline(always)]
    pub(crate) const fn initial() -> Self {
        Self(Budget::initial())
    }

    #[inline(always)]
    pub(crate) fn has_remaining(self) -> bool {
        self.0.has_remaining()
    }

    /// Runs `f` with this budget, returning both `f`'s output and the remaining
    /// budget while restoring the outer budget in a single exit TLS touch (and
    /// safely on unwind).
    #[inline(always)]
    pub(crate) fn run<R>(self, f: impl FnOnce() -> R) -> (R, Self) {
        struct ResetGuard(Budget);

        impl Drop for ResetGuard {
            fn drop(&mut self) {
                let _ = context::budget(|cell| cell.set(self.0));
            }
        }

        let guard = context::budget(|cell| ResetGuard(cell.replace(self.0)));
        let ret = f();
        let remaining = match guard {
            Ok(guard) => {
                let prev = guard.0;
                std::mem::forget(guard);
                context::budget(|cell| cell.replace(prev)).unwrap_or(Budget::unconstrained())
            }
            Err(_) => Budget::unconstrained(),
        };
        (ret, Self(remaining))
    }
}
