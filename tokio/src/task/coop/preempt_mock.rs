use super::Budget;
use crate::loom::thread::AccessError;
use crate::runtime::context;

use std::cell::Cell;
use std::marker::PhantomData;

pub(super) struct PreemptView<'a>(PhantomData<&'a ()>);

impl PreemptView<'_> {
    #[inline(always)]
    pub(super) fn should_yield_after_progress(&self) -> bool {
        false
    }
}

#[inline(always)]
pub(super) fn with_budget_and_preempt<R>(
    f: impl FnOnce(&Cell<Budget>, PreemptView<'_>) -> R,
) -> Result<R, AccessError> {
    context::budget(|cell| f(cell, PreemptView(PhantomData)))
}

#[inline(always)]
pub(super) fn on_progress() {}

#[inline(always)]
pub(super) fn has_budget_remaining() -> bool {
    context::budget(|cell| cell.get().has_remaining()).unwrap_or(true)
}
