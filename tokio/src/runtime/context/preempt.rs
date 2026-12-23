use super::{EnterRuntime, CONTEXT};

use crate::loom::thread::AccessError;
use crate::runtime::preempt::ActiveGate;
use crate::task::coop;

use std::cell::Cell;
use std::ptr::NonNull;

/// Worker-scoped preemption TLS embedded in `context::Context` (not saved or
/// restored across hard-preempted tasks on the same worker).
pub(super) struct PreemptTls {
    active_slot: Cell<Option<NonNull<preempt::slot::Slot>>>,
    active_gate: Cell<Option<NonNull<ActiveGate>>>,
}

impl PreemptTls {
    pub(super) const fn new() -> Self {
        Self {
            active_slot: Cell::new(None),
            active_gate: Cell::new(None),
        }
    }

    #[cfg(feature = "preempt-hard")]
    #[inline(always)]
    pub(super) fn is_active(&self) -> bool {
        self.active_slot.get().is_some()
    }
}

#[inline(always)]
pub(crate) fn budget_and_preempt<R>(
    f: impl FnOnce(&Cell<coop::Budget>, Option<&preempt::slot::Slot>, Option<&ActiveGate>, bool) -> R,
) -> Result<R, AccessError> {
    CONTEXT.try_with(|ctx| {
        // SAFETY: `with_active_preempt` keeps `Slot` and `ActiveGate` live on
        // this OS thread for the entire closure and restores both fields via an
        // RAII guard on exit or unwind.
        let slot = ctx
            .preempt
            .active_slot
            .get()
            .map(|ptr| unsafe { ptr.as_ref() });
        let gate = if slot.is_some() {
            ctx.preempt
                .active_gate
                .get()
                .map(|ptr| unsafe { ptr.as_ref() })
        } else {
            None
        };
        let in_runtime = matches!(ctx.runtime.get(), EnterRuntime::Entered { .. });
        f(&ctx.budget, slot, gate, in_runtime)
    })
}

/// Records one completed unit of cooperative progress on the worker's active
/// runtime `Gate` (if configured and not exempt).
///
/// Fast-exits in a single TLS load when no runtime `Gate` is active.
#[inline(always)]
pub(crate) fn on_preempt_progress() {
    let _ = CONTEXT.try_with(|ctx| {
        let Some(gate) = ctx.preempt.active_gate.get() else {
            return;
        };
        let Some(slot) = ctx.preempt.active_slot.get() else {
            return;
        };
        // SAFETY: `with_active_preempt` keeps `Slot` and `ActiveGate` live on
        // this OS thread for the entire closure and restores both on exit.
        if unsafe { !slot.as_ref().is_exempt() } {
            unsafe { gate.as_ref().on_progress() };
        }
    });
}

/// Sets `bits` in the current worker thread's preemption `Slot::hint` word, if
/// a preemption slot is active on this thread.
#[inline(always)]
pub(crate) fn set_preempt_hint(bits: u32) {
    let _ = CONTEXT.try_with(|ctx| {
        if let Some(slot) = ctx.preempt.active_slot.get() {
            // SAFETY: `with_active_preempt` keeps `Slot` live on this OS
            // thread for the entire closure and restores `active_slot` on exit.
            unsafe { slot.as_ref().set_hint_bits(bits) };
        }
    });
}

/// Clears `bits` in the current worker thread's preemption `Slot::hint` word,
/// if a preemption slot is active on this thread.
#[inline(always)]
pub(crate) fn clear_preempt_hint(bits: u32) {
    let _ = CONTEXT.try_with(|ctx| {
        if let Some(slot) = ctx.preempt.active_slot.get() {
            // SAFETY: `with_active_preempt` keeps `Slot` live on this OS
            // thread for the entire closure and restores `active_slot` on exit.
            unsafe { slot.as_ref().clear_hint_bits(bits) };
        }
    });
}

#[inline(always)]
pub(crate) fn with_active_preempt<R>(
    slot: &preempt::slot::Slot,
    gate: Option<&ActiveGate>,
    f: impl FnOnce() -> R,
) -> R {
    struct RestorePreempt(
        Option<NonNull<preempt::slot::Slot>>,
        Option<NonNull<ActiveGate>>,
    );

    impl Drop for RestorePreempt {
        fn drop(&mut self) {
            let _ = CONTEXT.try_with(|ctx| {
                ctx.preempt.active_slot.set(self.0);
                ctx.preempt.active_gate.set(self.1);
            });
        }
    }

    let prev = CONTEXT
        .try_with(|ctx| {
            (
                ctx.preempt.active_slot.replace(Some(NonNull::from(slot))),
                ctx.preempt.active_gate.replace(gate.map(NonNull::from)),
            )
        })
        .ok();
    let _restore = prev.map(|(slot, gate)| RestorePreempt(slot, gate));
    f()
}

cfg_preempt_hard! {
    use super::Context;
    use crate::runtime::task::Id;

    cfg_taskdump! {
        use crate::runtime::task::trace;

        type SavedTrace = trace::SavedTrace;

        const EMPTY_TRACE: SavedTrace = trace::SavedTrace::EMPTY;

        fn has_active_trace() -> bool {
            CONTEXT.try_with(|ctx| ctx.trace.is_active()).unwrap_or(false)
        }

        fn save_trace(ctx: &Context) -> SavedTrace {
            ctx.trace.save_and_reset()
        }

        fn restore_trace(ctx: &Context, saved: SavedTrace) {
            ctx.trace.restore(saved);
        }
    }

    cfg_not_taskdump! {
        #[derive(Clone, Copy, Debug)]
        struct SavedTrace;

        const EMPTY_TRACE: SavedTrace = SavedTrace;

        fn has_active_trace() -> bool {
            false
        }

        fn save_trace(_ctx: &Context) -> SavedTrace {
            EMPTY_TRACE
        }

        fn restore_trace(_ctx: &Context, _saved: SavedTrace) {}
    }

    /// Defers hard preemption when `block_on` is entered inside an outer
    /// `tokio::task_local!` `sync_scope` or active `taskdump` trace so
    /// `save_and_reset` never steals or clobbers TLS frames pinned above
    /// `block_on` on the caller stack.
    pub(crate) fn defer_outer_tls() -> crate::loom::preempt::defer::OptionalDeferGuard {
        crate::loom::preempt::defer::optional_guard(
            !preempt::tls::ScopeStack::is_empty() || has_active_trace(),
        )
    }

    /// Snapshot of poll-scoped fields of [`Context`] captured when a task is
    /// hard-suspended and restored when it is resumed.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct SavedTokioTaskTls {
        budget: coop::Budget,
        task_id: Option<Id>,
        #[cfg(feature = "preempt-fair")]
        task_group: Option<*const crate::runtime::task_group::TaskGroupInner>,
        trace: SavedTrace,
    }

    impl Context {
        fn save_and_reset_task_tls(&self) -> SavedTokioTaskTls {
            // Exhaustive destructure of `context::Context`: adding any TLS
            // field to `Context` fails compilation here until it is classified
            // as worker-scoped (ignored) or poll-scoped (saved and restored).
            let Self {
                thread_id: _,
                current: _,
                scheduler: _,
                runtime: _,
                rng: _,
                preempt: _,
                budget,
                current_task_id,
                #[cfg(feature = "preempt-fair")]
                current_task_group,
                #[cfg(all(
                    feature = "taskdump",
                    target_os = "linux",
                    any(
                        target_arch = "aarch64",
                        target_arch = "x86",
                        target_arch = "x86_64",
                        target_arch = "s390x"
                    )
                ))]
                trace: _,
            } = self;

            SavedTokioTaskTls {
                budget: budget.replace(coop::Budget::unconstrained()),
                task_id: current_task_id.replace(None),
                #[cfg(feature = "preempt-fair")]
                task_group: current_task_group.replace(None),
                trace: save_trace(self),
            }
        }

        fn restore_task_tls(&self, saved: SavedTokioTaskTls) {
            let Self {
                thread_id: _,
                current: _,
                scheduler: _,
                runtime: _,
                rng: _,
                preempt: _,
                budget,
                current_task_id,
                #[cfg(feature = "preempt-fair")]
                current_task_group,
                #[cfg(all(
                    feature = "taskdump",
                    target_os = "linux",
                    any(
                        target_arch = "aarch64",
                        target_arch = "x86",
                        target_arch = "x86_64",
                        target_arch = "s390x"
                    )
                ))]
                trace: _,
            } = self;

            budget.set(saved.budget);
            current_task_id.set(saved.task_id);
            #[cfg(feature = "preempt-fair")]
            current_task_group.set(saved.task_group);
            restore_trace(self, saved.trace);
        }
    }

    pub(crate) fn save_and_reset_task_tls() -> SavedTokioTaskTls {
        CONTEXT
            .try_with(Context::save_and_reset_task_tls)
            .unwrap_or(SavedTokioTaskTls {
                budget: coop::Budget::unconstrained(),
                task_id: None,
                #[cfg(feature = "preempt-fair")]
                task_group: None,
                trace: EMPTY_TRACE,
            })
    }

    pub(crate) fn restore_task_tls(saved: SavedTokioTaskTls) {
        let _ = CONTEXT.try_with(|ctx| ctx.restore_task_tls(saved));
    }
}

cfg_not_preempt_hard! {
    pub(crate) fn defer_outer_tls() -> crate::loom::preempt::defer::OptionalDeferGuard {
        crate::loom::preempt::defer::OptionalDeferGuard::none()
    }
}

cfg_preempt_fair! {
    /// Returns `true` if a `TaskGroup` pointer is currently installed in TLS.
    #[inline]
    pub(in super::super) fn has_current_task_group() -> bool {
        CONTEXT
            .try_with(|ctx| ctx.current_task_group.get().is_some())
            .unwrap_or(false)
    }

    /// Replaces the current task's group pointer in TLS.
    ///
    /// # Safety
    ///
    /// Any `Some(ptr)` installed here must remain valid for the entire duration
    /// until the previous value is restored.
    #[inline]
    pub(in super::super) unsafe fn set_current_task_group(
        group: Option<*const crate::runtime::task_group::TaskGroupInner>,
    ) -> Option<*const crate::runtime::task_group::TaskGroupInner> {
        CONTEXT
            .try_with(|ctx| ctx.current_task_group.replace(group))
            .unwrap_or(None)
    }

    /// Returns a strong `Arc` to the currently polling task's group, if any.
    #[inline]
    pub(in super::super) fn current_task_group(
    ) -> Option<crate::loom::sync::Arc<crate::runtime::task_group::TaskGroupInner>> {
        let ptr = CONTEXT.try_with(|ctx| ctx.current_task_group.get()).ok()??;
        // SAFETY: `ptr` was installed from `Arc::as_ptr` of a live
        // `TaskGroupSlot` on the currently polling task's `Header`, which
        // outlives this call. Incrementing the strong count before `from_raw`
        // clones ownership safely.
        unsafe {
            crate::loom::sync::Arc::increment_strong_count(ptr);
            Some(crate::loom::sync::Arc::from_raw(ptr))
        }
    }
}
