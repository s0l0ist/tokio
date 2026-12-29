use super::super::CONTEXT;
use crate::runtime::preempt::task_group::TaskGroupInner;
use crate::runtime::task::Id;

/// Poll-scoped fair-scheduling TLS bundled into a single `Cell` on [`Context`]
/// so task polls swap `current_task_id` and all fair state in one TLS touch.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FairPollTls {
    pub(crate) task_group: Option<*const TaskGroupInner>,
    /// Set by `on_suspend_task_tls` when the currently polling task is
    /// hard-suspended and restored on resume.
    #[cfg(feature = "preempt-hard")]
    pub(crate) hard_suspended: bool,
    /// Set by `tokio::task::coop::unconstrained` when an unconstrained inner
    /// future returns `Poll::Pending` during this poll slice.
    pub(crate) unconstrained_pending: bool,
}

impl FairPollTls {
    #[inline(always)]
    pub(crate) fn was_hard_suspended(self) -> bool {
        #[cfg(feature = "preempt-hard")]
        {
            self.hard_suspended
        }
        #[cfg(not(feature = "preempt-hard"))]
        {
            false
        }
    }
}

/// Installs the task's `Id` and `TaskGroup` pointer in `CONTEXT` (clearing
/// per-poll MLFQ flags) in a single TLS lookup, returning the previous values
/// to restore in [`exit_task_poll`].
///
/// # Safety
///
/// Any `Some(ptr)` installed here must remain valid until [`exit_task_poll`]
/// restores the previous value.
#[inline]
pub(in crate::runtime) unsafe fn enter_task_poll(
    id: Option<Id>,
    group: Option<*const TaskGroupInner>,
) -> (Option<Id>, FairPollTls) {
    CONTEXT
        .try_with(|ctx| {
            let prev_id = ctx.current_task_id.replace(id);
            let prev_fair = ctx.fair.replace(FairPollTls {
                task_group: group,
                ..FairPollTls::default()
            });
            (prev_id, prev_fair)
        })
        .unwrap_or_default()
}

/// Restores the outer `(Id, FairPollTls)` captured by [`enter_task_poll`] in a
/// single TLS lookup and returns the `FairPollTls` observed during the poll.
///
/// # Safety
///
/// `prev` must be the exact value returned by the matching [`enter_task_poll`].
#[inline]
pub(in crate::runtime) unsafe fn exit_task_poll(prev: (Option<Id>, FairPollTls)) -> FairPollTls {
    CONTEXT
        .try_with(|ctx| {
            ctx.current_task_id.set(prev.0);
            ctx.fair.replace(prev.1)
        })
        .unwrap_or_default()
}

/// Returns a strong `Arc` to the currently polling task's group, if any.
#[inline]
pub(in crate::runtime) fn current_task_group() -> Option<crate::loom::sync::Arc<TaskGroupInner>> {
    CONTEXT
        .try_with(|ctx| {
            let ptr = ctx.fair.get().task_group?;
            // SAFETY: `ptr` was installed from `Arc::as_ptr` of a live
            // `TaskGroupSlot` on the currently polling task's `Header`, which
            // outlives this call. Incrementing the strong count before
            // `from_raw` clones ownership safely without letting the raw TLS
            // pointer escape `CONTEXT.try_with`.
            unsafe {
                crate::loom::sync::Arc::increment_strong_count(ptr);
                Some(crate::loom::sync::Arc::from_raw(ptr))
            }
        })
        .ok()
        .flatten()
}

/// Returns a strong `Arc` to the currently polling task's group when it has
/// opted into spawn inheritance and belongs to `runtime_id`.
///
/// Checks `inherit_on_spawn` and `runtime_id` through the live poll pointer
/// before incrementing the `Arc` refcount so ungrouped, non-inheriting, and
/// cross-runtime spawns perform zero atomic operations.
#[inline]
pub(in crate::runtime) fn inherited_task_group(
    runtime_id: crate::runtime::Id,
) -> Option<crate::loom::sync::Arc<TaskGroupInner>> {
    CONTEXT
        .try_with(|ctx| {
            let ptr = ctx.fair.get().task_group?;
            // SAFETY: `ptr` was installed from `Arc::as_ptr` of a live
            // `TaskGroupSlot` on the currently polling task's `Header`, which
            // outlives this call. Reading through `&*ptr` and cloning the `Arc`
            // inside `CONTEXT.try_with` keeps the raw TLS pointer scoped inside
            // the TLS access.
            unsafe {
                let group = &*ptr;
                if !group.queue().inherit_on_spawn() || group.queue().runtime_id() != runtime_id {
                    return None;
                }
                crate::loom::sync::Arc::increment_strong_count(ptr);
                Some(crate::loom::sync::Arc::from_raw(ptr))
            }
        })
        .ok()
        .flatten()
}

/// Runs `f` with the current task-group TLS slot cleared, restoring only
/// `task_group` on return or unwind so per-poll flags (`hard_suspended`,
/// `unconstrained_pending`) recorded during `f` are preserved.
///
/// Uses [`crate::loom::preempt::tls::run_scoped`] so the TLS swap itself is
/// atomic with respect to same-thread hard preemption while `f` remains fully
/// preemptible under `-Zpreempt-mode=hybrid`.
#[inline]
pub(in crate::runtime) fn without_task_group<R>(f: impl FnOnce() -> R) -> R {
    crate::loom::preempt::tls::run_scoped(
        || {
            CONTEXT
                .try_with(|ctx| {
                    let mut fair = ctx.fair.get();
                    let prev = fair.task_group.take();
                    ctx.fair.set(fair);
                    prev
                })
                .unwrap_or(None)
        },
        |prev| {
            let _ = CONTEXT.try_with(|ctx| {
                let mut fair = ctx.fair.get();
                fair.task_group = prev;
                ctx.fair.set(fair);
            });
        },
        f,
    )
}

#[inline]
pub(crate) fn set_poll_unconstrained_pending(val: bool) {
    let _ = CONTEXT.try_with(|ctx| {
        let mut fair = ctx.fair.get();
        fair.unconstrained_pending = val;
        ctx.fair.set(fair);
    });
}

#[cfg(all(test, feature = "preempt-hard"))]
#[inline]
pub(crate) fn replace_fair_poll_tls(val: FairPollTls) -> FairPollTls {
    CONTEXT
        .try_with(|ctx| ctx.fair.replace(val))
        .unwrap_or_default()
}
