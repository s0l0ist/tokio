use super::super::CONTEXT;

/// Returns `true` if a `TaskGroup` pointer is currently installed in TLS.
#[inline]
pub(in crate::runtime) fn has_current_task_group() -> bool {
    CONTEXT
        .try_with(|ctx| ctx.poll.current_task_group.get().is_some())
        .unwrap_or(false)
}

/// Replaces the current task's group pointer in TLS.
///
/// # Safety
///
/// Any `Some(ptr)` installed here must remain valid for the entire duration
/// until the previous value is restored.
#[inline]
pub(in crate::runtime) unsafe fn set_current_task_group(
    group: Option<*const crate::runtime::preempt::task_group::TaskGroupInner>,
) -> Option<*const crate::runtime::preempt::task_group::TaskGroupInner> {
    CONTEXT
        .try_with(|ctx| ctx.poll.current_task_group.replace(group))
        .unwrap_or(None)
}

/// Returns a strong `Arc` to the currently polling task's group, if any.
#[inline]
pub(in crate::runtime) fn current_task_group(
) -> Option<crate::loom::sync::Arc<crate::runtime::preempt::task_group::TaskGroupInner>> {
    let ptr = CONTEXT
        .try_with(|ctx| ctx.poll.current_task_group.get())
        .ok()??;
    // SAFETY: `ptr` was installed from `Arc::as_ptr` of a live
    // `TaskGroupSlot` on the currently polling task's `Header`, which
    // outlives this call. Incrementing the strong count before `from_raw`
    // clones ownership safely.
    unsafe {
        crate::loom::sync::Arc::increment_strong_count(ptr);
        Some(crate::loom::sync::Arc::from_raw(ptr))
    }
}
