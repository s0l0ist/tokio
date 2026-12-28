use super::super::{Context, CONTEXT};

use crate::runtime::task::Id;
use crate::task::coop;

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

/// Returns `true` when `block_on` is entered inside an outer
/// `tokio::task_local!` `sync_scope` or active `taskdump` trace so
/// `current_thread::block_on` runs in cooperative (`SoftMode`) mode with
/// hard preemption deferred and never disturbs caller-stack TLS frames.
pub(crate) fn has_outer_tls() -> bool {
    !preempt::tls::ScopeStack::is_empty() || has_active_trace()
}

/// Move-only snapshot of poll-scoped fields of [`Context`] captured when a
/// task is hard-suspended and restored when it is resumed.
#[derive(Debug)]
pub(crate) struct SavedTokioTaskTls {
    budget: coop::Budget,
    task_id: Option<Id>,
    #[cfg(feature = "preempt-fair")]
    fair: super::FairPollTls,
    trace: SavedTrace,
}

impl Context {
    fn save_and_reset_poll_tls(&self) -> SavedTokioTaskTls {
        // Exhaustive destructure of `Context`: any field added to
        // `Context` (including upstream Tokio merges) fails compilation
        // here until explicitly classified as worker-scoped (`_`) or
        // poll-scoped (saved and reset across hard-preempted tasks).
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
            fair,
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
            fair: fair.replace(super::FairPollTls::default()),
            trace: save_trace(self),
        }
    }

    fn restore_poll_tls(&self, saved: SavedTokioTaskTls) {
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
            fair,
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
        fair.set(saved.fair);
        restore_trace(self, saved.trace);
    }
}

pub(crate) fn save_and_reset_task_tls() -> SavedTokioTaskTls {
    CONTEXT
        .try_with(Context::save_and_reset_poll_tls)
        .unwrap_or(SavedTokioTaskTls {
            budget: coop::Budget::unconstrained(),
            task_id: None,
            #[cfg(feature = "preempt-fair")]
            fair: super::FairPollTls::default(),
            trace: EMPTY_TRACE,
        })
}

pub(crate) fn restore_task_tls(saved: SavedTokioTaskTls) {
    let _ = CONTEXT.try_with(|ctx| ctx.restore_poll_tls(saved));
}

pub(crate) fn on_suspend_task_tls(saved: &mut SavedTokioTaskTls) {
    #[cfg(feature = "preempt-fair")]
    {
        saved.fair.hard_suspended = true;
    }
    #[cfg(not(feature = "preempt-fair"))]
    {
        let _ = saved;
    }
}
