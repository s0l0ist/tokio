cfg_preempt_hard! {
    use super::super::{PollContext, CONTEXT};

    use crate::runtime::task::Id;
    use crate::task::coop;

    cfg_taskdump! {
        use crate::runtime::task::trace;

        type SavedTrace = trace::SavedTrace;

        const EMPTY_TRACE: SavedTrace = trace::SavedTrace::EMPTY;

        fn has_active_trace() -> bool {
            CONTEXT.try_with(|ctx| ctx.poll.trace.is_active()).unwrap_or(false)
        }

        fn save_trace(poll: &PollContext) -> SavedTrace {
            poll.trace.save_and_reset()
        }

        fn restore_trace(poll: &PollContext, saved: SavedTrace) {
            poll.trace.restore(saved);
        }
    }

    cfg_not_taskdump! {
        #[derive(Clone, Copy, Debug)]
        struct SavedTrace;

        const EMPTY_TRACE: SavedTrace = SavedTrace;

        fn has_active_trace() -> bool {
            false
        }

        fn save_trace(_poll: &PollContext) -> SavedTrace {
            EMPTY_TRACE
        }

        fn restore_trace(_poll: &PollContext, _saved: SavedTrace) {}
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

    /// Replaces the poll-scoped `hard_suspended` flag in TLS, returning the
    /// previous value (or `false` if TLS is unavailable).
    #[cfg_attr(not(feature = "preempt-fair"), allow(dead_code))]
    #[inline]
    pub(crate) fn replace_poll_hard_suspended(val: bool) -> bool {
        CONTEXT
            .try_with(|ctx| ctx.poll.hard_suspended.replace(val))
            .unwrap_or(false)
    }

    /// Snapshot of poll-scoped fields of [`PollContext`] captured when a task
    /// is hard-suspended and restored when it is resumed.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct SavedTokioTaskTls {
        budget: coop::Budget,
        task_id: Option<Id>,
        #[cfg(feature = "preempt-fair")]
        task_group: Option<*const crate::runtime::preempt::task_group::TaskGroupInner>,
        trace: SavedTrace,
    }

    impl PollContext {
        fn save_and_reset(&self) -> SavedTokioTaskTls {
            // Exhaustive destructure of `PollContext`: adding any poll-scoped
            // TLS field to `PollContext` fails compilation here until it is
            // explicitly saved and reset across hard-preempted tasks.
            let Self {
                budget,
                current_task_id,
                #[cfg(feature = "preempt-fair")]
                current_task_group,
                hard_suspended,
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

            hard_suspended.set(false);

            SavedTokioTaskTls {
                budget: budget.replace(coop::Budget::unconstrained()),
                task_id: current_task_id.replace(None),
                #[cfg(feature = "preempt-fair")]
                task_group: current_task_group.replace(None),
                trace: save_trace(self),
            }
        }

        fn restore(&self, saved: SavedTokioTaskTls) {
            let Self {
                budget,
                current_task_id,
                #[cfg(feature = "preempt-fair")]
                current_task_group,
                hard_suspended,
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
            // Any task restored through `restore_task_tls` was hard-suspended
            // during this poll slice; mark `hard_suspended` so `PollGuard`
            // observes it on poll exit.
            hard_suspended.set(true);
            restore_trace(self, saved.trace);
        }
    }

    pub(crate) fn save_and_reset_task_tls() -> SavedTokioTaskTls {
        CONTEXT
            .try_with(|ctx| ctx.poll.save_and_reset())
            .unwrap_or(SavedTokioTaskTls {
                budget: coop::Budget::unconstrained(),
                task_id: None,
                #[cfg(feature = "preempt-fair")]
                task_group: None,
                trace: EMPTY_TRACE,
            })
    }

    pub(crate) fn restore_task_tls(saved: SavedTokioTaskTls) {
        let _ = CONTEXT.try_with(|ctx| ctx.poll.restore(saved));
    }
}

cfg_not_preempt_hard! {
    pub(crate) fn defer_outer_tls() -> crate::loom::preempt::defer::OptionalDeferGuard {
        crate::loom::preempt::defer::OptionalDeferGuard::none()
    }

    #[cfg_attr(not(feature = "preempt-fair"), allow(dead_code))]
    #[inline(always)]
    pub(crate) fn replace_poll_hard_suspended(_val: bool) -> bool {
        false
    }
}
