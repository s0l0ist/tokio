cfg_preempt_hard! {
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

    /// Replaces the poll-scoped `hard_suspended` flag in TLS, returning the
    /// previous value (or `false` if TLS is unavailable).
    #[cfg(feature = "preempt-fair")]
    #[inline]
    pub(crate) fn replace_poll_hard_suspended(val: bool) -> bool {
        CONTEXT
            .try_with(|ctx| ctx.hard_suspended.replace(val))
            .unwrap_or(false)
    }

    #[cfg(not(feature = "preempt-fair"))]
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn replace_poll_hard_suspended(_val: bool) -> bool {
        false
    }

    /// Move-only snapshot of poll-scoped fields of [`Context`] captured when a
    /// task is hard-suspended and restored when it is resumed.
    #[derive(Debug)]
    pub(crate) struct SavedTokioTaskTls {
        budget: coop::Budget,
        task_id: Option<Id>,
        #[cfg(feature = "preempt-fair")]
        task_group: Option<*const crate::runtime::preempt::task_group::TaskGroupInner>,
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
                current_task_group,
                #[cfg(feature = "preempt-fair")]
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

            #[cfg(feature = "preempt-fair")]
            hard_suspended.set(false);

            SavedTokioTaskTls {
                budget: budget.replace(coop::Budget::unconstrained()),
                task_id: current_task_id.replace(None),
                #[cfg(feature = "preempt-fair")]
                task_group: current_task_group.replace(None),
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
                current_task_group,
                #[cfg(feature = "preempt-fair")]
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
            {
                current_task_group.set(saved.task_group);
                // Any task restored through `restore_task_tls` was
                // hard-suspended during this poll slice; mark `hard_suspended`
                // so `PollGuard` observes it on poll exit.
                hard_suspended.set(true);
            }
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
                task_group: None,
                trace: EMPTY_TRACE,
            })
    }

    pub(crate) fn restore_task_tls(saved: SavedTokioTaskTls) {
        let _ = CONTEXT.try_with(|ctx| ctx.restore_poll_tls(saved));
    }
}

cfg_not_preempt_hard! {
    #[cfg_attr(not(feature = "preempt-fair"), allow(dead_code))]
    #[inline(always)]
    pub(crate) fn replace_poll_hard_suspended(_val: bool) -> bool {
        false
    }
}
