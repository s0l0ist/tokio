use crate::loom::thread::AccessError;
use crate::task::coop;

use std::cell::Cell;

#[cfg(any(feature = "rt", feature = "macros"))]
use crate::util::rand::FastRand;

cfg_rt! {
    mod blocking;
    pub(crate) use blocking::{disallow_block_in_place, try_enter_blocking_region, BlockingRegionGuard};

    mod current;
    pub(crate) use current::{with_current, try_set_current, SetCurrentGuard};

    mod runtime;
    pub(crate) use runtime::{EnterRuntime, enter_runtime};

    mod scoped;
    use scoped::Scoped;

    use crate::runtime::{scheduler, task::Id};

    use std::task::Waker;

    cfg_taskdump! {
        use crate::runtime::task::trace;
    }

    cfg_preempt! {
        mod preempt;
        pub(crate) use self::preempt::{
            budget_and_preempt, clear_preempt_hint, defer_outer_tls, mark_poll_demoted,
            on_preempt_progress, set_preempt_hint, with_active_preempt, DemotionScope,
        };
        #[cfg_attr(not(feature = "preempt-fair"), allow(unused_imports))]
        pub(crate) use self::preempt::replace_poll_hard_suspended;
    }

    cfg_preempt_hard! {
        pub(crate) use self::preempt::{
            restore_task_tls, save_and_reset_task_tls, SavedTokioTaskTls,
        };
    }

    cfg_preempt_fair! {
        pub(super) use self::preempt::{
            current_task_group, has_current_task_group, set_current_task_group,
        };
    }
}

cfg_rt_multi_thread! {
    mod runtime_mt;
    pub(crate) use runtime_mt::{current_enter_context, exit_runtime};
}

/// Poll-scoped TLS state belonging to the task currently being polled on this
/// thread. Saved and reset when a task is hard-preempted and restored when it
/// resumes (see [`preempt`]).
struct PollContext {
    /// Tracks the amount of "work" a task may still do before yielding back to
    /// the scheduler
    budget: Cell<coop::Budget>,

    #[cfg(feature = "rt")]
    current_task_id: Cell<Option<Id>>,

    #[cfg(all(tokio_unstable, feature = "preempt-fair", not(loom)))]
    current_task_group: Cell<Option<*const crate::runtime::preempt::task_group::TaskGroupInner>>,

    /// Set to `true` when the currently polling task was hard-suspended and
    /// later resumed via `restore_task_tls` during this poll slice.
    #[cfg(all(tokio_unstable, feature = "preempt-hard", not(loom)))]
    hard_suspended: Cell<bool>,

    #[cfg(all(
        tokio_unstable,
        feature = "taskdump",
        feature = "rt",
        target_os = "linux",
        any(
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "s390x"
        )
    ))]
    trace: trace::Context,
}

impl PollContext {
    const fn new() -> Self {
        Self {
            budget: Cell::new(coop::Budget::unconstrained()),

            #[cfg(feature = "rt")]
            current_task_id: Cell::new(None),

            #[cfg(all(tokio_unstable, feature = "preempt-fair", not(loom)))]
            current_task_group: Cell::new(None),

            #[cfg(all(tokio_unstable, feature = "preempt-hard", not(loom)))]
            hard_suspended: Cell::new(false),

            #[cfg(all(
                tokio_unstable,
                feature = "taskdump",
                feature = "rt",
                target_os = "linux",
                any(
                    target_arch = "aarch64",
                    target_arch = "x86",
                    target_arch = "x86_64",
                    target_arch = "s390x"
                )
            ))]
            trace: trace::Context::new(),
        }
    }
}

/// Thread-local runtime context.
///
/// Fields directly on `Context` (`thread_id`, `current`, `scheduler`,
/// `runtime`, `rng`, `preempt`) are worker-scoped and remain bound to the OS
/// thread across hard-preempted tasks. Poll-scoped per-task fields live in
/// [`PollContext`] under `poll` so hard-preemption save/restore operates on
/// `PollContext` exhaustively.
struct Context {
    /// Uniquely identifies the current thread
    #[cfg(feature = "rt")]
    thread_id: Cell<Option<ThreadId>>,

    /// Handle to the runtime scheduler running on the current thread.
    #[cfg(feature = "rt")]
    current: current::HandleCell,

    /// Handle to the scheduler's internal "context"
    #[cfg(feature = "rt")]
    scheduler: Scoped<scheduler::Context>,

    /// Tracks if the current thread is currently driving a runtime.
    /// Note, that if this is set to "entered", the current scheduler
    /// handle may not reference the runtime currently executing. This
    /// is because other runtime handles may be set to current from
    /// within a runtime.
    #[cfg(feature = "rt")]
    runtime: Cell<EnterRuntime>,

    #[cfg(any(feature = "rt", feature = "macros"))]
    rng: Cell<Option<FastRand>>,

    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    preempt: preempt::PreemptTls,

    /// Poll-scoped TLS state for the currently executing task.
    poll: PollContext,
}

tokio_thread_local! {
    static CONTEXT: Context = const {
        Context {
            #[cfg(feature = "rt")]
            thread_id: Cell::new(None),

            // Tracks the current runtime handle to use when spawning,
            // accessing drivers, etc...
            #[cfg(feature = "rt")]
            current: current::HandleCell::new(),

            // Tracks the current scheduler internal context
            #[cfg(feature = "rt")]
            scheduler: Scoped::new(),

            // Tracks if the current thread is currently driving a runtime.
            // Note, that if this is set to "entered", the current scheduler
            // handle may not reference the runtime currently executing. This
            // is because other runtime handles may be set to current from
            // within a runtime.
            #[cfg(feature = "rt")]
            runtime: Cell::new(EnterRuntime::NotEntered),

            #[cfg(any(feature = "rt", feature = "macros"))]
            rng: Cell::new(None),

            #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
            preempt: preempt::PreemptTls::new(),

            poll: PollContext::new(),
        }
    }
}

#[cfg(any(feature = "macros", feature = "rt"))]
pub(crate) fn thread_rng_n(n: u32) -> u32 {
    CONTEXT.with(|ctx| {
        let mut rng = ctx.rng.get().unwrap_or_else(FastRand::new);
        let ret = rng.fastrand_n(n);
        ctx.rng.set(Some(rng));
        ret
    })
}

pub(crate) fn budget<R>(f: impl FnOnce(&Cell<coop::Budget>) -> R) -> Result<R, AccessError> {
    CONTEXT.try_with(|ctx| f(&ctx.poll.budget))
}

cfg_rt! {
    use crate::runtime::ThreadId;

    pub(crate) fn thread_id() -> Result<ThreadId, AccessError> {
        CONTEXT.try_with(|ctx| {
            ctx.thread_id.get().unwrap_or_else(|| {
                let _defer = crate::loom::preempt::defer::guard();
                ctx.thread_id.get().unwrap_or_else(|| {
                    let id = ThreadId::next();
                    ctx.thread_id.set(Some(id));
                    id
                })
            })
        })
    }

    pub(crate) fn set_current_task_id(id: Option<Id>) -> Option<Id> {
        CONTEXT
            .try_with(|ctx| ctx.poll.current_task_id.replace(id))
            .unwrap_or_default()
    }

    pub(crate) fn current_task_id() -> Option<Id> {
        CONTEXT
            .try_with(|ctx| ctx.poll.current_task_id.get())
            .unwrap_or_default()
    }

    pub(crate) fn worker_index() -> Option<usize> {
        with_scheduler(|ctx| ctx.and_then(|c| c.worker_index()))
    }

    #[track_caller]
    pub(crate) fn defer(waker: &Waker) {
        with_scheduler(|maybe_scheduler| {
            if let Some(scheduler) = maybe_scheduler {
                scheduler.defer(waker);
            } else {
                // Called from outside of the runtime, immediately wake the
                // task.
                waker.wake_by_ref();
            }
        });
    }

    pub(super) fn set_scheduler<R>(v: &scheduler::Context, f: impl FnOnce() -> R) -> R {
        CONTEXT.with(|c| c.scheduler.set(v, f))
    }

    #[cfg(all(target_os = "emscripten", not(target_feature = "atomics")))]
    pub(crate) struct ClearSchedulerGuard(*const scheduler::Context);

    #[cfg(all(target_os = "emscripten", not(target_feature = "atomics")))]
    impl Drop for ClearSchedulerGuard {
        fn drop(&mut self) {
            CONTEXT.with(|c| c.scheduler.inner.set(self.0));
        }
    }

    /// Unsets the scheduler context until the guard drops, on unwind too.
    #[cfg(all(target_os = "emscripten", not(target_feature = "atomics")))]
    pub(crate) fn clear_scheduler() -> ClearSchedulerGuard {
        CONTEXT.with(|c| ClearSchedulerGuard(c.scheduler.inner.replace(std::ptr::null())))
    }

    #[track_caller]
    pub(super) fn with_scheduler<R>(f: impl FnOnce(Option<&scheduler::Context>) -> R) -> R {
        let mut f = Some(f);
        CONTEXT.try_with(|c| {
            let f = f.take().unwrap();
            if matches!(c.runtime.get(), EnterRuntime::Entered { .. }) {
                c.scheduler.with(f)
            } else {
                f(None)
            }
        })
            .unwrap_or_else(|_| (f.take().unwrap())(None))
    }

    cfg_taskdump! {
        /// SAFETY: Callers of this function must ensure that trace frames always
        /// form a valid linked list.
        pub(crate) unsafe fn with_trace<R>(f: impl FnOnce(&trace::Context) -> R) -> Option<R> {
            CONTEXT.try_with(|c| f(&c.poll.trace)).ok()
        }
    }
}
