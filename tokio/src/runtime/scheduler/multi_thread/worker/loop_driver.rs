#[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
use super::Notified;
use super::{Context, Core, Handle};

use crate::loom::sync::Arc;
use crate::runtime::task;
use crate::task::coop;

use std::ops::ControlFlow;
use std::time::Duration;

pub(in crate::runtime) enum MaintenanceAction {
    Skip,
    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    DeferOnly {
        wake_deferred: bool,
    },
    ParkYield {
        wake_deferred: bool,
    },
}

pub(super) enum IdleAction {
    Park,
    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    RunPreempted {
        poll_driver: bool,
    },
}

#[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
pub(super) enum TurnStep {
    Continue(Box<Core>),
    Handled(Box<Core>),
    RunDemoted(Box<Core>, Notified),
}

pub(super) enum PollStep {
    Completed {
        allow_lifo: bool,
    },
    #[cfg(all(tokio_unstable, feature = "preempt-hard", not(loom)))]
    Suspended,
}

/// Strategy trait parameterizing [`Context::run_loop`] and [`Context::run_task`]
/// so standard workers ([`PlainDriver`]) and preemptive workers share a single
/// monomorphized scheduler loop with zero overhead when preemption is inactive.
pub(super) trait WorkerDriver<'cx> {
    fn maintenance_action(&mut self, cx: &'cx Context, core: &Core) -> MaintenanceAction;
    fn on_driver_yield(&mut self, core: &Core);
    fn on_leave_active(&mut self);
    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    fn before_ready(&mut self, cx: &'cx Context, core: Box<Core>) -> ControlFlow<(), TurnStep>;
    fn with_task_budget<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R;
    fn poll_once(
        &mut self,
        cx: &'cx Context,
        task: task::LocalNotified<Arc<Handle>>,
        task_schedule_latency: Option<Duration>,
        is_demoted: bool,
    ) -> ControlFlow<(), (Box<Core>, PollStep)>;
    fn idle_action(&mut self, cx: &'cx Context, just_polled_driver: bool) -> IdleAction;
    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    fn on_idle_preempted(&mut self, cx: &'cx Context, core: Box<Core>) -> ControlFlow<(), TurnStep>;
    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    fn on_shutdown(&mut self, cx: &'cx Context, core: Box<Core>) -> Option<Box<Core>>;
}

pub(super) struct PlainDriver;

impl<'cx> WorkerDriver<'cx> for PlainDriver {
    #[inline(always)]
    fn maintenance_action(&mut self, cx: &'cx Context, core: &Core) -> MaintenanceAction {
        if core.tick % cx.worker.handle.shared.config.event_interval == 0 {
            MaintenanceAction::ParkYield {
                wake_deferred: true,
            }
        } else {
            MaintenanceAction::Skip
        }
    }

    #[inline(always)]
    fn on_driver_yield(&mut self, _core: &Core) {}

    #[inline(always)]
    fn on_leave_active(&mut self) {}

    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    #[inline(always)]
    fn before_ready(&mut self, _cx: &'cx Context, core: Box<Core>) -> ControlFlow<(), TurnStep> {
        ControlFlow::Continue(TurnStep::Continue(core))
    }

    #[inline(always)]
    fn with_task_budget<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        coop::budget(|| f(self))
    }

    #[inline(always)]
    fn poll_once(
        &mut self,
        cx: &'cx Context,
        task: task::LocalNotified<Arc<Handle>>,
        task_schedule_latency: Option<Duration>,
        _is_demoted: bool,
    ) -> ControlFlow<(), (Box<Core>, PollStep)> {
        cx.poll_task(task, task_schedule_latency);
        // Check if we still have the core. If not, the core was stolen
        // by another worker.
        let mut core = match cx.core.borrow_mut().take() {
            Some(core) => core,
            None => {
                // In this case, we cannot call `reset_lifo_enabled()`
                // because the core was stolen. The stealer will handle
                // that at the top of `Context::run`
                return ControlFlow::Break(());
            }
        };
        core.stats.end_poll();
        ControlFlow::Continue((
            core,
            PollStep::Completed {
                allow_lifo: coop::has_budget_remaining(),
            },
        ))
    }

    #[inline(always)]
    fn idle_action(&mut self, _cx: &'cx Context, _just_polled_driver: bool) -> IdleAction {
        IdleAction::Park
    }

    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    #[inline(always)]
    fn on_idle_preempted(
        &mut self,
        _cx: &'cx Context,
        core: Box<Core>,
    ) -> ControlFlow<(), TurnStep> {
        ControlFlow::Continue(TurnStep::Continue(core))
    }

    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    #[inline(always)]
    fn on_shutdown(&mut self, _cx: &'cx Context, core: Box<Core>) -> Option<Box<Core>> {
        Some(core)
    }
}

impl Context {
    #[inline(always)]
    pub(super) fn poll_task(
        &self,
        task: task::LocalNotified<Arc<Handle>>,
        _task_schedule_latency: Option<Duration>,
    ) {
        #[cfg(tokio_unstable)]
        let task_meta = task.task_meta(_task_schedule_latency);

        #[cfg(tokio_unstable)]
        self.worker
            .handle
            .task_hooks
            .poll_start_callback(&task_meta);

        task.run();

        #[cfg(tokio_unstable)]
        self.worker.handle.task_hooks.poll_stop_callback(&task_meta);
    }
}
