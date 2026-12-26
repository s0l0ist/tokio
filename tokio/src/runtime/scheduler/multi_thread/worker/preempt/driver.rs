use super::super::super::park::HadDriver;
use super::super::loop_driver::{IdleAction, MaintenanceAction, PollStep, TurnStep, WorkerDriver};
use super::super::{Context, Core, Handle, Worker};
use super::runner::{PreemptDriver, SuspendedWork};

use crate::loom::sync::Arc;
use crate::runtime::preempt::{NoLocalDemoted, StartupToken};
use crate::runtime::task;
use crate::task::coop;

use std::ops::ControlFlow;
use std::time::Duration;

impl<'cx> WorkerDriver<'cx> for PreemptDriver<'cx, '_, '_> {
    fn maintenance_action(&mut self, cx: &'cx Context, core: &Core) -> MaintenanceAction {
        let due = core.tick % cx.worker.handle.shared.config.event_interval == 0;
        let preempt_requested = self.turn.take_driver_poll_request();
        self.driver_poll.decide_maintenance(
            due,
            preempt_requested,
            self.has_ready_work(core),
            &cx.worker.handle,
            &cx.worker.handle.shared.preempt,
        )
    }

    fn on_driver_yield(&mut self, core: &Core) {
        if core.had_driver == HadDriver::Yes
            && self.cx.worker.handle.driver.is_io_or_time_enabled()
        {
            self.turn.on_untracked_gap();
        }
    }

    fn on_leave_active(&mut self) {
        self.turn.release_session();
    }

    fn before_ready(&mut self, _cx: &'cx Context, core: Box<Core>) -> ControlFlow<(), TurnStep> {
        if self.should_handoff_to_suspended(&core) {
            return ControlFlow::Continue(TurnStep::Handled(self.resume_next(core)?));
        }
        if self.should_run_preempted() {
            return self.next_preempted(core);
        }
        ControlFlow::Continue(TurnStep::Continue(core))
    }

    fn with_task_budget<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        self.budget = coop::Budget::initial();
        f(self)
    }

    fn poll_once(
        &mut self,
        cx: &'cx Context,
        task: task::LocalNotified<Arc<Handle>>,
        task_schedule_latency: Option<Duration>,
        is_demoted: bool,
    ) -> ControlFlow<(), (Box<Core>, PollStep)> {
        let budget = self.budget;
        let outcome = self.turn.run_task(
            task,
            is_demoted,
            false,
            move |task| {
                budget
                    .run_returning_remaining(|| cx.poll_task(task, task_schedule_latency))
                    .1
            },
            |task, group| SuspendedWork { task, group },
        );
        let Some((core, completed)) = self.finish_poll(outcome, is_demoted) else {
            return ControlFlow::Break(());
        };
        #[cfg(feature = "preempt-hard")]
        let Some(completed) = completed else {
            return ControlFlow::Continue((core, PollStep::Suspended));
        };
        #[cfg(not(feature = "preempt-hard"))]
        let completed = completed.expect("soft backend never suspends");
        self.budget = completed.budget;
        let allow_lifo = !completed.soft_signaled
            && self.budget.has_remaining()
            && !self.should_run_preempted()
            && !self.turn.gate_is_signaled();
        ControlFlow::Continue((core, PollStep::Completed { allow_lifo }))
    }

    fn idle_action(&mut self, cx: &'cx Context, just_polled_driver: bool) -> IdleAction {
        if !self.turn.has_preempted(&NoLocalDemoted) {
            self.turn.on_idle();
            return IdleAction::Park;
        }
        let poll_driver = !just_polled_driver
            && self.driver_poll.should_poll_before_preempted(
                &cx.worker.handle,
                &cx.worker.handle.shared.preempt,
            );
        IdleAction::RunPreempted { poll_driver }
    }

    fn on_idle_preempted(
        &mut self,
        _cx: &'cx Context,
        core: Box<Core>,
    ) -> ControlFlow<(), TurnStep> {
        if self.has_ready_work(&core)
            && !self.should_handoff_to_suspended(&core)
            && !self.should_run_preempted()
        {
            return ControlFlow::Continue(TurnStep::Handled(core));
        }

        self.next_preempted(core)
    }

    fn on_shutdown(&mut self, cx: &'cx Context, core: Box<Core>) -> Option<Box<Core>> {
        let mut core = Some(core);
        let _ = self.turn.drain_with(true, |worker, entry| {
            *cx.core.borrow_mut() = core.take();
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = worker.resume_uninterrupted(entry.task);
            }));
            match cx.core.borrow_mut().take() {
                Some(c) => {
                    core = Some(c);
                    ControlFlow::Continue(())
                }
                None => ControlFlow::Break(()),
            }
        });
        core
    }
}

impl Context {
    /// Drives `core` through [`Context::run_loop`] with [`PreemptDriver`] if
    /// preemption is configured on this runtime. Returns `Some(core)` when
    /// preemption is disabled so the caller runs [`PlainDriver`](super::super::PlainDriver).
    pub(in super::super) fn try_run_preempt(
        &self,
        core: Box<Core>,
        startup: StartupToken,
    ) -> Option<Box<Core>> {
        if !self.worker.handle.shared.preempt.is_enabled() {
            startup.notify_ready();
            return Some(core);
        }

        struct ResetHandoff<'a>(&'a Context);
        impl Drop for ResetHandoff<'_> {
            fn drop(&mut self) {
                self.0.preempt.reset_handoff();
            }
        }

        struct RestoreCoreOnUnwind<'a>(&'a Worker, Option<Box<Core>>);
        impl RestoreCoreOnUnwind<'_> {
            fn take(&mut self) -> Box<Core> {
                self.1.take().expect("core still guarded")
            }

            fn restore(&mut self) {
                if let Some(core) = self.1.take() {
                    self.0.core.set(core);
                }
            }
        }
        impl Drop for RestoreCoreOnUnwind<'_> {
            fn drop(&mut self) {
                self.restore();
            }
        }

        // Declare `startup` before `core_guard` so an unwind restores `core`
        // BEFORE dropping `startup`'s channel sender and unblocking launch.
        let allow_fallback = !startup.is_initial();
        let mut startup = Some(startup);
        let mut core_guard = RestoreCoreOnUnwind(&self.worker, Some(core));
        if let Some(Err(err)) = self.worker.handle.shared.preempt.enter_worker(
            allow_fallback,
            |turn, fell_back| {
                let _reset_handoff = ResetHandoff(self);
                #[cfg(feature = "preempt-hard")]
                if fell_back {
                    // Replacement worker spawned by `block_in_place`:
                    // degrade to soft preemption rather than abandoning
                    // `core`.
                    self.worker.handle.shared.worker_metrics[self.worker.index]
                        .inc_hard_preempt_fallback_count();
                }
                #[cfg(not(feature = "preempt-hard"))]
                let _ = fell_back;
                if let Some(token) = startup.take() {
                    token.notify_ready();
                }
                let core = core_guard.take();
                core.lifo_slot.sync_hint();
                let mut driver = PreemptDriver::new(self, turn);
                self.run_loop(core, &mut driver);
            },
        ) {
            core_guard.restore();
            if let Some(token) = startup.take() {
                token.notify_err(err);
            }
        }
        None
    }
}
