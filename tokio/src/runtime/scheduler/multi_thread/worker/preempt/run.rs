//! Isolated preemptive worker loop for `multi_thread` driven by
//! [`preempt_sched::driver::TurnDriver`].

#[cfg(feature = "preempt-hard")]
use super::startup::StartupToken;
use super::super::super::park::HadDriver;
use super::super::{Context, Core, Handle, Notified, Worker, MAX_LIFO_POLLS_PER_TICK};

use crate::loom::sync::Arc;
use crate::runtime::context;
use crate::runtime::preempt::{
    is_io_or_time_enabled, record_poll_step_metrics, TokioDemotedSource, TurnDriverVisitor,
};
use crate::runtime::task;
use crate::task::coop;

use preempt::worker::{Mode, PollError};
use preempt_sched::driver::{DemotedTurn, PollStep, ReadyTurn, ResumeTurn, Turn, TurnDriver};

use std::ops::ControlFlow;
use std::time::Duration;

struct CompletedPoll {
    budget: coop::Budget,
    soft_signaled: bool,
}

fn prepare_poll_frame(
    cx: &Context,
    mut core: Box<Core>,
    schedule_latency_context: Option<crate::runtime::metrics::ScheduleLatencyContext>,
    notify_if_extra_work: bool,
) -> Option<Duration> {
    let notified_parked_worker = core.transition_from_searching(&cx.worker);

    #[cfg(tokio_unstable)]
    let already_notified = if !notified_parked_worker
        && core.enable_eager_driver_handoff
        && core.had_driver == HadDriver::Yes
    {
        core.had_driver = HadDriver::No;
        cx.worker.handle.notify_parked_local();
        true
    } else {
        notified_parked_worker
    };
    #[cfg(not(tokio_unstable))]
    let already_notified = notified_parked_worker;

    if !already_notified && notify_if_extra_work {
        cx.worker.handle.notify_parked_local();
    }

    cx.assert_lifo_enabled_is_correct(&core);

    let task_schedule_latency = core.stats.start_poll(schedule_latency_context);
    *cx.core.borrow_mut() = Some(core);
    task_schedule_latency
}

fn run_task_closure(
    cx: &Context,
    task: task::LocalNotified<Arc<Handle>>,
    budget: coop::Budget,
    task_schedule_latency: Option<Duration>,
) -> coop::Budget {
    budget
        .run_returning_remaining(|| {
            #[cfg(tokio_unstable)]
            let task_meta = task.task_meta(task_schedule_latency);

            #[cfg(tokio_unstable)]
            cx.worker.handle.task_hooks.poll_start_callback(&task_meta);

            task.run();

            #[cfg(tokio_unstable)]
            cx.worker.handle.task_hooks.poll_stop_callback(&task_meta);
        })
        .1
}

fn try_poll_ready_turn<'cx, 'w, 'slot, M: Mode, D: TokioDemotedSource<Arc<Handle>>>(
    cx: &'cx Context,
    budget: coop::Budget,
    turn: ReadyTurn<'_, 'cx, 'w, 'slot, coop::Budget, M, D>,
    task: task::LocalNotified<Arc<Handle>>,
    task_schedule_latency: Option<Duration>,
) -> Result<PollStep<coop::Budget>, PollError<M::Error, impl FnOnce() -> coop::Budget + 'cx>> {
    let group = D::group_for_task(&task);
    let scope = context::DemotionScope::enter();
    let res = D::poll_ready(
        turn,
        group.as_ref(),
        move || run_task_closure(cx, task, budget, task_schedule_latency),
        |_, _| context::is_poll_demoted(),
    );
    let _ = scope.finish();
    res
}

struct RunnerState<'cx> {
    cx: &'cx Context,
    budget: coop::Budget,
    poll_driver: bool,
}

impl<'cx> RunnerState<'cx> {
    #[inline]
    fn has_ready_work(&self, core: &Core) -> bool {
        core.has_tasks() || !self.cx.worker.inject().is_empty()
    }

    #[inline]
    fn set_suspended_metrics(&self, len: usize) {
        #[cfg(feature = "preempt-hard")]
        {
            self.cx.preempt.set_suspended_depth(len);
            if self.cx.preempt.is_attached() {
                self.cx.worker.handle.shared.worker_metrics[self.cx.worker.index]
                    .set_suspended_queue_depth(len);
            }
        }
        #[cfg(not(feature = "preempt-hard"))]
        let _ = len;
    }

    #[inline]
    fn record_soft_fallback(&self) {
        #[cfg(feature = "preempt-hard")]
        self.cx.worker.handle.shared.worker_metrics[self.cx.worker.index]
            .inc_hard_preempt_fallback_count();
    }

    fn poll_resume_turn<'w, 'slot, M: Mode, D: TokioDemotedSource<Arc<Handle>>>(
        &self,
        mut core: Box<Core>,
        turn: ResumeTurn<'_, 'cx, 'w, 'slot, coop::Budget, M, D>,
        remaining_suspended: usize,
    ) -> PollStep<coop::Budget> {
        if let Some(lifo_task) = core.lifo_slot.take() {
            core.run_queue.push_back_or_overflow(
                lifo_task,
                &*self.cx.worker.handle,
                &mut core.stats,
            );
        }
        preempt::slot::set_local_work(core.has_tasks() || !self.cx.defer.is_empty());
        self.set_suspended_metrics(remaining_suspended);

        let has_extra_work = core.has_tasks()
            || !self.cx.worker.inject().is_empty()
            || self.cx.worker.handle.shared.preempt.has_demoted();
        let _ = prepare_poll_frame(self.cx, core, None, has_extra_work);

        let scope = context::DemotionScope::enter();
        let step = turn.resume();
        let _ = scope.finish();
        step
    }

    fn poll_demoted_turn<'w, 'slot, M: Mode, D: TokioDemotedSource<Arc<Handle>>>(
        &mut self,
        core: Box<Core>,
        turn: DemotedTurn<'_, 'cx, 'w, 'slot, coop::Budget, M, D>,
    ) -> (PollStep<coop::Budget>, bool) {
        if self.cx.worker.handle.shared.preempt.has_demoted() {
            self.cx.worker.handle.notify_parked_local();
        }
        let schedule_latency_context = D::demoted_scheduled_at(&turn)
            .prepare(self.cx.worker.handle.shared.schedule_latency_start);
        let task_schedule_latency =
            prepare_poll_frame(self.cx, core, schedule_latency_context, false);

        self.budget = coop::Budget::preempt_initial();
        let cx = self.cx;
        let budget = self.budget;
        let scope = context::DemotionScope::enter();
        let (step, fallback_err) = D::poll_demoted_or_soft(turn, move |task| {
            let task = cx.worker.handle.shared.owned.assert_owner(task);
            run_task_closure(cx, task, budget, task_schedule_latency)
        });
        let _ = scope.finish();
        (step, fallback_err.is_some())
    }
}

struct PreemptRunner<'cx, 'w, 'slot, M: Mode, D: TokioDemotedSource<Arc<Handle>>> {
    state: RunnerState<'cx>,
    driver: TurnDriver<'cx, 'w, 'slot, coop::Budget, M, D>,
}

impl<'cx, 'w, 'slot, M: Mode, D: TokioDemotedSource<Arc<Handle>>>
    PreemptRunner<'cx, 'w, 'slot, M, D>
{
    fn new(cx: &'cx Context, driver: TurnDriver<'cx, 'w, 'slot, coop::Budget, M, D>) -> Self {
        #[cfg(feature = "preempt-fair")]
        cx.preempt
            .set_fair_worker_index(D::fair_worker_index(&driver));
        Self {
            state: RunnerState {
                cx,
                budget: coop::Budget::preempt_initial(),
                poll_driver: false,
            },
            driver,
        }
    }

    #[inline]
    fn has_preempted(&self) -> bool {
        self.driver.has_suspended() || self.state.cx.worker.handle.shared.preempt.has_demoted()
    }

    #[inline]
    fn should_handoff_to_suspended(&self, core: &Core) -> bool {
        self.driver.has_suspended()
            && self.state.has_ready_work(core)
            && self
                .state
                .cx
                .worker
                .handle
                .shared
                .idle
                .has_available_sibling(core.is_searching)
    }

    #[inline]
    fn sync_local_work(&self, core: &Core) {
        self.driver
            .slot()
            .set_local_work(core.has_tasks() || !self.state.cx.defer.is_empty());
    }

    #[inline]
    fn sync_suspended_metrics(&self) {
        self.state.set_suspended_metrics(self.driver.suspended_len());
    }

    fn on_driver_yield(&mut self, core: &Core) {
        if core.had_driver == HadDriver::Yes
            && is_io_or_time_enabled(&self.state.cx.worker.handle.driver)
        {
            self.driver.on_untracked_gap();
        }
    }

    fn finish_poll(
        &mut self,
        step: PollStep<coop::Budget>,
    ) -> Option<(Box<Core>, Option<CompletedPoll>)> {
        self.sync_suspended_metrics();
        let Some(mut core) = self.state.cx.core.borrow_mut().take() else {
            self.driver.on_idle();
            return None;
        };
        if self.state.cx.preempt.take_reclaimed_handoff() {
            self.sync_local_work(&core);
            self.driver.on_untracked_gap();
            self.sync_suspended_metrics();
        }
        if step.signaled() || step.is_suspended() {
            self.state.poll_driver = true;
        }
        record_poll_step_metrics(&step, &mut core.stats);
        let completed = match step {
            PollStep::Completed {
                value: budget,
                signaled,
                ..
            } => {
                if signaled && self.state.cx.worker.inject().is_closed() {
                    core.is_shutdown = true;
                }
                Some(CompletedPoll {
                    budget,
                    soft_signaled: signaled,
                })
            }
            PollStep::Suspended { .. } => None,
        };
        core.stats.end_poll();
        Some((core, completed))
    }

    fn finish_ready_step(
        &mut self,
        res: Result<
            PollStep<coop::Budget>,
            PollError<M::Error, impl FnOnce() -> coop::Budget + 'cx>,
        >,
    ) -> ControlFlow<(), (Box<Core>, Option<bool>)> {
        let step = match res {
            Ok(step) => step,
            Err(err) => {
                let (_, f) = err.into_parts();
                self.state.record_soft_fallback();
                let scope = context::DemotionScope::enter();
                let (value, signaled) = self.driver.slot().poll_soft(f);
                let _ = scope.finish();
                self.driver.on_untracked_gap();
                PollStep::Completed {
                    value,
                    signaled,
                    wall_elapsed: Duration::ZERO,
                    accounted_elapsed: Duration::ZERO,
                }
            }
        };

        let Some((core, completed)) = self.finish_poll(step) else {
            return ControlFlow::Break(());
        };
        let Some(completed) = completed else {
            return ControlFlow::Continue((core, None));
        };
        self.state.budget = completed.budget;
        let allow_lifo = !completed.soft_signaled
            && self.state.budget.preempt_has_remaining()
            && self.driver.can_poll_ready()
            && !self.driver.slot().is_requested();
        ControlFlow::Continue((core, Some(allow_lifo)))
    }

    fn finish_resume_step(&mut self, step: PollStep<coop::Budget>) -> ControlFlow<(), Box<Core>> {
        let Some((mut core, _)) = self.finish_poll(step) else {
            return ControlFlow::Break(());
        };
        self.state.cx.reset_lifo_enabled(&mut core);
        ControlFlow::Continue(core)
    }

    fn finish_demoted_step(
        &mut self,
        step: PollStep<coop::Budget>,
        fallback: bool,
    ) -> ControlFlow<(), Box<Core>> {
        if fallback {
            self.state.record_soft_fallback();
        }
        let Some((core, completed)) = self.finish_poll(step) else {
            return ControlFlow::Break(());
        };
        let allow_lifo = completed.map(|c| {
            self.state.budget = c.budget;
            !c.soft_signaled
                && self.state.budget.preempt_has_remaining()
                && self.driver.can_poll_ready()
                && !self.driver.slot().is_requested()
        });
        self.finish_lifo_chain(core, allow_lifo)
    }

    fn finish_lifo_chain(
        &mut self,
        mut core: Box<Core>,
        mut allow_lifo: Option<bool>,
    ) -> ControlFlow<(), Box<Core>> {
        let mut lifo_polls = 0;

        loop {
            let Some(allow_lifo_flag) = allow_lifo else {
                self.state.cx.reset_lifo_enabled(&mut core);
                return ControlFlow::Continue(core);
            };

            let task = match core.lifo_slot.take() {
                Some(task) => {
                    self.sync_local_work(&core);
                    task
                }
                None => {
                    self.state.cx.reset_lifo_enabled(&mut core);
                    return ControlFlow::Continue(core);
                }
            };

            if !allow_lifo_flag {
                core.run_queue.push_back_or_overflow(
                    task,
                    &*self.state.cx.worker.handle,
                    &mut core.stats,
                );
                self.state.cx.reset_lifo_enabled(&mut core);
                return ControlFlow::Continue(core);
            }

            let res = match self.driver.next_turn(true) {
                Turn::Ready(turn) => {
                    lifo_polls += 1;
                    if lifo_polls >= MAX_LIFO_POLLS_PER_TICK {
                        core.lifo_enabled = false;
                    }

                    let task = self.state.cx.worker.handle.shared.owned.assert_owner(task);
                    let schedule_latency_context = task
                        .get_scheduled_at()
                        .prepare(self.state.cx.worker.handle.shared.schedule_latency_start);
                    let task_schedule_latency =
                        core.stats.start_lifo_poll(schedule_latency_context);

                    *self.state.cx.core.borrow_mut() = Some(core);

                    try_poll_ready_turn(
                        self.state.cx,
                        self.state.budget,
                        turn,
                        task,
                        task_schedule_latency,
                    )
                }
                other => {
                    drop(other);
                    core.run_queue.push_back_or_overflow(
                        task,
                        &*self.state.cx.worker.handle,
                        &mut core.stats,
                    );
                    self.state.cx.reset_lifo_enabled(&mut core);
                    return ControlFlow::Continue(core);
                }
            };

            (core, allow_lifo) = self.finish_ready_step(res)?;
        }
    }

    fn run_ready_task(
        &mut self,
        task: Notified,
        mut core: Box<Core>,
    ) -> ControlFlow<(), Box<Core>> {
        self.sync_local_work(&core);
        let prev_suspended = self.driver.suspended_len();

        enum Outcome<F, E> {
            Ready(Result<PollStep<coop::Budget>, PollError<E, F>>),
            Resume(PollStep<coop::Budget>),
            Demoted(PollStep<coop::Budget>, bool),
            Idle(Box<Core>),
        }

        let outcome = match self.driver.next_turn(true) {
            Turn::Ready(turn) => {
                let task = self.state.cx.worker.handle.shared.owned.assert_owner(task);
                let schedule_latency_context = task
                    .get_scheduled_at()
                    .prepare(self.state.cx.worker.handle.shared.schedule_latency_start);
                let task_schedule_latency =
                    prepare_poll_frame(self.state.cx, core, schedule_latency_context, false);
                self.state.budget = coop::Budget::preempt_initial();
                Outcome::Ready(try_poll_ready_turn(
                    self.state.cx,
                    self.state.budget,
                    turn,
                    task,
                    task_schedule_latency,
                ))
            }
            Turn::Resume(turn) => {
                core.run_queue.push_back_or_overflow(
                    task,
                    &*self.state.cx.worker.handle,
                    &mut core.stats,
                );
                Outcome::Resume(self.state.poll_resume_turn(
                    core,
                    turn,
                    prev_suspended.saturating_sub(1),
                ))
            }
            Turn::Demoted(turn) => {
                core.run_queue.push_back_or_overflow(
                    task,
                    &*self.state.cx.worker.handle,
                    &mut core.stats,
                );
                let (step, fallback) = self.state.poll_demoted_turn(core, turn);
                Outcome::Demoted(step, fallback)
            }
            Turn::Idle => {
                core.run_queue.push_back_or_overflow(
                    task,
                    &*self.state.cx.worker.handle,
                    &mut core.stats,
                );
                Outcome::Idle(core)
            }
        };

        match outcome {
            Outcome::Ready(res) => {
                let (core, allow_lifo) = self.finish_ready_step(res)?;
                self.finish_lifo_chain(core, allow_lifo)
            }
            Outcome::Resume(step) => self.finish_resume_step(step),
            Outcome::Demoted(step, fallback) => self.finish_demoted_step(step, fallback),
            Outcome::Idle(core) => ControlFlow::Continue(core),
        }
    }

    fn run_next_preempted(&mut self, core: Box<Core>) -> ControlFlow<(), Box<Core>> {
        self.sync_local_work(&core);
        let prev_suspended = self.driver.suspended_len();

        enum Outcome {
            Resume(PollStep<coop::Budget>),
            Demoted(PollStep<coop::Budget>, bool),
            None(Box<Core>),
        }

        let outcome = match self.driver.next_turn(false) {
            Turn::Resume(turn) => Outcome::Resume(self.state.poll_resume_turn(
                core,
                turn,
                prev_suspended.saturating_sub(1),
            )),
            Turn::Demoted(turn) => {
                let (step, fallback) = self.state.poll_demoted_turn(core, turn);
                Outcome::Demoted(step, fallback)
            }
            Turn::Ready(_) | Turn::Idle => Outcome::None(core),
        };

        match outcome {
            Outcome::Resume(step) => self.finish_resume_step(step),
            Outcome::Demoted(step, fallback) => self.finish_demoted_step(step, fallback),
            Outcome::None(core) => ControlFlow::Continue(core),
        }
    }

    fn run_loop(mut self, mut core: Box<Core>) {
        self.state.cx.reset_lifo_enabled(&mut core);
        core.stats.start_processing_scheduled_tasks();

        while !core.is_shutdown {
            self.state.cx.assert_lifo_enabled_is_correct(&core);
            self.sync_local_work(&core);

            if core.is_traced {
                self.driver.on_idle();
                core = self.state.cx.worker.handle.trace_core(core);
            }

            core.tick();

            let due = core.tick % self.state.cx.worker.handle.shared.config.event_interval == 0;
            let preempt_requested = std::mem::replace(&mut self.state.poll_driver, false);
            let just_polled_driver = if due || preempt_requested {
                super::super::super::counters::inc_num_maintenance();
                core.stats.end_processing_scheduled_tasks();
                core = self.state.cx.park_yield(core);
                self.on_driver_yield(&core);
                core.maintenance(&self.state.cx.worker);
                core.stats.start_processing_scheduled_tasks();
                true
            } else {
                false
            };

            if core.is_shutdown || core.is_traced {
                self.driver.on_idle();
                continue;
            }

            if self.should_handoff_to_suspended(&core) || !self.driver.can_poll_ready() {
                core = match self.run_next_preempted(core) {
                    ControlFlow::Continue(c) => c,
                    ControlFlow::Break(()) => return,
                };
                continue;
            }

            if let Some(task) = core.next_task(&self.state.cx.worker) {
                core = match self.run_ready_task(task, core) {
                    ControlFlow::Continue(c) => c,
                    ControlFlow::Break(()) => return,
                };
                continue;
            }

            core.stats.end_processing_scheduled_tasks();

            if let Some(task) = core.steal_work(&self.state.cx.worker) {
                core.stats.start_processing_scheduled_tasks();
                core = match self.run_ready_task(task, core) {
                    ControlFlow::Continue(c) => c,
                    ControlFlow::Break(()) => return,
                };
            } else if self.has_preempted() {
                if core.is_searching {
                    core.is_searching = false;
                    if self
                        .state
                        .cx
                        .worker
                        .handle
                        .shared
                        .idle
                        .transition_worker_from_searching()
                    {
                        self.state.cx.worker.handle.notify_if_work_pending();
                    }
                }

                if !just_polled_driver {
                    core = self.state.cx.park_yield(core);
                    self.on_driver_yield(&core);
                    core.maintenance(&self.state.cx.worker);
                }
                core.stats.start_processing_scheduled_tasks();

                if core.is_shutdown || core.is_traced {
                    self.driver.on_idle();
                    continue;
                }

                if self.state.has_ready_work(&core)
                    && !self.should_handoff_to_suspended(&core)
                    && self.driver.can_poll_ready()
                {
                    continue;
                }

                core = match self.run_next_preempted(core) {
                    ControlFlow::Continue(c) => c,
                    ControlFlow::Break(()) => return,
                };
            } else {
                self.driver.on_idle();
                self.driver
                    .slot()
                    .set_local_work(!self.state.cx.defer.is_empty());
                core = if !self.state.cx.defer.is_empty() {
                    self.state.cx.park_yield(core)
                } else {
                    self.state.cx.park(core)
                };
                core.stats.start_processing_scheduled_tasks();
            }
        }

        // Drain any remaining hard-suspended tasks with `cx.core` installed
        // before shutting down `core`.
        self.driver.on_idle();
        *self.state.cx.core.borrow_mut() = Some(core);
        drop(self.driver);
        let core = self.state.cx.core.borrow_mut().take();
        self.state.set_suspended_metrics(0);

        let Some(mut core) = core else {
            return;
        };

        #[cfg(all(tokio_unstable, feature = "time"))]
        {
            match self.state.cx.worker.handle.timer_flavor {
                crate::runtime::TimerFlavor::Traditional => {}
                crate::runtime::TimerFlavor::Alternative => {
                    crate::runtime::scheduler::util::time_alt::shutdown_local_timers(
                        &mut core.time_context.wheel,
                        &mut core.time_context.canc_rx,
                        self.state.cx.worker.handle.take_remote_timers(),
                        &self.state.cx.worker.handle.driver,
                    );
                }
            }
        }

        core.pre_shutdown(&self.state.cx.worker);
        self.state.cx.worker.handle.shutdown_core(core);
    }
}

struct ResetRunnerGuard<'a>(&'a Context);

impl Drop for ResetRunnerGuard<'_> {
    fn drop(&mut self) {
        #[cfg(feature = "preempt-hard")]
        if self.0.preempt.is_attached() {
            self.0.worker.handle.shared.worker_metrics[self.0.worker.index]
                .set_suspended_queue_depth(0);
        }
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

struct WorkerVisitor<'cx, 'guard> {
    cx: &'cx Context,
    core_guard: &'guard mut RestoreCoreOnUnwind<'cx>,
    #[cfg(feature = "preempt-hard")]
    startup: &'guard mut Option<StartupToken>,
}

impl<'cx> TurnDriverVisitor<'cx, coop::Budget, Arc<Handle>> for WorkerVisitor<'cx, '_> {
    type Output = ();

    fn visit<'w, 'slot, M, D>(self, driver: TurnDriver<'cx, 'w, 'slot, coop::Budget, M, D>)
    where
        M: Mode,
        D: TokioDemotedSource<Arc<Handle>>,
    {
        let _reset = ResetRunnerGuard(self.cx);
        #[cfg(feature = "preempt-hard")]
        if let Some(token) = self.startup.take() {
            token.notify_ready();
        }
        let core = self.core_guard.take();
        let runner = PreemptRunner::new(self.cx, driver);
        runner.run_loop(core);
    }
}

impl Context {
    pub(in super::super) fn run_preempt(&self, core: Box<Core>) {
        // Declare `startup` before `core_guard` so an unwind restores `core`
        // BEFORE dropping `startup`'s channel sender and unblocking launch.
        #[cfg(feature = "preempt-hard")]
        let mut startup = StartupToken::take_current();
        #[cfg(feature = "preempt-hard")]
        let is_initial = startup.is_some();
        #[cfg(not(feature = "preempt-hard"))]
        let is_initial = false;

        let mut core_guard = RestoreCoreOnUnwind(&self.worker, Some(core));
        #[cfg(feature = "preempt-hard")]
        let idx = self.worker.index;

        let res = self.worker.handle.shared.preempt.run_worker(
            !is_initial,
            || {
                #[cfg(feature = "preempt-hard")]
                self.worker.handle.shared.worker_metrics[idx].inc_hard_preempt_fallback_count();
            },
            WorkerVisitor {
                cx: self,
                core_guard: &mut core_guard,
                #[cfg(feature = "preempt-hard")]
                startup: &mut startup,
            },
        );

        #[cfg(feature = "preempt-hard")]
        if let Some(Err(err)) = res {
            core_guard.restore();
            if let Some(token) = startup.take() {
                token.notify_err(std::io::Error::from(err));
            }
        }
        #[cfg(not(feature = "preempt-hard"))]
        let _ = res;
    }
}
