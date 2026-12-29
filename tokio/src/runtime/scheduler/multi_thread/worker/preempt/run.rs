//! Isolated preemptive worker loop for `multi_thread` driven by
//! [`preempt_sched::driver::WorkerSched`].

use super::super::super::park::HadDriver;
use super::super::{Context, Core, Handle, Notified, Worker, MAX_LIFO_POLLS_PER_TICK};
#[cfg(feature = "preempt-hard")]
use super::startup::StartupToken;

use crate::loom::sync::Arc;
use crate::runtime::context;
use crate::runtime::preempt::{
    is_io_or_time_enabled, record_poll_step_metrics, TokioDemotedTurn, TokioReadyGate,
    TokioReadyTurn, TokioResumeTurn, TokioWorkerSched,
};
use crate::runtime::task;
use crate::task::coop;

use preempt_sched::driver::{Action, PollDisposition, PollStep, WorkView};

use std::ops::ControlFlow;
use std::time::Duration;

struct CompletedPoll {
    budget: coop::Budget,
    soft_signaled: bool,
}

enum TurnOutcome {
    Polled(PollStep<coop::Budget>, bool),
    Resumed(PollStep<coop::Budget>),
    Idle(Box<Core>),
}

enum LoopStep {
    Turn(TurnOutcome),
    StealMiss(Box<Core>),
    ParkYield(Box<Core>),
    Parked(Box<Core>),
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

struct RunnerState<'cx> {
    cx: &'cx Context,
    budget: coop::Budget,
    poll_driver: bool,
}

impl<'cx> RunnerState<'cx> {
    #[inline]
    fn worker(&self) -> &'cx Worker {
        &self.cx.worker
    }

    #[inline]
    fn handle(&self) -> &'cx Handle {
        &self.cx.worker.handle
    }

    #[inline]
    fn has_ready_work(&self, core: &Core) -> bool {
        core.has_tasks() || !self.worker().inject().is_empty()
    }

    #[inline]
    fn set_suspended_metrics(&self, len: usize) {
        #[cfg(feature = "preempt-hard")]
        {
            self.cx.preempt.set_suspended_depth(len);
            if self.cx.preempt.is_attached() {
                self.handle().shared.worker_metrics[self.worker().index]
                    .set_suspended_queue_depth(len);
            }
        }
        #[cfg(not(feature = "preempt-hard"))]
        let _ = len;
    }

    #[inline]
    fn record_soft_fallback(&self) {
        #[cfg(feature = "preempt-hard")]
        self.handle().shared.worker_metrics[self.worker().index].inc_hard_preempt_fallback_count();
    }

    fn poll_ready_turn<'w, 'slot>(
        &self,
        turn: TokioReadyTurn<'_, 'cx, 'w, 'slot, coop::Budget, Arc<Handle>>,
        task: task::LocalNotified<Arc<Handle>>,
        task_schedule_latency: Option<Duration>,
    ) -> (PollStep<coop::Budget>, bool) {
        let cx = self.cx;
        let budget = self.budget;
        let _scope = context::DemotionScope::enter();
        let (step, fallback_err) = self.handle().shared.preempt.poll_ready_task_or_soft(
            turn,
            task,
            move |task| run_task_closure(cx, task, budget, task_schedule_latency),
            |_, _| PollDisposition::from_signaled(context::is_poll_demoted()),
        );
        (step, fallback_err.is_some())
    }

    fn poll_resume_turn<'w, 'slot>(
        &self,
        mut core: Box<Core>,
        turn: TokioResumeTurn<'_, 'cx, 'w, 'slot, coop::Budget, Arc<Handle>>,
        remaining_suspended: usize,
        wake_sibling: bool,
    ) -> PollStep<coop::Budget> {
        if let Some(lifo_task) = core.lifo_slot.take() {
            core.run_queue
                .push_back_or_overflow(lifo_task, self.handle(), &mut core.stats);
        }
        preempt::slot::set_local_work(core.has_tasks() || !self.cx.defer.is_empty());
        self.set_suspended_metrics(remaining_suspended);

        let has_extra_work = wake_sibling
            || self.has_ready_work(&core)
            || self.handle().shared.preempt.has_demoted();
        let _ = prepare_poll_frame(self.cx, core, None, has_extra_work);

        let _scope = context::DemotionScope::enter();
        turn.resume()
    }

    fn poll_demoted_turn<'w, 'slot>(
        &mut self,
        core: Box<Core>,
        turn: TokioDemotedTurn<'_, 'cx, 'w, 'slot, coop::Budget, Arc<Handle>>,
    ) -> (PollStep<coop::Budget>, bool) {
        let handle = self.handle();
        if handle.shared.preempt.has_demoted() {
            handle.notify_parked_local();
        }
        let schedule_latency_context = handle
            .shared
            .preempt
            .demoted_scheduled_at(&turn)
            .prepare(handle.shared.schedule_latency_start);
        let task_schedule_latency =
            prepare_poll_frame(self.cx, core, schedule_latency_context, false);

        self.budget = coop::Budget::preempt_initial();
        let cx = self.cx;
        let budget = self.budget;
        let _scope = context::DemotionScope::enter();
        let (step, fallback_err) = handle
            .shared
            .preempt
            .poll_demoted_or_soft(turn, move |task| {
                let task = cx.worker.handle.shared.owned.assert_owner(task);
                run_task_closure(cx, task, budget, task_schedule_latency)
            });
        (step, fallback_err.is_some())
    }
}

struct PreemptRunner<'cx, 'w, 'slot> {
    state: RunnerState<'cx>,
    sched: TokioWorkerSched<'cx, 'w, 'slot, coop::Budget, Arc<Handle>>,
}

impl<'cx, 'w, 'slot> PreemptRunner<'cx, 'w, 'slot> {
    fn new(
        cx: &'cx Context,
        sched: TokioWorkerSched<'cx, 'w, 'slot, coop::Budget, Arc<Handle>>,
    ) -> Self {
        #[cfg(feature = "preempt-fair")]
        cx.preempt
            .set_fair_worker_index(cx.worker.handle.shared.preempt.fair_worker_index(&sched));
        Self {
            state: RunnerState {
                cx,
                budget: coop::Budget::preempt_initial(),
                poll_driver: false,
            },
            sched,
        }
    }

    #[inline]
    fn worker(&self) -> &'cx Worker {
        self.state.worker()
    }

    #[inline]
    fn handle(&self) -> &'cx Handle {
        self.state.handle()
    }

    #[inline]
    fn has_preempted(&self) -> bool {
        self.sched.has_suspended() || self.handle().shared.preempt.has_demoted()
    }

    #[inline]
    fn sync_local_work(&self, core: &Core) {
        self.sched
            .slot()
            .set_local_work(core.has_tasks() || !self.state.cx.defer.is_empty());
    }

    #[inline]
    fn sync_suspended_metrics(&self) {
        self.state.set_suspended_metrics(self.sched.suspended_len());
    }

    fn on_driver_yield(&mut self, core: &Core) {
        if core.had_driver == HadDriver::Yes && is_io_or_time_enabled(&self.handle().driver) {
            self.sched.on_untracked_gap();
        }
    }

    fn poll_driver_yield(&mut self, mut core: Box<Core>) -> Box<Core> {
        core = self.state.cx.park_yield(core);
        self.on_driver_yield(&core);
        core.maintenance(self.worker());
        core
    }

    fn finish_poll(
        &mut self,
        step: PollStep<coop::Budget>,
    ) -> Option<(Box<Core>, Option<CompletedPoll>)> {
        self.sync_suspended_metrics();
        let Some(mut core) = self.state.cx.core.borrow_mut().take() else {
            self.sched.on_idle();
            return None;
        };
        if self.state.cx.preempt.take_reclaimed_handoff() {
            self.sync_local_work(&core);
            self.sched.resync_after_handoff();
            self.sync_suspended_metrics();
        }
        if step.signaled() || step.is_suspended() {
            self.state.poll_driver = true;
        }
        record_poll_step_metrics(&step, core.stats.metrics_batch_mut());
        let completed = match step {
            PollStep::Completed {
                value: budget,
                signaled,
                ..
            } => {
                if signaled && self.worker().inject().is_closed() {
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
        step: PollStep<coop::Budget>,
        fallback: bool,
    ) -> ControlFlow<(), (Box<Core>, Option<bool>)> {
        if fallback {
            self.state.record_soft_fallback();
        }

        let Some((core, completed)) = self.finish_poll(step) else {
            return ControlFlow::Break(());
        };
        let Some(completed) = completed else {
            return ControlFlow::Continue((core, None));
        };
        self.state.budget = completed.budget;
        let allow_lifo = !completed.soft_signaled
            && self.state.budget.preempt_has_remaining()
            && self.sched.allows_ready()
            && !self.sched.slot().is_requested();
        ControlFlow::Continue((core, Some(allow_lifo)))
    }

    fn finish_turn(&mut self, outcome: TurnOutcome) -> ControlFlow<(), Box<Core>> {
        match outcome {
            TurnOutcome::Polled(step, fallback) => {
                let (core, allow_lifo) = self.finish_ready_step(step, fallback)?;
                self.finish_lifo_chain(core, allow_lifo)
            }
            TurnOutcome::Resumed(step) => {
                let Some((mut core, _)) = self.finish_poll(step) else {
                    return ControlFlow::Break(());
                };
                self.state.cx.reset_lifo_enabled(&mut core);
                ControlFlow::Continue(core)
            }
            TurnOutcome::Idle(core) => ControlFlow::Continue(core),
        }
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
                core.run_queue
                    .push_back_or_overflow(task, self.handle(), &mut core.stats);
                self.state.cx.reset_lifo_enabled(&mut core);
                return ControlFlow::Continue(core);
            }

            let (step, fallback) = match self.sched.next_action(WorkView::shared(true, false)) {
                Action::PollSharedLocal(gate) | Action::PollThreadLocal(gate) => {
                    let handle = self.state.handle();
                    match handle.shared.preempt.admit_ready(gate, task) {
                        Ok((task, turn)) => {
                            lifo_polls += 1;
                            if lifo_polls >= MAX_LIFO_POLLS_PER_TICK {
                                core.lifo_enabled = false;
                            }
                            preempt::slot::set_local_work(
                                core.has_tasks() || !self.state.cx.defer.is_empty(),
                            );

                            let task = handle.shared.owned.assert_owner(task);
                            let schedule_latency_context = task
                                .get_scheduled_at()
                                .prepare(handle.shared.schedule_latency_start);
                            let task_schedule_latency =
                                core.stats.start_lifo_poll(schedule_latency_context);

                            *self.state.cx.core.borrow_mut() = Some(core);

                            self.state
                                .poll_ready_turn(turn, task, task_schedule_latency)
                        }
                        Err(()) => {
                            handle.notify_parked_local();
                            self.state.cx.reset_lifo_enabled(&mut core);
                            return ControlFlow::Continue(core);
                        }
                    }
                }
                other => {
                    drop(other);
                    core.run_queue.push_back_or_overflow(
                        task,
                        self.state.handle(),
                        &mut core.stats,
                    );
                    self.state.cx.reset_lifo_enabled(&mut core);
                    return ControlFlow::Continue(core);
                }
            };

            (core, allow_lifo) = self.finish_ready_step(step, fallback)?;
        }
    }

    fn run_ready_gate<'d>(
        state: &mut RunnerState<'cx>,
        gate: TokioReadyGate<'d, 'cx, 'w, 'slot, coop::Budget, Arc<Handle>>,
        task: Notified,
        core: Box<Core>,
    ) -> TurnOutcome {
        let handle = state.handle();
        match handle.shared.preempt.admit_ready(gate, task) {
            Ok((task, turn)) => {
                preempt::slot::set_local_work(core.has_tasks() || !state.cx.defer.is_empty());
                let task = handle.shared.owned.assert_owner(task);
                let schedule_latency_context = task
                    .get_scheduled_at()
                    .prepare(handle.shared.schedule_latency_start);
                let task_schedule_latency =
                    prepare_poll_frame(state.cx, core, schedule_latency_context, false);
                state.budget = coop::Budget::preempt_initial();
                let (step, fallback) = state.poll_ready_turn(turn, task, task_schedule_latency);
                TurnOutcome::Polled(step, fallback)
            }
            Err(()) => {
                handle.notify_parked_local();
                TurnOutcome::Idle(core)
            }
        }
    }

    fn run_next_preempted(&mut self, core: Box<Core>) -> ControlFlow<(), Box<Core>> {
        let prev_suspended = self.sched.suspended_len();

        let outcome = match self.sched.next_action(WorkView::IDLE) {
            Action::Resume { turn, wake_sibling } => {
                TurnOutcome::Resumed(self.state.poll_resume_turn(
                    core,
                    turn,
                    prev_suspended.saturating_sub(1),
                    wake_sibling,
                ))
            }
            Action::PollDemoted(turn) => {
                let (step, fallback) = self.state.poll_demoted_turn(core, turn);
                TurnOutcome::Polled(step, fallback)
            }
            Action::PollExternalDemoted(_) => {
                unreachable!("multi_thread does not use external demoted turns")
            }
            other => {
                drop(other);
                TurnOutcome::Idle(core)
            }
        };

        self.finish_turn(outcome)
    }

    fn park_worker(&mut self, core: Box<Core>) -> Box<Core> {
        if !self.state.cx.defer.is_empty() {
            self.sched.on_idle();
            self.sched.slot().set_local_work(true);
            return self.state.cx.park_yield(core);
        }
        match self.sched.next_action(WorkView::IDLE) {
            Action::Park(park_guard) => {
                let cx = self.state.cx;
                park_guard.park_local(move || cx.park(core))
            }
            other => {
                drop(other);
                core
            }
        }
    }

    fn run_loop(mut self, mut core: Box<Core>) -> ControlFlow<()> {
        self.state.cx.reset_lifo_enabled(&mut core);
        core.stats.start_processing_scheduled_tasks();

        while !core.is_shutdown {
            self.state.cx.assert_lifo_enabled_is_correct(&core);
            self.sync_local_work(&core);

            if core.is_traced {
                self.sched.on_idle();
                core = self.handle().trace_core(core);
            }

            core.tick();

            let due = core.tick % self.handle().shared.config.event_interval == 0;
            let preempt_requested = std::mem::replace(&mut self.state.poll_driver, false);
            let just_polled_driver = if due || preempt_requested {
                super::super::super::counters::inc_num_maintenance();
                core.stats.end_processing_scheduled_tasks();
                core = self.poll_driver_yield(core);
                core.stats.start_processing_scheduled_tasks();
                true
            } else {
                false
            };

            if core.is_shutdown || core.is_traced {
                self.sched.on_idle();
                continue;
            }

            let mut has_local_or_inject = self.state.has_ready_work(&core);
            if !has_local_or_inject
                && self.sched.has_suspended()
                && self.sched.allows_ready()
                && !just_polled_driver
            {
                // `WorkerSched::next_action` skips `Action::StealRemote` while
                // thread-pinned suspended stacks are queued, so poll the I/O,
                // timer, and deferred-task driver before falling back to
                // `Action::Resume` during an open ready window.
                core.stats.end_processing_scheduled_tasks();
                core = self.poll_driver_yield(core);
                core.stats.start_processing_scheduled_tasks();
                if core.is_shutdown || core.is_traced {
                    self.sched.on_idle();
                    continue;
                }
                has_local_or_inject = self.state.has_ready_work(&core);
            }
            let prev_suspended = self.sched.suspended_len();
            let view = WorkView::shared(has_local_or_inject, !has_local_or_inject);

            let step = match self.sched.next_action(view) {
                Action::PollSharedLocal(gate) | Action::PollThreadLocal(gate) => {
                    if let Some(task) = core.next_task(self.state.worker()) {
                        LoopStep::Turn(Self::run_ready_gate(&mut self.state, gate, task, core))
                    } else {
                        drop(gate);
                        LoopStep::Turn(TurnOutcome::Idle(core))
                    }
                }
                Action::StealRemote(gate) => {
                    core.stats.end_processing_scheduled_tasks();
                    if let Some(task) = core.steal_work(self.state.worker()) {
                        core.stats.start_processing_scheduled_tasks();
                        LoopStep::Turn(Self::run_ready_gate(&mut self.state, gate, task, core))
                    } else {
                        drop(gate);
                        LoopStep::StealMiss(core)
                    }
                }
                Action::Resume { turn, wake_sibling } => {
                    LoopStep::Turn(TurnOutcome::Resumed(self.state.poll_resume_turn(
                        core,
                        turn,
                        prev_suspended.saturating_sub(1),
                        wake_sibling,
                    )))
                }
                Action::PollDemoted(turn) => {
                    let (step, fallback) = self.state.poll_demoted_turn(core, turn);
                    LoopStep::Turn(TurnOutcome::Polled(step, fallback))
                }
                Action::PollExternalDemoted(_) => {
                    unreachable!("multi_thread does not use external demoted turns")
                }
                Action::Park(park_guard) => {
                    core.stats.end_processing_scheduled_tasks();
                    if !self.state.cx.defer.is_empty() {
                        drop(park_guard);
                        LoopStep::ParkYield(core)
                    } else {
                        let cx = self.state.cx;
                        LoopStep::Parked(park_guard.park_local(move || cx.park(core)))
                    }
                }
            };

            match step {
                LoopStep::Turn(outcome) => {
                    core = self.finish_turn(outcome)?;
                }
                LoopStep::StealMiss(mut c) => {
                    if self.has_preempted() {
                        if c.is_searching {
                            c.is_searching = false;
                            if self.handle().shared.idle.transition_worker_from_searching() {
                                self.handle().notify_if_work_pending();
                            }
                        }
                        if !just_polled_driver {
                            c = self.poll_driver_yield(c);
                        }
                        c.stats.start_processing_scheduled_tasks();
                        if c.is_shutdown || c.is_traced {
                            self.sched.on_idle();
                            core = c;
                            continue;
                        }
                        if self.state.has_ready_work(&c) && self.sched.allows_ready() {
                            core = c;
                            continue;
                        }
                        core = self.run_next_preempted(c)?;
                    } else {
                        core = self.park_worker(c);
                        core.stats.start_processing_scheduled_tasks();
                    }
                }
                LoopStep::ParkYield(c) => {
                    self.sched.on_idle();
                    self.sched.slot().set_local_work(true);
                    core = self.state.cx.park_yield(c);
                    core.stats.start_processing_scheduled_tasks();
                }
                LoopStep::Parked(c) => {
                    core = c;
                    core.stats.start_processing_scheduled_tasks();
                }
            }
        }

        // Drain any remaining hard-suspended tasks with `cx.core` installed
        // before shutting down `core`.
        self.sched.on_idle();
        *self.state.cx.core.borrow_mut() = Some(core);
        drop(self.sched);
        let core = self.state.cx.core.borrow_mut().take();
        self.state.set_suspended_metrics(0);

        let Some(mut core) = core else {
            return ControlFlow::Break(());
        };

        #[cfg(all(tokio_unstable, feature = "time"))]
        {
            match self.state.handle().timer_flavor {
                crate::runtime::TimerFlavor::Traditional => {}
                crate::runtime::TimerFlavor::Alternative => {
                    crate::runtime::scheduler::util::time_alt::shutdown_local_timers(
                        &mut core.time_context.wheel,
                        &mut core.time_context.canc_rx,
                        self.state.handle().take_remote_timers(),
                        &self.state.handle().driver,
                    );
                }
            }
        }

        core.pre_shutdown(self.state.worker());
        self.state.handle().shutdown_core(core);
        ControlFlow::Continue(())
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

impl Context {
    pub(in super::super) fn run_preempt(
        &self,
        core: Box<Core>,
        #[cfg(feature = "preempt-hard")] mut startup: Option<StartupToken>,
    ) {
        // `startup` is already in scope before `core_guard` so an unwind
        // restores `core` BEFORE dropping `startup`'s channel sender and
        // unblocking launch.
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
            |sched| {
                let _reset = ResetRunnerGuard(self);
                #[cfg(feature = "preempt-hard")]
                if let Some(token) = startup.take() {
                    token.notify_ready();
                }
                let core = core_guard.take();
                let _ = PreemptRunner::new(self, sched).run_loop(core);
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
