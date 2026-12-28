//! Isolated preemptive `block_on` loop for `current_thread` driven by
//! [`preempt_sched::driver::TurnDriver`].

use super::super::{Context, Core, Handle};

use crate::loom::sync::Arc;
use crate::runtime::context;
use crate::runtime::preempt::{
    is_io_or_time_enabled, record_poll_step_metrics, TokioDemotedTurn, TokioExternalDemotedTurn,
    TokioReadyTurn, TokioResumeTurn, TokioTurnDriver,
};
use crate::runtime::scheduler::Defer;
use crate::runtime::task::{LocalNotified, Notified};
use crate::util::WakerRef;

use preempt_sched::driver::{PollStep, Turn};

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::Ordering::{Acquire, Release};
use std::task::Poll::{self, Pending, Ready};
use std::time::Duration;

/// Flushes any deferred wakers left behind when `CoreGuard` drops (e.g. if
/// `block_on` unwound mid-poll or while draining hard-suspended tasks) so tasks
/// are never stranded without a wakeup.
pub(in super::super) fn flush_deferred(defer: &Defer) {
    if !defer.is_empty() {
        if std::thread::panicking() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                defer.wake();
            }));
        } else {
            defer.wake();
        }
    }
}

enum PollOutput<'fut, F: Future> {
    Root(Pin<&'fut mut F>, Poll<F::Output>),
    Task,
}

enum ExternalDemotedOutcome<'fut, F: Future> {
    Polled(Box<Core>, PollStep<PollOutput<'fut, F>>, bool),
    Promoted(Box<Core>),
}

enum RootState<'fut, F> {
    Ready(Pin<&'fut mut F>),
    Demoted(Pin<&'fut mut F>),
    Suspended,
    InFlight,
}

impl<'fut, F: Future> RootState<'fut, F> {
    #[inline]
    fn is_ready(&self) -> bool {
        matches!(self, Self::Ready(_))
    }

    #[inline]
    fn is_demoted(&self) -> bool {
        matches!(self, Self::Demoted(_))
    }

    #[inline]
    fn is_suspended(&self) -> bool {
        matches!(self, Self::Suspended)
    }

    fn take_for_poll(&mut self) -> Pin<&'fut mut F> {
        match std::mem::replace(self, Self::InFlight) {
            Self::Ready(fut) | Self::Demoted(fut) => fut,
            Self::Suspended | Self::InFlight => unreachable!("root future not pollable"),
        }
    }

    fn promote(&mut self) {
        if let Self::Demoted(fut) = std::mem::replace(self, Self::InFlight) {
            *self = Self::Ready(fut);
        }
    }
}

fn run_spawned_task_closure<'fut, F: Future>(
    context: &Context,
    task: LocalNotified<Arc<Handle>>,
    task_schedule_latency: Option<Duration>,
) -> PollOutput<'fut, F> {
    crate::task::coop::budget(|| {
        #[cfg(tokio_unstable)]
        let task_meta = task.task_meta(task_schedule_latency);

        #[cfg(tokio_unstable)]
        context.handle.task_hooks.poll_start_callback(&task_meta);

        task.run();

        #[cfg(tokio_unstable)]
        context.handle.task_hooks.poll_stop_callback(&task_meta);
    });
    PollOutput::Task
}

struct BlockOnState<'ctx, 'w, 'fut, F: Future> {
    context: &'ctx Context,
    waker: &'w WakerRef<'ctx>,
    root: RootState<'fut, F>,
    /// Ensures spawned tasks cannot starve behind a self-yielding root future
    /// under tight demotion budgets.
    prefer_spawned: bool,
    poll_driver: bool,
}

impl<'ctx, 'w, 'fut, F: Future> BlockOnState<'ctx, 'w, 'fut, F>
where
    'ctx: 'w,
    'fut: 'w,
{
    #[inline]
    fn handle(&self) -> &'ctx Handle {
        &self.context.handle
    }

    #[inline]
    fn has_spawned_tasks(&self, core: &Core) -> bool {
        !core.tasks.is_empty() || !self.handle().shared.inject.is_empty()
    }

    #[inline]
    fn set_suspended_metric(&self, len: usize) {
        #[cfg(feature = "preempt-hard")]
        self.handle()
            .shared
            .worker_metrics
            .set_suspended_queue_depth(len);
        #[cfg(not(feature = "preempt-hard"))]
        let _ = len;
    }

    #[inline]
    fn record_soft_fallback(&self) {
        #[cfg(feature = "preempt-hard")]
        self.handle()
            .shared
            .worker_metrics
            .inc_hard_preempt_fallback_count();
    }

    fn finish_root_step(
        &mut self,
        core: &mut Core,
        step: PollStep<PollOutput<'fut, F>>,
        suspended_len: usize,
    ) -> Option<F::Output> {
        self.set_suspended_metric(suspended_len);
        if step.signaled() || step.is_suspended() {
            self.poll_driver = true;
        }
        record_poll_step_metrics(&step, &mut core.metrics);
        match step {
            PollStep::Completed {
                value: PollOutput::Root(fut, res),
                signaled,
                ..
            } => match res {
                Ready(v) => Some(v),
                Pending => {
                    let demoted = signaled && self.handle().shared.woken.load(Acquire);
                    self.root = if demoted {
                        RootState::Demoted(fut)
                    } else {
                        RootState::Ready(fut)
                    };
                    None
                }
            },
            PollStep::Completed {
                value: PollOutput::Task,
                ..
            } => unreachable!("root poll always returns PollOutput::Root"),
            PollStep::Suspended { .. } => {
                self.root = RootState::Suspended;
                None
            }
        }
    }

    fn poll_root_turn<'pw, 'slot>(
        &self,
        core: Box<Core>,
        mut fut: Pin<&'fut mut F>,
        turn: TokioReadyTurn<'_, 'w, 'pw, 'slot, PollOutput<'fut, F>, Arc<Handle>>,
    ) -> (Box<Core>, PollStep<PollOutput<'fut, F>>, bool) {
        let waker = self.waker;
        let handle = self.handle();
        let (core, (step, fallback)) = self.context.enter(core, || {
            let (step, fallback_err) = handle.shared.preempt.poll_ready_or_soft(
                turn,
                move || {
                    let mut cx = std::task::Context::from_waker(waker);
                    let res = crate::task::coop::budget(|| {
                        crate::loom::preempt::defer::poll_future(fut.as_mut(), &mut cx)
                    });
                    PollOutput::Root(fut, res)
                },
                move |output, signaled| {
                    signaled
                        && matches!(output, PollOutput::Root(_, Pending))
                        && handle.shared.woken.load(Acquire)
                },
            );
            (step, fallback_err.is_some())
        });
        (core, step, fallback)
    }

    fn poll_external_demoted_turn<'pw, 'slot>(
        &mut self,
        core: Box<Core>,
        turn: TokioExternalDemotedTurn<'_, 'w, 'pw, 'slot, PollOutput<'fut, F>, Arc<Handle>>,
    ) -> ExternalDemotedOutcome<'fut, F> {
        if !self.handle().reset_woken() {
            drop(turn);
            self.root.promote();
            return ExternalDemotedOutcome::Promoted(core);
        }

        self.prefer_spawned = true;
        let mut fut = self.root.take_for_poll();
        let waker = self.waker;
        let (core, (step, fallback)) = self.context.enter(core, || {
            let (step, fallback_err) = turn.poll_or_soft(move || {
                let mut cx = std::task::Context::from_waker(waker);
                let res = crate::task::coop::budget(|| {
                    crate::loom::preempt::defer::poll_future(fut.as_mut(), &mut cx)
                });
                PollOutput::Root(fut, res)
            });
            (step, fallback_err.is_some())
        });
        ExternalDemotedOutcome::Polled(core, step, fallback)
    }

    fn poll_task_turn<'pw, 'slot>(
        &self,
        mut core: Box<Core>,
        task: Notified<Arc<Handle>>,
        turn: TokioReadyTurn<'_, 'w, 'pw, 'slot, PollOutput<'fut, F>, Arc<Handle>>,
    ) -> (Box<Core>, PollStep<PollOutput<'fut, F>>, bool) {
        let task = self.handle().shared.owned.assert_owner(task);
        let schedule_latency_context = task
            .get_scheduled_at()
            .prepare(self.handle().shared.schedule_latency_start);
        let task_schedule_latency = core.metrics.start_poll(schedule_latency_context);
        let context = self.context;
        let (mut core, (step, fallback)) = context.enter(core, || {
            let scope = context::DemotionScope::enter();
            let (step, fallback_err) = context.handle.shared.preempt.poll_ready_task_or_soft(
                turn,
                task,
                move |task| run_spawned_task_closure(context, task, task_schedule_latency),
                |_, _| context::is_poll_demoted(),
            );
            let _ = scope.finish();
            (step, fallback_err.is_some())
        });
        core.metrics.end_poll();
        (core, step, fallback)
    }

    fn poll_demoted_turn<'pw, 'slot>(
        &self,
        mut core: Box<Core>,
        turn: TokioDemotedTurn<'_, 'w, 'pw, 'slot, PollOutput<'fut, F>, Arc<Handle>>,
    ) -> (Box<Core>, PollStep<PollOutput<'fut, F>>, bool) {
        let context = self.context;
        let schedule_latency_context = self
            .handle()
            .shared
            .preempt
            .demoted_scheduled_at(&turn)
            .prepare(self.handle().shared.schedule_latency_start);
        let task_schedule_latency = core.metrics.start_poll(schedule_latency_context);
        let (mut core, (step, fallback)) = context.enter(core, || {
            let scope = context::DemotionScope::enter();
            let (step, fallback_err) =
                context
                    .handle
                    .shared
                    .preempt
                    .poll_demoted_or_soft(turn, move |task| {
                        let task = context.handle.shared.owned.assert_owner(task);
                        run_spawned_task_closure(context, task, task_schedule_latency)
                    });
            let _ = scope.finish();
            (step, fallback_err.is_some())
        });
        core.metrics.end_poll();
        (core, step, fallback)
    }

    fn poll_resume_turn<'pw, 'slot>(
        &self,
        mut core: Box<Core>,
        turn: TokioResumeTurn<'_, 'w, 'pw, 'slot, PollOutput<'fut, F>, Arc<Handle>>,
        remaining_suspended: usize,
    ) -> (Box<Core>, PollStep<PollOutput<'fut, F>>) {
        self.set_suspended_metric(remaining_suspended);
        let track_task_poll = !self.root.is_suspended();
        if track_task_poll {
            let _ = core.metrics.start_poll(None);
        }
        let (mut core, step) = self.context.enter(core, || {
            let scope = context::DemotionScope::enter();
            let step = turn.resume();
            let _ = scope.finish();
            step
        });
        if track_task_poll {
            core.metrics.end_poll();
        }
        (core, step)
    }
}

struct PreemptBlockOn<'ctx, 'w, 'fut, 'pw, 'slot, F: Future> {
    state: BlockOnState<'ctx, 'w, 'fut, F>,
    driver: TokioTurnDriver<'w, 'pw, 'slot, PollOutput<'fut, F>, Arc<Handle>>,
}

impl<'ctx, 'w, 'fut, 'pw, 'slot, F: Future> PreemptBlockOn<'ctx, 'w, 'fut, 'pw, 'slot, F>
where
    'ctx: 'w,
    'fut: 'w,
{
    fn new(
        context: &'ctx Context,
        driver: TokioTurnDriver<'w, 'pw, 'slot, PollOutput<'fut, F>, Arc<Handle>>,
        future: Pin<&'fut mut F>,
        waker: &'w WakerRef<'ctx>,
    ) -> Self {
        Self {
            state: BlockOnState {
                context,
                waker,
                root: RootState::Ready(future),
                prefer_spawned: false,
                poll_driver: false,
            },
            driver,
        }
    }

    fn drive(
        context: &'ctx Context,
        driver: TokioTurnDriver<'w, 'pw, 'slot, PollOutput<'fut, F>, Arc<Handle>>,
        future: Pin<&'fut mut F>,
        waker: &'w WakerRef<'ctx>,
    ) -> (Box<Core>, Option<F::Output>) {
        #[cfg(feature = "preempt-hard")]
        let _reset_metric = ResetSuspendedMetric(&context.handle);
        let core = context.core.borrow_mut().take().expect("core missing");
        Self::new(context, driver, future, waker).run(core)
    }

    #[inline]
    fn handle(&self) -> &'ctx Handle {
        self.state.handle()
    }

    #[inline]
    fn has_driver_preempted(&self) -> bool {
        self.driver.has_suspended() || self.handle().shared.preempt.has_demoted()
    }

    #[inline]
    fn has_preempted(&self) -> bool {
        self.has_driver_preempted() || self.driver.has_external_demoted()
    }

    #[inline]
    fn can_poll_ready(&self) -> bool {
        self.driver.can_poll_ready()
    }

    #[inline]
    fn can_poll_root(&self, core: &Core) -> bool {
        self.state.root.is_ready()
            && !(self.state.prefer_spawned && self.state.has_spawned_tasks(core))
            && self.can_poll_ready()
    }

    #[inline]
    fn sync_local_work(&self, core: &Core) {
        self.driver.slot().set_local_work(
            !core.tasks.is_empty()
                || !self.state.context.defer.is_empty()
                || self.state.root.is_demoted(),
        );
    }

    #[inline]
    fn sync_suspended_metric(&self) {
        self.state.set_suspended_metric(self.driver.suspended_len());
    }

    fn yield_to_driver(&mut self, mut core: Box<Core>) -> Box<Core> {
        core.metrics.end_processing_scheduled_tasks();
        core = self.state.context.park_yield(core, self.handle());
        if is_io_or_time_enabled(&self.handle().driver) {
            self.driver.on_untracked_gap();
        }
        core.metrics.start_processing_scheduled_tasks();
        core
    }

    fn finish_root_step(
        &mut self,
        mut core: Box<Core>,
        step: PollStep<PollOutput<'fut, F>>,
        fallback: bool,
    ) -> (Box<Core>, Option<F::Output>) {
        if fallback {
            self.state.record_soft_fallback();
        }
        let suspended_len = self.driver.suspended_len();
        let out = self.state.finish_root_step(&mut core, step, suspended_len);
        self.driver
            .set_external_demoted(self.state.root.is_demoted());
        (core, out)
    }

    fn finish_external_demoted(
        &mut self,
        outcome: ExternalDemotedOutcome<'fut, F>,
    ) -> (Box<Core>, Option<F::Output>) {
        match outcome {
            ExternalDemotedOutcome::Polled(core, step, fallback) => {
                self.finish_root_step(core, step, fallback)
            }
            ExternalDemotedOutcome::Promoted(core) => {
                self.driver.set_external_demoted(false);
                (core, None)
            }
        }
    }

    fn finish_task_step(
        &mut self,
        mut core: Box<Core>,
        step: PollStep<PollOutput<'fut, F>>,
        fallback: bool,
    ) -> Box<Core> {
        if fallback {
            self.state.record_soft_fallback();
        }
        self.sync_suspended_metric();
        if step.signaled() || step.is_suspended() {
            self.state.poll_driver = true;
        }
        record_poll_step_metrics(&step, &mut core.metrics);
        core
    }

    fn finish_resume_step(
        &mut self,
        mut core: Box<Core>,
        step: PollStep<PollOutput<'fut, F>>,
    ) -> (Box<Core>, Option<F::Output>) {
        match step {
            PollStep::Completed {
                value: PollOutput::Root(fut, res),
                signaled,
                wall_elapsed,
                accounted_elapsed,
            } => self.finish_root_step(
                core,
                PollStep::Completed {
                    value: PollOutput::Root(fut, res),
                    signaled,
                    wall_elapsed,
                    accounted_elapsed,
                },
                false,
            ),
            other => {
                self.sync_suspended_metric();
                if other.signaled() || other.is_suspended() {
                    self.state.poll_driver = true;
                }
                record_poll_step_metrics(&other, &mut core.metrics);
                (core, None)
            }
        }
    }

    fn poll_ready_root(&mut self, core: Box<Core>) -> (Box<Core>, Option<F::Output>) {
        self.sync_local_work(&core);
        let has_preempted = self.has_preempted();
        let prev_suspended = self.driver.suspended_len();

        enum Outcome<'fut, F: Future> {
            Root(Box<Core>, PollStep<PollOutput<'fut, F>>, bool),
            Resume(Box<Core>, PollStep<PollOutput<'fut, F>>),
            Demoted(Box<Core>, PollStep<PollOutput<'fut, F>>, bool),
            Idle(Box<Core>),
        }

        let outcome = match self.driver.next_turn(true) {
            Turn::Ready(turn) => {
                self.state.prefer_spawned = has_preempted;
                let fut = self.state.root.take_for_poll();
                let (core, step, fallback) = self.state.poll_root_turn(core, fut, turn);
                Outcome::Root(core, step, fallback)
            }
            Turn::Resume(turn) => {
                // Re-arm `woken` so the root future is polled once the
                // preempted turn finishes.
                self.state.handle().shared.woken.store(true, Release);
                let (core, step) =
                    self.state
                        .poll_resume_turn(core, turn, prev_suspended.saturating_sub(1));
                Outcome::Resume(core, step)
            }
            Turn::Demoted(turn) => {
                self.state.handle().shared.woken.store(true, Release);
                let (core, step, fallback) = self.state.poll_demoted_turn(core, turn);
                Outcome::Demoted(core, step, fallback)
            }
            Turn::ExternalDemoted(_) => {
                unreachable!("ready root cannot be externally demoted")
            }
            Turn::Idle => Outcome::Idle(core),
        };

        match outcome {
            Outcome::Root(core, step, fallback) => self.finish_root_step(core, step, fallback),
            Outcome::Resume(core, step) => self.finish_resume_step(core, step),
            Outcome::Demoted(core, step, fallback) => {
                (self.finish_task_step(core, step, fallback), None)
            }
            Outcome::Idle(core) => (core, None),
        }
    }

    fn poll_ready_task(
        &mut self,
        task: Notified<Arc<Handle>>,
        mut core: Box<Core>,
    ) -> (Box<Core>, Option<F::Output>) {
        self.sync_local_work(&core);
        let prev_suspended = self.driver.suspended_len();

        enum Outcome<'fut, F: Future> {
            Task(Box<Core>, PollStep<PollOutput<'fut, F>>, bool),
            Resume(Box<Core>, PollStep<PollOutput<'fut, F>>),
            Demoted(Box<Core>, PollStep<PollOutput<'fut, F>>, bool),
            ExternalDemoted(ExternalDemotedOutcome<'fut, F>),
            Idle(Box<Core>),
        }

        let outcome = match self.driver.next_turn(true) {
            Turn::Ready(turn) => {
                self.state.prefer_spawned = false;
                let (core, step, fallback) = self.state.poll_task_turn(core, task, turn);
                Outcome::Task(core, step, fallback)
            }
            Turn::Resume(turn) => {
                core.tasks.push_front(task);
                let (core, step) =
                    self.state
                        .poll_resume_turn(core, turn, prev_suspended.saturating_sub(1));
                Outcome::Resume(core, step)
            }
            Turn::Demoted(turn) => {
                core.tasks.push_front(task);
                let (core, step, fallback) = self.state.poll_demoted_turn(core, turn);
                Outcome::Demoted(core, step, fallback)
            }
            Turn::ExternalDemoted(turn) => {
                core.tasks.push_front(task);
                Outcome::ExternalDemoted(self.state.poll_external_demoted_turn(core, turn))
            }
            Turn::Idle => {
                core.tasks.push_front(task);
                Outcome::Idle(core)
            }
        };

        match outcome {
            Outcome::Task(core, step, fallback) | Outcome::Demoted(core, step, fallback) => {
                (self.finish_task_step(core, step, fallback), None)
            }
            Outcome::Resume(core, step) => self.finish_resume_step(core, step),
            Outcome::ExternalDemoted(res) => self.finish_external_demoted(res),
            Outcome::Idle(core) => (core, None),
        }
    }

    fn run_next_preempted(&mut self, core: Box<Core>) -> (Box<Core>, Option<F::Output>) {
        self.sync_local_work(&core);
        let prev_suspended = self.driver.suspended_len();

        enum Outcome<'fut, F: Future> {
            Resume(Box<Core>, PollStep<PollOutput<'fut, F>>),
            Demoted(Box<Core>, PollStep<PollOutput<'fut, F>>, bool),
            ExternalDemoted(ExternalDemotedOutcome<'fut, F>),
            None(Box<Core>),
        }

        let outcome = match self.driver.next_turn(false) {
            Turn::Resume(turn) => {
                let (core, step) =
                    self.state
                        .poll_resume_turn(core, turn, prev_suspended.saturating_sub(1));
                Outcome::Resume(core, step)
            }
            Turn::Demoted(turn) => {
                let (core, step, fallback) = self.state.poll_demoted_turn(core, turn);
                Outcome::Demoted(core, step, fallback)
            }
            Turn::ExternalDemoted(turn) => {
                Outcome::ExternalDemoted(self.state.poll_external_demoted_turn(core, turn))
            }
            Turn::Ready(_) | Turn::Idle => Outcome::None(core),
        };

        match outcome {
            Outcome::Resume(core, step) => self.finish_resume_step(core, step),
            Outcome::Demoted(core, step, fallback) => {
                (self.finish_task_step(core, step, fallback), None)
            }
            Outcome::ExternalDemoted(res) => self.finish_external_demoted(res),
            Outcome::None(core) => (core, None),
        }
    }

    fn run(mut self, mut core: Box<Core>) -> (Box<Core>, Option<F::Output>) {
        let handle = self.handle();

        core.metrics.start_processing_scheduled_tasks();

        let out = 'outer: loop {
            if core.unhandled_panic {
                break None;
            }

            let mut just_polled_driver = false;
            if std::mem::replace(&mut self.state.poll_driver, false) {
                core = self.yield_to_driver(core);
                just_polled_driver = true;
            }

            if !self.state.has_spawned_tasks(&core) && !self.has_driver_preempted() {
                self.state.prefer_spawned = false;
            }

            if self.can_poll_root(&core) && handle.reset_woken() {
                just_polled_driver = false;
                let (c, maybe_out) = self.poll_ready_root(core);
                core = c;
                if let Some(v) = maybe_out {
                    break Some(v);
                }
            }

            for _ in 0..handle.shared.config.event_interval {
                if core.unhandled_panic {
                    break 'outer None;
                }

                if std::mem::replace(&mut self.state.poll_driver, false) {
                    core = self.yield_to_driver(core);
                    just_polled_driver = true;
                    if self.can_poll_root(&core) && handle.shared.woken.load(Acquire) {
                        continue 'outer;
                    }
                }

                if !self.can_poll_ready() {
                    just_polled_driver = false;
                    let (c, maybe_out) = self.run_next_preempted(core);
                    core = c;
                    if let Some(v) = maybe_out {
                        break 'outer Some(v);
                    }
                    continue;
                }

                core.tick();

                let task = match core.next_task(handle) {
                    Some(entry) => entry,
                    None => {
                        if !self.has_driver_preempted() {
                            self.state.prefer_spawned = false;
                        }
                        if self.has_preempted() {
                            if !just_polled_driver {
                                core = self.yield_to_driver(core);
                            }
                            just_polled_driver = false;

                            if self.can_poll_ready()
                                && ((self.can_poll_root(&core)
                                    && handle.shared.woken.load(Acquire))
                                    || !core.tasks.is_empty()
                                    || !handle.shared.inject.is_empty())
                            {
                                continue 'outer;
                            }

                            let (c, maybe_out) = self.run_next_preempted(core);
                            core = c;
                            if let Some(v) = maybe_out {
                                break 'outer Some(v);
                            }
                            continue;
                        }

                        self.driver.on_idle();
                        self.driver
                            .slot()
                            .set_local_work(!self.state.context.defer.is_empty());

                        core.metrics.end_processing_scheduled_tasks();

                        core = if self.state.context.has_pending_work(&core) {
                            self.state.context.park_yield(core, handle)
                        } else {
                            self.state.context.park(core, handle)
                        };

                        core.metrics.start_processing_scheduled_tasks();

                        continue 'outer;
                    }
                };

                just_polled_driver = false;
                let (c, maybe_out) = self.poll_ready_task(task, core);
                core = c;
                if let Some(v) = maybe_out {
                    break 'outer Some(v);
                }
            }

            self.state.poll_driver = false;
            core = self.yield_to_driver(core);
        };

        // Drain all remaining hard-suspended tasks with `core` installed in
        // `self.state.context.core` so tasks observe a valid scheduler context
        // and any spawned-task panic updates `core.unhandled_panic`.
        self.driver.on_idle();
        let driver = self.driver;
        let context = self.state.context;
        let (mut core, ()) = context.enter(core, || {
            drop(driver);
            context.defer.wake();
        });
        self.state.set_suspended_metric(0);

        let out = if core.unhandled_panic { None } else { out };
        core.submit_metrics(handle);
        (core, out)
    }
}

#[cfg(feature = "preempt-hard")]
struct ResetSuspendedMetric<'a>(&'a Handle);

#[cfg(feature = "preempt-hard")]
impl Drop for ResetSuspendedMetric<'_> {
    fn drop(&mut self) {
        self.0.shared.worker_metrics.set_suspended_queue_depth(0);
    }
}

impl Context {
    /// Drives `future` through the isolated preemptive `block_on` loop.
    pub(in super::super) fn block_on_preempt<'ctx, 'w, 'fut: 'w, F: Future>(
        &'ctx self,
        core: Box<Core>,
        future: Pin<&'fut mut F>,
        waker: &'w WakerRef<'ctx>,
    ) -> (Box<Core>, Option<F::Output>)
    where
        'ctx: 'w,
    {
        // Keep `core` stored in `self.core` across setup so any panic lets
        // `CoreGuard::drop` return `core` cleanly to `CurrentThread`.
        *self.core.borrow_mut() = Some(core);

        #[cfg(feature = "preempt-hard")]
        if context::has_outer_tls() {
            let _outer_tls_defer = crate::loom::preempt::defer::guard();
            return self
                .handle
                .shared
                .preempt
                .run_soft_worker(|driver| PreemptBlockOn::drive(self, driver, future, waker))
                .expect("preemption enabled checked by caller");
        }

        match self.handle.shared.preempt.run_worker(
            true,
            || {
                #[cfg(feature = "preempt-hard")]
                self.handle
                    .shared
                    .worker_metrics
                    .inc_hard_preempt_fallback_count();
            },
            |driver| PreemptBlockOn::drive(self, driver, future, waker),
        ) {
            Some(Ok(res)) => res,
            Some(Err(_)) => unreachable!("soft fallback enabled for current_thread::block_on"),
            None => unreachable!("preemption enabled checked by caller"),
        }
    }
}
