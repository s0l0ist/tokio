//! Isolated preemptive `block_on` loop for `current_thread` driven by
//! [`preempt_sched::driver::TurnDriver`].

use super::super::{Context, Core, Handle};

use crate::loom::sync::Arc;
use crate::runtime::context;
use crate::runtime::preempt::{
    is_io_or_time_enabled, record_poll_step_metrics, TokioDemotedSource, TurnDriverVisitor,
};
use crate::runtime::scheduler::Defer;
use crate::runtime::task::{LocalNotified, Notified};
use crate::util::WakerRef;

use preempt::worker::{Mode, PollError};
use preempt_sched::driver::{DemotedTurn, PollStep, ReadyTurn, ResumeTurn, Turn, TurnDriver};
use preempt_sched::pacer::DemotionBudget;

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

type CorePollResult<'fut, F, E, Fn> =
    (Box<Core>, Result<PollStep<PollOutput<'fut, F>>, PollError<E, Fn>>);
type DemotedRootResult<T> = Result<(Box<Core>, Option<T>), Box<Core>>;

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

/// Tracks ready-poll budget while `block_on`'s root future is soft-demoted so
/// spawned ready work cannot starve a soft-preempted root future even when no
/// spawned tasks are demoted or suspended.
struct RootDemotion {
    budget: DemotionBudget,
    ready_polls: usize,
    active: bool,
}

impl RootDemotion {
    fn new(budget: DemotionBudget) -> Self {
        Self {
            budget,
            ready_polls: 0,
            active: false,
        }
    }

    fn record_ready(&mut self, root_demoted: bool, elapsed: Duration) {
        if root_demoted {
            self.ready_polls = self.ready_polls.saturating_add(1);
            self.active = true;
            self.budget.record_ready(elapsed);
        } else if self.active {
            self.ready_polls = 0;
            self.active = self.budget.on_uncontested_ready(elapsed);
        }
    }

    fn should_run(&self, root_demoted: bool) -> bool {
        root_demoted && self.ready_polls > 0 && self.budget.is_exhausted()
    }

    fn on_root_preempted(&mut self, elapsed: Duration) {
        self.ready_polls = 0;
        self.active = true;
        self.budget.on_preempted_turn(elapsed);
    }

    fn reset(&mut self) {
        self.ready_polls = 0;
        self.active = false;
        self.budget.reset();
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
    root_demotion: RootDemotion,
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
        is_preempted_turn: bool,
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
                wall_elapsed,
                ..
            } => match res {
                Ready(v) => {
                    self.root_demotion.reset();
                    Some(v)
                }
                Pending => {
                    let demoted = signaled && self.handle().shared.woken.load(Acquire);
                    if demoted {
                        self.root = RootState::Demoted(fut);
                        self.root_demotion.on_root_preempted(wall_elapsed);
                    } else {
                        self.root = RootState::Ready(fut);
                        if is_preempted_turn {
                            self.root_demotion.reset();
                        } else {
                            self.root_demotion.record_ready(false, wall_elapsed);
                        }
                    }
                    None
                }
            },
            PollStep::Completed {
                value: PollOutput::Task,
                ..
            } => unreachable!("root poll always returns PollOutput::Root"),
            PollStep::Suspended { .. } => {
                self.root = RootState::Suspended;
                self.root_demotion.reset();
                None
            }
        }
    }

    fn try_poll_root_turn<'pw, 'slot, M: Mode, D: TokioDemotedSource<Arc<Handle>>>(
        &mut self,
        core: Box<Core>,
        mut fut: Pin<&'fut mut F>,
        turn: ReadyTurn<'_, 'w, 'pw, 'slot, PollOutput<'fut, F>, M, D>,
        is_demoted: bool,
    ) -> CorePollResult<'fut, F, M::Error, impl FnOnce() -> PollOutput<'fut, F> + 'w> {
        let waker = self.waker;
        let handle = self.handle();
        self.context.enter(core, || {
            D::poll_ready(
                turn,
                None,
                move || {
                    let mut cx = std::task::Context::from_waker(waker);
                    let res = crate::task::coop::budget(|| {
                        crate::loom::preempt::defer::poll_future(fut.as_mut(), &mut cx)
                    });
                    PollOutput::Root(fut, res)
                },
                move |output, signaled| {
                    is_demoted
                        || (signaled
                            && matches!(output, PollOutput::Root(_, Pending))
                            && handle.shared.woken.load(Acquire))
                },
            )
        })
    }

    fn try_poll_task_turn<'pw, 'slot, M: Mode, D: TokioDemotedSource<Arc<Handle>>>(
        &self,
        mut core: Box<Core>,
        task: Notified<Arc<Handle>>,
        turn: ReadyTurn<'_, 'w, 'pw, 'slot, PollOutput<'fut, F>, M, D>,
    ) -> CorePollResult<'fut, F, M::Error, impl FnOnce() -> PollOutput<'fut, F> + 'w> {
        let task = self.handle().shared.owned.assert_owner(task);
        let schedule_latency_context = task
            .get_scheduled_at()
            .prepare(self.handle().shared.schedule_latency_start);
        let task_schedule_latency = core.metrics.start_poll(schedule_latency_context);
        let group = D::group_for_task(&task);
        let context = self.context;
        context.enter(core, || {
            let scope = context::DemotionScope::enter();
            let res = D::poll_ready(
                turn,
                group.as_ref(),
                move || run_spawned_task_closure(context, task, task_schedule_latency),
                |_, _| context::is_poll_demoted(),
            );
            let _ = scope.finish();
            res
        })
    }

    fn poll_demoted_turn<'pw, 'slot, M: Mode, D: TokioDemotedSource<Arc<Handle>>>(
        &self,
        mut core: Box<Core>,
        turn: DemotedTurn<'_, 'w, 'pw, 'slot, PollOutput<'fut, F>, M, D>,
    ) -> (Box<Core>, PollStep<PollOutput<'fut, F>>, bool) {
        let context = self.context;
        let schedule_latency_context = D::demoted_scheduled_at(&turn)
            .prepare(self.handle().shared.schedule_latency_start);
        let task_schedule_latency = core.metrics.start_poll(schedule_latency_context);
        let (mut core, (step, fallback)) = context.enter(core, || {
            let scope = context::DemotionScope::enter();
            let (step, fallback_err) = D::poll_demoted_or_soft(turn, move |task| {
                let task = context.handle.shared.owned.assert_owner(task);
                run_spawned_task_closure(context, task, task_schedule_latency)
            });
            let _ = scope.finish();
            (step, fallback_err.is_some())
        });
        core.metrics.end_poll();
        (core, step, fallback)
    }

    fn poll_resume_turn<'pw, 'slot, M: Mode, D: TokioDemotedSource<Arc<Handle>>>(
        &self,
        mut core: Box<Core>,
        turn: ResumeTurn<'_, 'w, 'pw, 'slot, PollOutput<'fut, F>, M, D>,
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

struct PreemptBlockOn<
    'ctx,
    'w,
    'fut,
    'pw,
    'slot,
    F: Future,
    M: Mode,
    D: TokioDemotedSource<Arc<Handle>>,
> {
    state: BlockOnState<'ctx, 'w, 'fut, F>,
    driver: TurnDriver<'w, 'pw, 'slot, PollOutput<'fut, F>, M, D>,
}

impl<'ctx, 'w, 'fut, 'pw, 'slot, F: Future, M: Mode, D: TokioDemotedSource<Arc<Handle>>>
    PreemptBlockOn<'ctx, 'w, 'fut, 'pw, 'slot, F, M, D>
where
    'ctx: 'w,
    'fut: 'w,
{
    fn new(
        context: &'ctx Context,
        driver: TurnDriver<'w, 'pw, 'slot, PollOutput<'fut, F>, M, D>,
        budget: DemotionBudget,
        future: Pin<&'fut mut F>,
        waker: &'w WakerRef<'ctx>,
    ) -> Self {
        Self {
            state: BlockOnState {
                context,
                waker,
                root: RootState::Ready(future),
                root_demotion: RootDemotion::new(budget),
                prefer_spawned: false,
                poll_driver: false,
            },
            driver,
        }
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
        self.has_driver_preempted() || self.state.root.is_demoted()
    }

    #[inline]
    fn can_poll_ready(&self) -> bool {
        self.driver.can_poll_ready()
            && !self.state.root_demotion.should_run(self.state.root.is_demoted())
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
        self.state
            .set_suspended_metric(self.driver.suspended_len());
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

    fn finish_root_result(
        &mut self,
        core: Box<Core>,
        res: Result<
            PollStep<PollOutput<'fut, F>>,
            PollError<M::Error, impl FnOnce() -> PollOutput<'fut, F> + 'w>,
        >,
        is_demoted: bool,
    ) -> (Box<Core>, Option<F::Output>) {
        let (mut core, step) = match res {
            Ok(step) => (core, step),
            Err(err) => {
                let (_, f) = err.into_parts();
                self.state.record_soft_fallback();
                let slot = self.driver.slot();
                let (core, (value, signaled)) =
                    self.state.context.enter(core, || slot.poll_soft(f));
                self.driver.on_untracked_gap();
                (
                    core,
                    PollStep::Completed {
                        value,
                        signaled,
                        wall_elapsed: Duration::ZERO,
                        accounted_elapsed: Duration::ZERO,
                    },
                )
            }
        };
        let suspended_len = self.driver.suspended_len();
        let out = self
            .state
            .finish_root_step(&mut core, step, is_demoted, suspended_len);
        (core, out)
    }

    fn finish_task_result(
        &mut self,
        core: Box<Core>,
        res: Result<
            PollStep<PollOutput<'fut, F>>,
            PollError<M::Error, impl FnOnce() -> PollOutput<'fut, F> + 'w>,
        >,
    ) -> Box<Core> {
        let (mut core, step) = match res {
            Ok(step) => (core, step),
            Err(err) => {
                let (_, f) = err.into_parts();
                self.state.record_soft_fallback();
                let slot = self.driver.slot();
                let (core, (value, signaled)) = self.state.context.enter(core, || {
                    let scope = context::DemotionScope::enter();
                    let out = slot.poll_soft(f);
                    let _ = scope.finish();
                    out
                });
                self.driver.on_untracked_gap();
                (
                    core,
                    PollStep::Completed {
                        value,
                        signaled,
                        wall_elapsed: Duration::ZERO,
                        accounted_elapsed: Duration::ZERO,
                    },
                )
            }
        };
        core.metrics.end_poll();
        self.sync_suspended_metric();
        if step.signaled() || step.is_suspended() {
            self.state.poll_driver = true;
        }
        record_poll_step_metrics(&step, &mut core.metrics);
        if let PollStep::Completed { wall_elapsed, .. } = step {
            self.state
                .root_demotion
                .record_ready(self.state.root.is_demoted(), wall_elapsed);
        }
        core
    }

    fn finish_demoted_step(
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
        self.state.root_demotion.reset();
        core
    }

    fn finish_resume_step(
        &mut self,
        mut core: Box<Core>,
        step: PollStep<PollOutput<'fut, F>>,
    ) -> (Box<Core>, Option<F::Output>) {
        let suspended_len = self.driver.suspended_len();
        self.state.set_suspended_metric(suspended_len);
        if step.signaled() || step.is_suspended() {
            self.state.poll_driver = true;
        }

        match step {
            PollStep::Completed {
                value: PollOutput::Root(fut, res),
                signaled,
                wall_elapsed,
                accounted_elapsed,
            } => {
                let out = self.state.finish_root_step(
                    &mut core,
                    PollStep::Completed {
                        value: PollOutput::Root(fut, res),
                        signaled,
                        wall_elapsed,
                        accounted_elapsed,
                    },
                    true,
                    suspended_len,
                );
                (core, out)
            }
            PollStep::Completed {
                value: PollOutput::Task,
                signaled,
                wall_elapsed,
                accounted_elapsed,
            } => {
                record_poll_step_metrics(
                    &PollStep::<()>::Completed {
                        value: (),
                        signaled,
                        wall_elapsed,
                        accounted_elapsed,
                    },
                    &mut core.metrics,
                );
                self.state.root_demotion.reset();
                (core, None)
            }
            PollStep::Suspended {
                wall_elapsed,
                accounted_elapsed,
            } => {
                record_poll_step_metrics(
                    &PollStep::<()>::Suspended {
                        wall_elapsed,
                        accounted_elapsed,
                    },
                    &mut core.metrics,
                );
                self.state.root_demotion.reset();
                (core, None)
            }
        }
    }

    fn poll_ready_root(&mut self, core: Box<Core>) -> (Box<Core>, Option<F::Output>) {
        self.sync_local_work(&core);
        let has_preempted = self.has_preempted();
        let prev_suspended = self.driver.suspended_len();

        enum Outcome<'fut, F: Future, Fn, E> {
            Root(Box<Core>, Result<PollStep<PollOutput<'fut, F>>, PollError<E, Fn>>),
            Resume(Box<Core>, PollStep<PollOutput<'fut, F>>),
            Demoted(Box<Core>, PollStep<PollOutput<'fut, F>>, bool),
            Idle(Box<Core>),
        }

        let outcome = match self.driver.next_turn(true) {
            Turn::Ready(turn) => {
                self.state.prefer_spawned = has_preempted;
                let fut = self.state.root.take_for_poll();
                let (core, res) = self.state.try_poll_root_turn(core, fut, turn, false);
                Outcome::Root(core, res)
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
            Turn::Idle => Outcome::Idle(core),
        };

        match outcome {
            Outcome::Root(core, res) => self.finish_root_result(core, res, false),
            Outcome::Resume(core, step) => self.finish_resume_step(core, step),
            Outcome::Demoted(core, step, fallback) => {
                (self.finish_demoted_step(core, step, fallback), None)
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

        enum Outcome<'fut, F: Future, Fn, E> {
            Task(Box<Core>, Result<PollStep<PollOutput<'fut, F>>, PollError<E, Fn>>),
            Resume(Box<Core>, PollStep<PollOutput<'fut, F>>),
            Demoted(Box<Core>, PollStep<PollOutput<'fut, F>>, bool),
            Idle(Box<Core>),
        }

        let outcome = match self.driver.next_turn(true) {
            Turn::Ready(turn) => {
                self.state.prefer_spawned = false;
                let (core, res) = self.state.try_poll_task_turn(core, task, turn);
                Outcome::Task(core, res)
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
            Turn::Idle => {
                core.tasks.push_front(task);
                Outcome::Idle(core)
            }
        };

        match outcome {
            Outcome::Task(core, res) => (self.finish_task_result(core, res), None),
            Outcome::Resume(core, step) => self.finish_resume_step(core, step),
            Outcome::Demoted(core, step, fallback) => {
                (self.finish_demoted_step(core, step, fallback), None)
            }
            Outcome::Idle(core) => (core, None),
        }
    }

    fn try_poll_demoted_root(&mut self, core: Box<Core>) -> DemotedRootResult<F::Output> {
        if !self.state.root.is_demoted() || !self.driver.can_poll_ready() {
            return Err(core);
        }
        if self.handle().reset_woken() {
            let maybe = match self.driver.next_turn(true) {
                Turn::Ready(turn) => {
                    self.state.prefer_spawned = true;
                    let fut = self.state.root.take_for_poll();
                    Ok(self.state.try_poll_root_turn(core, fut, turn, true))
                }
                other => {
                    drop(other);
                    self.state.handle().shared.woken.store(true, Release);
                    Err(core)
                }
            };
            match maybe {
                Ok((core, res)) => Ok(self.finish_root_result(core, res, true)),
                Err(core) => Err(core),
            }
        } else {
            self.state.root.promote();
            self.state.root_demotion.reset();
            Err(core)
        }
    }

    fn run_next_preempted(&mut self, core: Box<Core>) -> (Box<Core>, Option<F::Output>) {
        self.sync_local_work(&core);
        let core = if self.state.root.is_demoted()
            && (!self.has_driver_preempted() || !self.state.prefer_spawned)
        {
            match self.try_poll_demoted_root(core) {
                Ok(res) => return res,
                Err(core) => core,
            }
        } else {
            core
        };

        let prev_suspended = self.driver.suspended_len();

        enum Outcome<'fut, F: Future> {
            Resume(Box<Core>, PollStep<PollOutput<'fut, F>>),
            Demoted(Box<Core>, PollStep<PollOutput<'fut, F>>, bool),
            None(Box<Core>),
        }

        let outcome = match self.driver.next_turn(false) {
            Turn::Resume(turn) => {
                if self.state.root.is_demoted() {
                    self.state.prefer_spawned = false;
                }
                let (core, step) =
                    self.state
                        .poll_resume_turn(core, turn, prev_suspended.saturating_sub(1));
                Outcome::Resume(core, step)
            }
            Turn::Demoted(turn) => {
                if self.state.root.is_demoted() {
                    self.state.prefer_spawned = false;
                }
                let (core, step, fallback) = self.state.poll_demoted_turn(core, turn);
                Outcome::Demoted(core, step, fallback)
            }
            Turn::Ready(_) | Turn::Idle => Outcome::None(core),
        };

        match outcome {
            Outcome::Resume(core, step) => self.finish_resume_step(core, step),
            Outcome::Demoted(core, step, fallback) => {
                (self.finish_demoted_step(core, step, fallback), None)
            }
            Outcome::None(core) => match self.try_poll_demoted_root(core) {
                Ok(res) => res,
                Err(core) => (core, None),
            },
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
                        self.state.root_demotion.reset();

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

struct BlockOnVisitor<'ctx, 'w, 'fut, F: Future> {
    context: &'ctx Context,
    future: Pin<&'fut mut F>,
    waker: &'w WakerRef<'ctx>,
}

impl<'ctx, 'w, 'fut, F: Future> TurnDriverVisitor<'w, PollOutput<'fut, F>, Arc<Handle>>
    for BlockOnVisitor<'ctx, 'w, 'fut, F>
where
    'ctx: 'w,
    'fut: 'w,
{
    type Output = (Box<Core>, Option<F::Output>);

    fn visit<'pw, 'slot, M, D>(
        self,
        driver: TurnDriver<'w, 'pw, 'slot, PollOutput<'fut, F>, M, D>,
    ) -> Self::Output
    where
        M: Mode,
        D: TokioDemotedSource<Arc<Handle>>,
    {
        #[cfg(feature = "preempt-hard")]
        let _reset_metric = ResetSuspendedMetric(&self.context.handle);
        let core = self.context.core.borrow_mut().take().expect("core missing");
        let budget = self.context.handle.shared.preempt.demotion_budget();
        let runner = PreemptBlockOn::new(self.context, driver, budget, self.future, self.waker);
        runner.run(core)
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
                .run_soft_worker(BlockOnVisitor {
                    context: self,
                    future,
                    waker,
                })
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
            BlockOnVisitor {
                context: self,
                future,
                waker,
            },
        ) {
            Some(Ok(res)) => res,
            Some(Err(_)) => unreachable!("soft fallback enabled for current_thread::block_on"),
            None => unreachable!("preemption enabled checked by caller"),
        }
    }
}
