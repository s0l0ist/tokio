//! Feature-unified demoted-queue state bridging Tokio's [`Notified<S>`] into
//! `preempt-sched`'s concrete [`TurnDriver`] (`Fair` WFQ with automatic
//! overflow workers under `feature = "preempt-fair"`, or `Fifo` otherwise).

use super::TokioMode;
use crate::runtime::metrics::ScheduleLatencyInstant;
use crate::runtime::task::{LocalNotified, Notified, Schedule};

use preempt::worker::Mode;
#[cfg(feature = "rt-multi-thread")]
use preempt::worker::WorkerHandoff;
#[cfg(feature = "rt-multi-thread")]
use preempt::Host;
use preempt_sched::driver::{
    DemotedSource, DemotedTurn, ExternalDemotedTurn, PollStep, ReadyTurn, ResumeTurn, TurnDriver,
};

use std::time::Duration;

/// Projects each scheduler type `S` to its concrete [`DemotedSource`]
/// (`Fair<'a, GroupQueue>` under `feature = "preempt-fair"`, or
/// `Fifo<'a, InjectFairQueue<S>>` otherwise).
pub(crate) trait TokioDemotedFor: Schedule {
    type Source<'a>: DemotedSource
    where
        Self: 'a;
}

/// Concrete per-worker [`TurnDriver`] type used by both `current_thread` and
/// `multi_thread` schedulers.
pub(crate) type TokioTurnDriver<'env, 'w, 'slot, R, S> =
    TurnDriver<'env, 'w, 'slot, R, TokioMode, <S as TokioDemotedFor>::Source<'w>>;

pub(crate) type TokioReadyTurn<'d, 'env, 'w, 'slot, R, S> =
    ReadyTurn<'d, 'env, 'w, 'slot, R, TokioMode, <S as TokioDemotedFor>::Source<'w>>;

pub(crate) type TokioResumeTurn<'d, 'env, 'w, 'slot, R, S> =
    ResumeTurn<'d, 'env, 'w, 'slot, R, TokioMode, <S as TokioDemotedFor>::Source<'w>>;

pub(crate) type TokioDemotedTurn<'d, 'env, 'w, 'slot, R, S> =
    DemotedTurn<'d, 'env, 'w, 'slot, R, TokioMode, <S as TokioDemotedFor>::Source<'w>>;

pub(crate) type TokioExternalDemotedTurn<'d, 'env, 'w, 'slot, R, S> =
    ExternalDemotedTurn<'d, 'env, 'w, 'slot, R, TokioMode, <S as TokioDemotedFor>::Source<'w>>;

cfg_preempt_fair! {
    use super::task_group::{ErasedNotified, GroupQueue, TaskGroupInner};
    use crate::loom::sync::Arc;

    use preempt::monitor::ClockMode;
    use preempt_sched::driver::Fair;
    use preempt_sched::mlfq::MlfqConfig;
    use preempt_sched::wfq::{FairConfig, FairScheduler, FairWorker};

    use std::marker::PhantomData;

    impl<S: Schedule> TokioDemotedFor for S {
        type Source<'a>
            = Fair<'a, GroupQueue>
        where
            Self: 'a;
    }

    pub(crate) struct DemotedState<S: Schedule> {
        scheduler: FairScheduler<GroupQueue>,
        fast_poll_threshold: Duration,
        _marker: PhantomData<fn() -> S>,
    }

    impl<S: Schedule> DemotedState<S> {
        pub(crate) fn new(slot_capacity: usize, slice: Duration) -> Self {
            let scheduler = FairScheduler::new(GroupQueue::new(None), slot_capacity.max(1))
                .with_default_slack_duration(slice);
            let fast_poll_threshold = MlfqConfig::default().fast_threshold_duration(slice);
            Self {
                scheduler,
                fast_poll_threshold,
                _marker: PhantomData,
            }
        }

        #[inline]
        pub(crate) fn create_group(
            &self,
            queue: GroupQueue,
            config: FairConfig,
        ) -> Arc<TaskGroupInner> {
            self.scheduler.create_group(queue, config)
        }

        #[inline]
        pub(crate) fn register_worker(&self, clock_mode: ClockMode) -> FairWorker<'_, GroupQueue> {
            self.scheduler.register_worker().with_clock_mode(clock_mode)
        }

        #[inline]
        pub(crate) fn has_tasks(&self) -> bool {
            self.scheduler.has_tasks()
        }

        #[inline]
        pub(crate) fn len(&self) -> usize {
            self.scheduler.len()
        }

        #[inline]
        pub(crate) fn push(&self, task: Notified<S>) {
            task.mark_cpu_bound();
            let group = task.group().cloned();
            self.scheduler
                .push(group.as_ref(), ErasedNotified::from_notified(task));
        }

        #[inline]
        pub(crate) fn try_demote_sticky(&self, task: Notified<S>) -> Result<(), Notified<S>> {
            if let Some(group) = task.group() {
                if task.is_cpu_bound() || self.scheduler.is_group_over_budget(group) {
                    let group = group.clone();
                    self.scheduler
                        .push_group(&group, ErasedNotified::from_notified(task));
                    return Ok(());
                }
                return Err(task);
            }
            if !task.is_cpu_bound() {
                return Err(task);
            }
            self.scheduler
                .push_default(ErasedNotified::from_notified(task));
            Ok(())
        }

        #[inline]
        pub(crate) fn close(&self) {
            self.scheduler.close();
        }

        pub(crate) fn drain(&self, mut on_item: impl FnMut(Notified<S>)) {
            self.scheduler.drain(|item| {
                // SAFETY: Only tasks belonging to scheduler `S` are pushed into
                // this runtime's `FairScheduler`.
                on_item(unsafe { item.into_notified() });
            });
        }

        #[cfg(feature = "rt-multi-thread")]
        #[inline]
        pub(crate) fn begin_handoff(
            &self,
            host: &Host<TokioMode>,
            fair_worker_index: Option<usize>,
        ) -> WorkerHandoff {
            self.scheduler.begin_handoff(host, fair_worker_index)
        }

        #[inline]
        pub(crate) fn fast_poll_threshold(&self) -> Duration {
            self.fast_poll_threshold
        }

        #[cfg(feature = "rt-multi-thread")]
        #[inline]
        pub(crate) fn fair_worker_index<R>(
            &self,
            driver: &TokioTurnDriver<'_, '_, '_, R, S>,
        ) -> Option<usize> {
            driver.fair_worker().worker_index()
        }

        #[inline]
        pub(crate) fn demoted_scheduled_at<R>(
            &self,
            turn: &TokioDemotedTurn<'_, '_, '_, '_, R, S>,
        ) -> ScheduleLatencyInstant {
            // SAFETY: Only tasks belonging to scheduler `S` are pushed into this
            // runtime's `FairScheduler`.
            unsafe { turn.task().as_notified_ref::<S>() }.get_scheduled_at()
        }

        #[inline]
        pub(crate) fn poll_ready_or_soft<'env, R: 'env>(
            &self,
            turn: TokioReadyTurn<'_, 'env, '_, '_, R, S>,
            f: impl FnOnce() -> R + 'env,
            is_demoted: impl FnOnce(&R, bool) -> bool,
        ) -> (PollStep<R>, Option<<TokioMode as Mode>::Error>) {
            turn.poll_group_classified_or_soft(None, f, is_demoted)
        }

        #[inline]
        pub(crate) fn poll_ready_task_or_soft<'env, R: 'env>(
            &self,
            turn: TokioReadyTurn<'_, 'env, '_, '_, R, S>,
            task: LocalNotified<S>,
            f: impl FnOnce(LocalNotified<S>) -> R + 'env,
            is_demoted: impl FnOnce(&R, bool) -> bool,
        ) -> (PollStep<R>, Option<<TokioMode as Mode>::Error>)
        where
            S: 'env,
        {
            let group = task.group().cloned();
            turn.poll_group_classified_or_soft(group.as_ref(), move || f(task), is_demoted)
        }

        #[inline]
        pub(crate) fn poll_demoted_or_soft<'env, R: 'env>(
            &self,
            turn: TokioDemotedTurn<'_, 'env, '_, '_, R, S>,
            f: impl FnOnce(Notified<S>) -> R + 'env,
        ) -> (PollStep<R>, Option<<TokioMode as Mode>::Error>) {
            turn.poll_or_soft(move |raw| {
                // SAFETY: Only tasks belonging to scheduler `S` are pushed into
                // this runtime's `FairScheduler`.
                f(unsafe { raw.into_notified() })
            })
        }
    }
}

cfg_not_preempt_fair! {
    use preempt_sched::driver::Fifo;
    use preempt_sched::queue::FairQueue;

    impl<S: Schedule> TokioDemotedFor for S {
        type Source<'a>
            = Fifo<'a, InjectFairQueue<S>>
        where
            Self: 'a;
    }

    pub(crate) struct InjectFairQueue<S: Schedule>(crate::runtime::scheduler::Inject<S>);

    impl<S: Schedule> FairQueue for InjectFairQueue<S> {
        type Item = Notified<S>;

        #[inline]
        fn push(&self, item: Self::Item) {
            self.0.push(item);
        }

        #[inline]
        fn pop(&self) -> Option<Self::Item> {
            self.0.pop()
        }

        #[inline]
        fn is_empty(&self) -> bool {
            self.0.is_empty()
        }

        #[inline]
        fn len(&self) -> usize {
            self.0.len()
        }

        fn close(&self) {
            self.0.close();
        }
    }

    pub(crate) struct DemotedState<S: Schedule> {
        queue: InjectFairQueue<S>,
    }

    impl<S: Schedule> DemotedState<S> {
        pub(crate) fn new(_slot_capacity: usize, _slice: Duration) -> Self {
            Self {
                queue: InjectFairQueue(crate::runtime::scheduler::Inject::new()),
            }
        }

        #[inline]
        pub(crate) fn queue(&self) -> &InjectFairQueue<S> {
            &self.queue
        }

        #[inline]
        pub(crate) fn has_tasks(&self) -> bool {
            !self.queue.is_empty()
        }

        #[inline]
        pub(crate) fn len(&self) -> usize {
            self.queue.len()
        }

        #[inline]
        pub(crate) fn push(&self, task: Notified<S>) {
            self.queue.push(task);
        }

        #[inline(always)]
        pub(crate) fn try_demote_sticky(&self, task: Notified<S>) -> Result<(), Notified<S>> {
            Err(task)
        }

        #[inline]
        pub(crate) fn close(&self) {
            self.queue.close();
        }

        pub(crate) fn drain(&self, mut on_item: impl FnMut(Notified<S>)) {
            while let Some(task) = self.queue.pop() {
                on_item(task);
            }
        }

        #[cfg(feature = "rt-multi-thread")]
        #[inline]
        pub(crate) fn begin_handoff(&self, host: &Host<TokioMode>) -> WorkerHandoff {
            host.begin_handoff()
        }

        #[inline]
        pub(crate) fn demoted_scheduled_at<R>(
            &self,
            turn: &TokioDemotedTurn<'_, '_, '_, '_, R, S>,
        ) -> ScheduleLatencyInstant {
            turn.task().get_scheduled_at()
        }

        #[inline]
        pub(crate) fn poll_ready_or_soft<'env, R: 'env>(
            &self,
            turn: TokioReadyTurn<'_, 'env, '_, '_, R, S>,
            f: impl FnOnce() -> R + 'env,
            is_demoted: impl FnOnce(&R, bool) -> bool,
        ) -> (PollStep<R>, Option<<TokioMode as Mode>::Error>) {
            turn.poll_classified_or_soft(f, is_demoted)
        }

        #[inline]
        pub(crate) fn poll_ready_task_or_soft<'env, R: 'env>(
            &self,
            turn: TokioReadyTurn<'_, 'env, '_, '_, R, S>,
            task: LocalNotified<S>,
            f: impl FnOnce(LocalNotified<S>) -> R + 'env,
            is_demoted: impl FnOnce(&R, bool) -> bool,
        ) -> (PollStep<R>, Option<<TokioMode as Mode>::Error>)
        where
            S: 'env,
        {
            turn.poll_classified_or_soft(move || f(task), is_demoted)
        }

        #[inline]
        pub(crate) fn poll_demoted_or_soft<'env, R: 'env>(
            &self,
            turn: TokioDemotedTurn<'_, 'env, '_, '_, R, S>,
            f: impl FnOnce(Notified<S>) -> R + 'env,
        ) -> (PollStep<R>, Option<<TokioMode as Mode>::Error>) {
            turn.poll_or_soft(f)
        }
    }
}
