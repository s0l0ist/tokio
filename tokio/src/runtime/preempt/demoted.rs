//! Feature-unified demoted-queue state bridging Tokio's [`Notified<S>`] into
//! `preempt-sched`'s [`TurnDriver`] (`Fair` WFQ under `feature = "preempt-fair"`
//! or `Fifo` otherwise).

use crate::runtime::metrics::ScheduleLatencyInstant;
use crate::runtime::task::{LocalNotified, Notified, Schedule};

use preempt::worker::{Mode, PollError};
#[cfg(all(feature = "rt-multi-thread", feature = "preempt-fair"))]
use preempt_sched::driver::TurnDriver;
use preempt_sched::driver::{DemotedSource, DemotedTurn, Fifo, PollStep, ReadyTurn};
use preempt_sched::queue::FairQueue;

use std::time::Duration;

/// Narrow Tokio adapter over [`preempt_sched::driver::DemotedSource`] so
/// `multi_thread` and `current_thread` worker loops share one generic
/// `TurnDriver` implementation across `Fifo` and `Fair` builds.
pub(crate) trait TokioDemotedSource<S: Schedule>: DemotedSource {
    type TaskGroup;

    #[cfg(all(feature = "rt-multi-thread", feature = "preempt-fair"))]
    fn fair_worker_index<R, M: Mode>(
        driver: &TurnDriver<'_, '_, '_, R, M, Self>,
    ) -> Option<usize>
    where
        Self: Sized;

    fn demoted_scheduled_at<R, M: Mode>(
        turn: &DemotedTurn<'_, '_, '_, '_, R, M, Self>,
    ) -> ScheduleLatencyInstant
    where
        Self: Sized;

    fn group_for_task(task: &LocalNotified<S>) -> Option<Self::TaskGroup>;

    fn poll_ready<'env, R, M, F>(
        turn: ReadyTurn<'_, 'env, '_, '_, R, M, Self>,
        group: Option<&Self::TaskGroup>,
        f: F,
        is_demoted: impl FnOnce(&R, bool) -> bool,
    ) -> Result<PollStep<R>, PollError<M::Error, F>>
    where
        R: 'env,
        M: Mode,
        F: FnOnce() -> R + 'env,
        Self: Sized;

    fn poll_demoted_or_soft<'env, R, M>(
        turn: DemotedTurn<'_, 'env, '_, '_, R, M, Self>,
        f: impl FnOnce(Notified<S>) -> R + 'env,
    ) -> (PollStep<R>, Option<M::Error>)
    where
        R: 'env,
        M: Mode,
        Self: Sized;
}

cfg_preempt_fair! {
    use super::task_group::{ErasedNotified, GroupQueue, TaskGroupInner};
    use crate::loom::sync::Arc;

    use preempt::monitor::ClockMode;
    use preempt_sched::driver::Fair;
    use preempt_sched::mlfq::MlfqConfig;
    use preempt_sched::wfq::{FairConfig, FairScheduler, FairWorker, WorkerSlotsFull};

    use std::marker::PhantomData;

    /// FIFO fallback adapter over [`FairScheduler`] used only when extreme
    /// `block_in_place` concurrency exhausts all pre-allocated WFQ worker slots.
    pub(crate) struct FairFallbackQueue<'a>(&'a FairScheduler<GroupQueue>);

    impl FairQueue for FairFallbackQueue<'_> {
        type Item = ErasedNotified;

        #[inline]
        fn push(&self, item: Self::Item) {
            self.0.push_default(item);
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
        pub(crate) fn register_worker(
            &self,
            clock_mode: ClockMode,
        ) -> Result<FairWorker<'_, GroupQueue>, WorkerSlotsFull> {
            self.scheduler
                .register_worker()
                .map(|fw| fw.with_clock_mode(clock_mode))
        }

        #[inline]
        pub(crate) fn fallback_queue(&self) -> FairFallbackQueue<'_> {
            FairFallbackQueue(&self.scheduler)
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
        pub(crate) fn detach_worker(&self, fair_worker_index: usize) {
            self.scheduler.detach_worker(fair_worker_index);
        }

        #[inline]
        pub(crate) fn fast_poll_threshold(&self) -> Duration {
            self.fast_poll_threshold
        }
    }

    impl<S: Schedule> TokioDemotedSource<S> for Fair<'_, GroupQueue> {
        type TaskGroup = Arc<TaskGroupInner>;

        #[cfg(feature = "rt-multi-thread")]
        #[inline]
        fn fair_worker_index<R, M: Mode>(
            driver: &TurnDriver<'_, '_, '_, R, M, Self>,
        ) -> Option<usize> {
            Some(driver.fair_worker().worker_index())
        }

        #[inline]
        fn demoted_scheduled_at<R, M: Mode>(
            turn: &DemotedTurn<'_, '_, '_, '_, R, M, Self>,
        ) -> ScheduleLatencyInstant {
            // SAFETY: Only tasks belonging to scheduler `S` are pushed into
            // this runtime's `FairScheduler`.
            unsafe { turn.task().as_notified_ref::<S>() }.get_scheduled_at()
        }

        #[inline]
        fn group_for_task(task: &LocalNotified<S>) -> Option<Self::TaskGroup> {
            task.group().cloned()
        }

        #[inline]
        fn poll_ready<'env, R, M, F>(
            turn: ReadyTurn<'_, 'env, '_, '_, R, M, Self>,
            group: Option<&Self::TaskGroup>,
            f: F,
            is_demoted: impl FnOnce(&R, bool) -> bool,
        ) -> Result<PollStep<R>, PollError<M::Error, F>>
        where
            R: 'env,
            M: Mode,
            F: FnOnce() -> R + 'env,
        {
            turn.try_poll_group_classified(group, f, is_demoted)
        }

        #[inline]
        fn poll_demoted_or_soft<'env, R, M>(
            turn: DemotedTurn<'_, 'env, '_, '_, R, M, Self>,
            f: impl FnOnce(Notified<S>) -> R + 'env,
        ) -> (PollStep<R>, Option<M::Error>)
        where
            R: 'env,
            M: Mode,
        {
            turn.poll_or_soft(move |raw| {
                // SAFETY: Only tasks belonging to scheduler `S` are pushed into
                // this runtime's `FairScheduler`.
                f(unsafe { raw.into_notified() })
            })
        }
    }

    impl<S: Schedule> TokioDemotedSource<S> for Fifo<'_, FairFallbackQueue<'_>> {
        type TaskGroup = ();

        #[cfg(feature = "rt-multi-thread")]
        #[inline(always)]
        fn fair_worker_index<R, M: Mode>(
            _driver: &TurnDriver<'_, '_, '_, R, M, Self>,
        ) -> Option<usize> {
            None
        }

        #[inline]
        fn demoted_scheduled_at<R, M: Mode>(
            turn: &DemotedTurn<'_, '_, '_, '_, R, M, Self>,
        ) -> ScheduleLatencyInstant {
            // SAFETY: Only tasks belonging to scheduler `S` are pushed into
            // this runtime's `FairScheduler`.
            unsafe { turn.task().as_notified_ref::<S>() }.get_scheduled_at()
        }

        #[inline(always)]
        fn group_for_task(_task: &LocalNotified<S>) -> Option<Self::TaskGroup> {
            None
        }

        #[inline]
        fn poll_ready<'env, R, M, F>(
            turn: ReadyTurn<'_, 'env, '_, '_, R, M, Self>,
            _group: Option<&Self::TaskGroup>,
            f: F,
            is_demoted: impl FnOnce(&R, bool) -> bool,
        ) -> Result<PollStep<R>, PollError<M::Error, F>>
        where
            R: 'env,
            M: Mode,
            F: FnOnce() -> R + 'env,
        {
            turn.try_poll_classified(f, is_demoted)
        }

        #[inline]
        fn poll_demoted_or_soft<'env, R, M>(
            turn: DemotedTurn<'_, 'env, '_, '_, R, M, Self>,
            f: impl FnOnce(Notified<S>) -> R + 'env,
        ) -> (PollStep<R>, Option<M::Error>)
        where
            R: 'env,
            M: Mode,
        {
            turn.poll_or_soft(move |raw| {
                // SAFETY: Only tasks belonging to scheduler `S` are pushed into
                // this runtime's `FairScheduler`.
                f(unsafe { raw.into_notified() })
            })
        }
    }
}

cfg_not_preempt_fair! {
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
    }

    impl<S: Schedule> TokioDemotedSource<S> for Fifo<'_, InjectFairQueue<S>> {
        type TaskGroup = ();

        #[inline]
        fn demoted_scheduled_at<R, M: Mode>(
            turn: &DemotedTurn<'_, '_, '_, '_, R, M, Self>,
        ) -> ScheduleLatencyInstant {
            turn.task().get_scheduled_at()
        }

        #[inline(always)]
        fn group_for_task(_task: &LocalNotified<S>) -> Option<Self::TaskGroup> {
            None
        }

        #[inline]
        fn poll_ready<'env, R, M, F>(
            turn: ReadyTurn<'_, 'env, '_, '_, R, M, Self>,
            _group: Option<&Self::TaskGroup>,
            f: F,
            is_demoted: impl FnOnce(&R, bool) -> bool,
        ) -> Result<PollStep<R>, PollError<M::Error, F>>
        where
            R: 'env,
            M: Mode,
            F: FnOnce() -> R + 'env,
        {
            turn.try_poll_classified(f, is_demoted)
        }

        #[inline]
        fn poll_demoted_or_soft<'env, R, M>(
            turn: DemotedTurn<'_, 'env, '_, '_, R, M, Self>,
            f: impl FnOnce(Notified<S>) -> R + 'env,
        ) -> (PollStep<R>, Option<M::Error>)
        where
            R: 'env,
            M: Mode,
        {
            turn.poll_or_soft(f)
        }
    }
}
