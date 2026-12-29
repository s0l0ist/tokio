//! Feature-unified demoted-queue state bridging Tokio's [`Notified<S>`] into
//! `preempt-sched`'s concrete [`WorkerSched`] (`Fair` WFQ with automatic
//! overflow workers under `feature = "preempt-fair"`, or `Fifo` otherwise).

use super::host::{PreemptHost, PreemptRuntime, WorkerEnterError};
use super::TokioMode;
use crate::runtime::metrics::ScheduleLatencyInstant;
use crate::runtime::task::{LocalNotified, Notified, Schedule};

#[cfg(feature = "rt-multi-thread")]
use preempt_sched::driver::HandoffGuard;
use preempt_sched::driver::{
    DemotedSource, DemotedTurn, ExternalDemotedTurn, PollDisposition, PollStep, ReadyGate,
    ReadyTurn, ResumeTurn, WorkerSched,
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

/// Concrete per-worker [`WorkerSched`] type used by both `current_thread` and
/// `multi_thread` schedulers.
pub(crate) type TokioWorkerSched<'env, 'w, 'slot, R, S> =
    WorkerSched<'env, 'w, 'slot, R, TokioMode, <S as TokioDemotedFor>::Source<'w>>;

pub(crate) type TokioReadyGate<'d, 'env, 'w, 'slot, R, S> =
    ReadyGate<'d, 'env, 'w, 'slot, R, TokioMode, <S as TokioDemotedFor>::Source<'w>>;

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
    use preempt_sched::driver::{Admit, Fair};
    use preempt_sched::mlfq::{MlfqConfig, MlfqScore};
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
        pub(super) fn new(slot_capacity: usize, slice: Duration) -> Self {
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
        pub(super) fn register_worker(&self, clock_mode: ClockMode) -> FairWorker<'_, GroupQueue> {
            self.scheduler.register_worker().with_clock_mode(clock_mode)
        }
    }

    impl<H: PreemptHost> PreemptRuntime<H> {
        #[inline]
        pub(crate) fn has_demoted(&self) -> bool {
            self.enabled && self.demoted.scheduler.has_tasks()
        }

        #[inline]
        pub(crate) fn demoted_len(&self) -> usize {
            self.demoted.scheduler.len()
        }

        #[inline]
        pub(crate) fn push_demoted(&self, task: Notified<H>) {
            task.mark_cpu_bound();
            let group = task.group().cloned();
            self.demoted
                .scheduler
                .push(group.as_ref(), ErasedNotified::from_notified(task));
        }

        #[inline]
        pub(crate) fn try_demote_sticky(&self, task: Notified<H>) -> Result<(), Notified<H>> {
            if !self.enabled {
                return Err(task);
            }
            if let Some(group) = task.group() {
                if task.is_cpu_bound() || self.demoted.scheduler.is_group_over_budget(group) {
                    let group = group.clone();
                    self.demoted
                        .scheduler
                        .push_group(&group, ErasedNotified::from_notified(task));
                    return Ok(());
                }
                return Err(task);
            }
            if !task.is_cpu_bound() {
                return Err(task);
            }
            self.demoted
                .scheduler
                .push_default(ErasedNotified::from_notified(task));
            Ok(())
        }

        #[inline]
        pub(crate) fn close_demoted(&self) {
            self.demoted.scheduler.close();
        }

        pub(crate) fn drain_demoted(&self, mut on_item: impl FnMut(Notified<H>)) {
            self.demoted.scheduler.drain(|item| {
                // SAFETY: Only tasks belonging to scheduler `H` are pushed into
                // this runtime's `FairScheduler`.
                on_item(unsafe { item.into_notified() });
            });
        }

        #[cfg(feature = "rt-multi-thread")]
        #[inline]
        pub(crate) fn begin_handoff(
            &self,
            fair_worker_index: Option<usize>,
        ) -> Option<HandoffGuard> {
            if !self.enabled {
                return None;
            }
            let host = self.host.get()?;
            Some(self.demoted.scheduler.begin_handoff(host, fair_worker_index))
        }

        #[cfg(feature = "rt-multi-thread")]
        #[inline]
        pub(crate) fn fair_worker_index<R>(
            &self,
            sched: &TokioWorkerSched<'_, '_, '_, R, H>,
        ) -> Option<usize> {
            sched.fair_worker().worker_index()
        }

        #[inline]
        pub(crate) fn create_task_group(
            &self,
            queue: GroupQueue,
            config: FairConfig,
        ) -> Arc<TaskGroupInner> {
            self.demoted.scheduler.create_group(queue, config)
        }

        #[inline]
        pub(crate) fn fast_poll_threshold(&self) -> Option<Duration> {
            self.enabled.then_some(self.demoted.fast_poll_threshold)
        }

        #[inline]
        pub(crate) fn demoted_scheduled_at<R>(
            &self,
            turn: &TokioDemotedTurn<'_, '_, '_, '_, R, H>,
        ) -> ScheduleLatencyInstant {
            // SAFETY: Only tasks belonging to scheduler `H` are pushed into this
            // runtime's `FairScheduler`.
            unsafe { turn.task().as_notified_ref::<H>() }.get_scheduled_at()
        }

        #[inline]
        pub(crate) fn admit_ready<'d, 'env, 'w, 'slot, R: 'env>(
            &self,
            gate: TokioReadyGate<'d, 'env, 'w, 'slot, R, H>,
            task: Notified<H>,
        ) -> Result<(Notified<H>, TokioReadyTurn<'d, 'env, 'w, 'slot, R, H>), ()> {
            let group = task.group().cloned();
            let demoted_mlfq;
            let mlfq = if task.is_cpu_bound() {
                demoted_mlfq = MlfqScore::new();
                demoted_mlfq.mark(MlfqConfig::default());
                Some(&demoted_mlfq)
            } else {
                None
            };
            match gate.admit(ErasedNotified::from_notified(task), mlfq, group.as_ref()) {
                Admit::Run { task, turn } => {
                    // SAFETY: `task` was constructed from `Notified<H>` above.
                    Ok((unsafe { task.into_notified() }, turn))
                }
                Admit::Diverted => Err(()),
            }
        }

        #[inline]
        pub(crate) fn poll_ready_or_soft<'env, R: 'env>(
            &self,
            turn: TokioReadyTurn<'_, 'env, '_, '_, R, H>,
            f: impl FnOnce() -> R + 'env,
            classify: impl FnOnce(&R, bool) -> PollDisposition,
        ) -> (PollStep<R>, Option<WorkerEnterError>) {
            turn.poll_group_classified_or_soft(None, f, classify)
        }

        #[inline]
        pub(crate) fn poll_ready_task_or_soft<'env, R: 'env>(
            &self,
            turn: TokioReadyTurn<'_, 'env, '_, '_, R, H>,
            task: LocalNotified<H>,
            f: impl FnOnce(LocalNotified<H>) -> R + 'env,
            classify: impl FnOnce(&R, bool) -> PollDisposition,
        ) -> (PollStep<R>, Option<WorkerEnterError>)
        where
            H: 'env,
        {
            let group = task.group().cloned();
            turn.poll_group_classified_or_soft(group.as_ref(), move || f(task), classify)
        }

        #[inline]
        pub(crate) fn poll_demoted_or_soft<'env, R: 'env>(
            &self,
            turn: TokioDemotedTurn<'_, 'env, '_, '_, R, H>,
            f: impl FnOnce(Notified<H>) -> R + 'env,
        ) -> (PollStep<R>, Option<WorkerEnterError>) {
            turn.poll_or_soft(move |raw| {
                // SAFETY: Only tasks belonging to scheduler `H` are pushed into
                // this runtime's `FairScheduler`.
                f(unsafe { raw.into_notified() })
            })
        }
    }
}

cfg_not_preempt_fair! {
    use preempt_sched::cluster::Cluster;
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
        cluster: Cluster,
    }

    impl<S: Schedule> DemotedState<S> {
        pub(super) fn new(_slot_capacity: usize, _slice: Duration) -> Self {
            Self {
                queue: InjectFairQueue(crate::runtime::scheduler::Inject::new()),
                cluster: Cluster::new(),
            }
        }

        #[inline]
        pub(super) fn queue(&self) -> &InjectFairQueue<S> {
            &self.queue
        }

        #[inline]
        pub(super) fn cluster(&self) -> &Cluster {
            &self.cluster
        }
    }

    impl<H: PreemptHost> PreemptRuntime<H> {
        #[inline]
        pub(crate) fn has_demoted(&self) -> bool {
            self.enabled && !self.demoted.queue.is_empty()
        }

        #[inline]
        pub(crate) fn demoted_len(&self) -> usize {
            self.demoted.queue.len()
        }

        #[inline]
        pub(crate) fn push_demoted(&self, task: Notified<H>) {
            self.demoted.queue.push(task);
        }

        #[inline]
        pub(crate) fn close_demoted(&self) {
            self.demoted.queue.close();
        }

        pub(crate) fn drain_demoted(&self, mut on_item: impl FnMut(Notified<H>)) {
            while let Some(task) = self.demoted.queue.pop() {
                on_item(task);
            }
        }

        #[cfg(feature = "rt-multi-thread")]
        #[inline]
        pub(crate) fn begin_handoff(&self) -> Option<HandoffGuard> {
            if !self.enabled {
                return None;
            }
            Some(HandoffGuard::from_host(
                self.host.get()?,
                Some(&self.demoted.cluster),
            ))
        }

        #[inline]
        pub(crate) fn admit_ready<'d, 'env, 'w, 'slot, R: 'env>(
            &self,
            gate: TokioReadyGate<'d, 'env, 'w, 'slot, R, H>,
            task: Notified<H>,
        ) -> Result<(Notified<H>, TokioReadyTurn<'d, 'env, 'w, 'slot, R, H>), ()> {
            Ok((task, gate.into_turn()))
        }

        #[inline]
        pub(crate) fn demoted_scheduled_at<R>(
            &self,
            turn: &TokioDemotedTurn<'_, '_, '_, '_, R, H>,
        ) -> ScheduleLatencyInstant {
            turn.task().get_scheduled_at()
        }

        #[inline]
        pub(crate) fn poll_ready_or_soft<'env, R: 'env>(
            &self,
            turn: TokioReadyTurn<'_, 'env, '_, '_, R, H>,
            f: impl FnOnce() -> R + 'env,
            classify: impl FnOnce(&R, bool) -> PollDisposition,
        ) -> (PollStep<R>, Option<WorkerEnterError>) {
            turn.poll_classified_or_soft(f, classify)
        }

        #[inline]
        pub(crate) fn poll_ready_task_or_soft<'env, R: 'env>(
            &self,
            turn: TokioReadyTurn<'_, 'env, '_, '_, R, H>,
            task: LocalNotified<H>,
            f: impl FnOnce(LocalNotified<H>) -> R + 'env,
            classify: impl FnOnce(&R, bool) -> PollDisposition,
        ) -> (PollStep<R>, Option<WorkerEnterError>)
        where
            H: 'env,
        {
            turn.poll_classified_or_soft(move || f(task), classify)
        }

        #[inline]
        pub(crate) fn poll_demoted_or_soft<'env, R: 'env>(
            &self,
            turn: TokioDemotedTurn<'_, 'env, '_, '_, R, H>,
            f: impl FnOnce(Notified<H>) -> R + 'env,
        ) -> (PollStep<R>, Option<WorkerEnterError>) {
            turn.poll_or_soft(f)
        }
    }
}
