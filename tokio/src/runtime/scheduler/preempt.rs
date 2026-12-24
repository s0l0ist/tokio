//! Thin Tokio adapter bridging [`preempt_sched::runtime`] into
//! `current_thread` and `multi_thread`.

#[cfg(feature = "rt-multi-thread")]
use crate::runtime::preempt::{OwnedActivityParkGuard, PreemptedWork};
use crate::runtime::preempt::{
    protocol::Outcome, ActivityParkGuard, DemotedGroup, DemotedQueue, FairQueue, PollOutcome,
    PreemptContext, PreemptState, PreemptWorker, RunGuard, SliceAccounting, SliceReport,
    SliceStart, SlotHints, SuspendedTask, TurnChoice, WorkerTurn, TOKIO_TLS,
};
use crate::runtime::task::fair::GroupHandle;
use crate::runtime::task::{Notified, Schedule};
use crate::runtime::{Config, WorkerMetrics};

use std::io;
use std::sync::OnceLock;
use std::time::Duration;

/// Extracts optional fair-scheduling group metadata from a worker's
/// hard-suspended entry type.
pub(super) trait SuspendedEntryGroup {
    fn group(&self) -> Option<&GroupHandle>;
}

/// Bridges Tokio's scheduler-parameterized [`Notified<S>`] into
/// [`DemotedQueue`]'s feature-unified storage (`GroupQueue` under
/// `feature = "preempt-fair"`, or `Inject<S>` otherwise).
pub(super) trait DemotedStore: Schedule {
    type Queue: FairQueue;

    fn new_queue() -> Self::Queue;

    /// # Safety
    ///
    /// `item` must have originated from this runtime's [`DemotedQueue`].
    unsafe fn from_item(item: <Self::Queue as FairQueue>::Item) -> Notified<Self>;

    fn group_of(group: &GroupHandle) -> Option<&DemotedGroup<Self::Queue>>;

    fn push_demoted(demoted: &DemotedQueue<Self::Queue>, task: Notified<Self>);

    fn try_demote_sticky(
        demoted: &DemotedQueue<Self::Queue>,
        task: Notified<Self>,
    ) -> Result<(), Notified<Self>>;
}

cfg_preempt_fair! {
    use crate::runtime::task_group::{ErasedNotified, GroupQueue};

    impl<S: Schedule> DemotedStore for S {
        type Queue = GroupQueue;

        #[inline]
        fn new_queue() -> Self::Queue {
            GroupQueue::new(None)
        }

        #[inline]
        unsafe fn from_item(item: ErasedNotified) -> Notified<Self> {
            unsafe { item.into_notified() }
        }

        #[inline]
        fn group_of(group: &GroupHandle) -> Option<&DemotedGroup<Self::Queue>> {
            group.as_arc()
        }

        #[inline]
        fn push_demoted(demoted: &DemotedQueue<Self::Queue>, task: Notified<Self>) {
            task.mark_cpu_bound();
            let group = task.group().cloned();
            demoted.push(group.as_ref(), ErasedNotified::from_notified(task));
        }

        #[inline]
        fn try_demote_sticky(
            demoted: &DemotedQueue<Self::Queue>,
            task: Notified<Self>,
        ) -> Result<(), Notified<Self>> {
            if let Some(group) = task.group().cloned() {
                if task.is_cpu_bound() || demoted.is_group_over_budget(&group) {
                    demoted.push_group(&group, ErasedNotified::from_notified(task));
                    return Ok(());
                }
                return Err(task);
            }
            if !task.is_cpu_bound() {
                return Err(task);
            }
            demoted.push_default(ErasedNotified::from_notified(task));
            Ok(())
        }
    }
}

cfg_not_preempt_fair! {
    pub(super) struct InjectFairQueue<S: Schedule>(crate::runtime::scheduler::Inject<S>);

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

    impl<S: Schedule> DemotedStore for S {
        type Queue = InjectFairQueue<S>;

        #[inline]
        fn new_queue() -> Self::Queue {
            InjectFairQueue(crate::runtime::scheduler::Inject::new())
        }

        #[inline(always)]
        unsafe fn from_item(item: Notified<Self>) -> Notified<Self> {
            item
        }

        #[inline(always)]
        fn group_of(_group: &GroupHandle) -> Option<&DemotedGroup<Self::Queue>> {
            None
        }

        #[inline]
        fn push_demoted(demoted: &DemotedQueue<Self::Queue>, task: Notified<Self>) {
            demoted.push_default(task);
        }

        #[inline(always)]
        fn try_demote_sticky(
            _demoted: &DemotedQueue<Self::Queue>,
            task: Notified<Self>,
        ) -> Result<(), Notified<Self>> {
            Err(task)
        }
    }
}

/// Per-scheduler RAII fair-group execution token backed by [`RunGuard`].
pub(super) type FairRunToken<'a, S> = RunGuard<'a, <S as DemotedStore>::Queue>;

/// Next preempted work item selected by [`PreemptTurnState::pop_preempted`].
#[cfg(feature = "rt-multi-thread")]
pub(super) enum NextPreempted<'a, E, S: Schedule> {
    Suspended(E, FairRunToken<'a, S>),
    Demoted(Notified<S>, FairRunToken<'a, S>),
}

/// Unified scheduler-level preemption core shared by `current_thread` and
/// `multi_thread`, pairing [`PreemptState`] (`RuntimeHost<TokioTls>`) with
/// [`DemotedQueue`].
pub(super) struct SchedulerPreempt<S: Schedule> {
    host: OnceLock<PreemptState>,
    demoted: DemotedQueue<<S as DemotedStore>::Queue>,
}

impl<S: Schedule> SchedulerPreempt<S> {
    pub(super) fn new(worker_count: usize, config: &Config) -> Self {
        let mut demoted = DemotedQueue::new(S::new_queue(), worker_count);
        if let Some(ref preempt_cfg) = config.preemption {
            demoted = demoted.with_slice_quantum(preempt_cfg.target_slice());
        }
        Self {
            host: OnceLock::new(),
            demoted,
        }
    }

    pub(super) fn start(
        &self,
        config: &Config,
        worker_capacity: usize,
        ctx_fn: impl FnMut(SlotHints) -> PreemptContext + Send + 'static,
    ) -> io::Result<()> {
        if let Some(ref preempt_cfg) = config.preemption {
            let state = PreemptState::start(preempt_cfg, TOKIO_TLS, worker_capacity, ctx_fn)?;
            let _ = self.host.set(state);
        }
        Ok(())
    }

    #[inline]
    pub(super) fn is_enabled(&self) -> bool {
        self.host.get().is_some()
    }

    #[cfg(all(feature = "rt-multi-thread", feature = "preempt-hard"))]
    #[inline]
    pub(super) fn is_hard(&self) -> bool {
        self.host.get().is_some_and(PreemptState::is_hard)
    }

    pub(super) fn unregister(&self) {
        if let Some(host) = self.host.get() {
            host.unregister();
        }
    }

    #[inline]
    pub(super) fn park_guard(&self, duration: Option<Duration>) -> Option<ActivityParkGuard<'_>> {
        if !duration.is_none_or(|d| !d.is_zero()) {
            return None;
        }
        self.host.get().and_then(PreemptState::park_guard)
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(super) fn owned_park_guard(&self) -> Option<OwnedActivityParkGuard> {
        self.host.get().and_then(PreemptState::owned_park_guard)
    }

    /// Registers the calling OS thread, installs both `preempt`'s slot lease
    /// and Tokio's active preemption TLS, enters the preemption backend with a
    /// fresh [`WorkerTurn`], and optionally degrades to a soft backend when
    /// `allow_soft_fallback` is `true` (passing `fell_back = true` to `f`).
    pub(super) fn enter_worker<E, R>(
        &self,
        allow_soft_fallback: bool,
        mut f: impl FnMut(WorkerTurn<'_, '_, E>, bool) -> R,
    ) -> Option<io::Result<R>> {
        let host = self.host.get()?;
        let lease = host.register_worker();
        Some(lease.scope(|| {
            crate::runtime::context::with_active_preempt(lease.slot(), lease.gate(), || {
                match host.run_worker_turn(&lease, |turn| f(turn, false)) {
                    Ok(out) => Ok(out),
                    Err(_) if allow_soft_fallback => {
                        Ok(host.run_worker_turn_soft(&lease, |turn| f(turn, true)))
                    }
                    Err(err) => Err(err),
                }
            })
        }))
    }

    cfg_preempt_fair! {
        #[inline]
        pub(super) fn min_vruntime_ns(&self) -> u64 {
            self.demoted.min_vruntime()
        }

        #[inline]
        pub(super) fn fast_poll_threshold(&self) -> Duration {
            self.demoted.fast_poll_threshold()
        }
    }

    #[inline]
    pub(super) fn or_begin_run<'a>(
        &'a self,
        guard: FairRunToken<'a, S>,
        worker_index: usize,
        group: &GroupHandle,
    ) -> FairRunToken<'a, S> {
        guard.or_begin(&self.demoted, worker_index, S::group_of(group))
    }

    #[inline]
    pub(super) fn has_demoted(&self) -> bool {
        self.demoted.has_tasks()
    }

    #[inline]
    pub(super) fn demoted_len(&self) -> usize {
        self.demoted.len()
    }

    #[inline]
    pub(super) fn push_demoted(&self, task: Notified<S>) {
        S::push_demoted(&self.demoted, task);
    }

    #[inline]
    pub(super) fn try_demote_sticky(&self, task: Notified<S>) -> Result<(), Notified<S>> {
        if !self.is_enabled() {
            return Err(task);
        }
        S::try_demote_sticky(&self.demoted, task)
    }

    #[inline]
    pub(super) fn pop_demoted_for_worker(
        &self,
        worker_index: usize,
    ) -> Option<(Notified<S>, FairRunToken<'_, S>)> {
        // SAFETY: Only tasks belonging to scheduler `S` are pushed into this
        // runtime's `demoted` queue.
        self.demoted
            .pop_for_worker(worker_index)
            .map(|(item, guard)| (unsafe { S::from_item(item) }, guard))
    }

    #[inline]
    pub(super) fn close_demoted(&self) {
        self.demoted.close();
    }

    pub(super) fn drain_demoted(&self, mut on_item: impl FnMut(Notified<S>)) {
        // SAFETY: Only tasks belonging to scheduler `S` are pushed here.
        self.demoted
            .drain(|item| on_item(unsafe { S::from_item(item) }));
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(super) fn detach_worker(&self, worker_index: usize) {
        self.demoted.detach_worker(worker_index);
    }
}

/// Per-worker Tokio turn adapter pairing [`WorkerTurn`] with Tokio's
/// preemption-triggered driver-poll latch and `WorkerMetrics` /
/// [`SchedulerPreempt`] synchronization.
pub(super) struct PreemptTurnState<'pw, 'slot, E> {
    inner: WorkerTurn<'pw, 'slot, E>,
    pub(super) poll_driver: bool,
}

impl<'pw, 'slot, E: SuspendedEntryGroup> PreemptTurnState<'pw, 'slot, E> {
    pub(super) fn new(turn: WorkerTurn<'pw, 'slot, E>) -> Self {
        Self {
            inner: turn,
            poll_driver: false,
        }
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(super) fn worker(&self) -> &PreemptWorker<'pw, 'slot> {
        self.inner.worker()
    }

    #[inline]
    pub(super) fn worker_mut(&mut self) -> &mut PreemptWorker<'pw, 'slot> {
        self.inner.worker_mut()
    }

    #[inline]
    pub(super) fn queue(
        &self,
    ) -> &preempt_sched::demotion::SuspendedQueue<
        E,
        Box<dyn preempt_sched::demotion::DemotionController<Unit = Duration>>,
    > {
        self.inner.queue()
    }

    #[inline]
    pub(super) fn invalidate_clock(&mut self) {
        self.inner.clock_mut().invalidate();
    }

    #[inline]
    pub(super) fn on_idle(&mut self) {
        self.inner.on_idle();
    }

    #[inline]
    pub(super) fn can_poll_ready<S: Schedule>(
        &self,
        preempt: &SchedulerPreempt<S>,
        extra_demoted: usize,
    ) -> bool {
        self.inner.can_poll_ready(
            preempt.demoted.last_preempt_duration(),
            preempt.demoted_len() + extra_demoted,
        )
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(super) fn should_run_preempted<S: Schedule>(
        &self,
        preempt: &SchedulerPreempt<S>,
        extra_demoted: usize,
    ) -> bool {
        self.inner.should_run_preempted(
            preempt.demoted.last_preempt_duration(),
            preempt.demoted_len() + extra_demoted,
        )
    }

    #[inline]
    pub(super) fn next_preempted(&self, has_demoted: bool) -> TurnChoice {
        self.inner.next_preempted(has_demoted)
    }

    #[inline]
    pub(super) fn note_demoted_chosen(&mut self) {
        self.inner.note_demoted_chosen();
    }

    #[inline]
    pub(super) fn reset_demotion(&mut self) {
        self.inner.reset_demotion();
    }

    #[inline]
    pub(super) fn start_slice_for<S: Schedule>(
        &mut self,
        from_preempted: bool,
        group: &GroupHandle,
    ) -> SliceStart {
        self.inner
            .start_slice_for(from_preempted, S::group_of(group))
    }

    /// Completes timing `slice_start` for `step`, recording any hard-to-soft
    /// fallback metric and latching `poll_driver` when an external monitor
    /// preempted this slice.
    #[inline]
    pub(super) fn complete_slice<'env, R>(
        &mut self,
        worker_metrics: &WorkerMetrics,
        slice_start: SliceStart,
        step: PollOutcome<'env, R>,
    ) -> (Outcome<R, SuspendedTask<'env, R>>, SliceReport)
    where
        R: 'env,
    {
        let (outcome, report) = self.inner.complete_slice(slice_start, step);
        #[cfg(feature = "preempt-hard")]
        if report.fell_back_to_soft() {
            worker_metrics.inc_hard_preempt_fallback_count();
        }
        #[cfg(not(feature = "preempt-hard"))]
        let _ = worker_metrics;
        if report.monitor_preempted() {
            self.poll_driver = true;
        }
        (outcome, report)
    }

    #[inline]
    pub(super) fn account_slice<S: Schedule>(
        &mut self,
        preempt: &SchedulerPreempt<S>,
        report: &SliceReport,
        accounting: SliceAccounting,
        run_guard: &FairRunToken<'_, S>,
        group: &GroupHandle,
    ) {
        self.inner.account_slice(
            &preempt.demoted,
            report,
            accounting,
            run_guard,
            S::group_of(group),
        );
    }

    #[inline]
    fn sync_metrics(&self, worker_metrics: &WorkerMetrics) {
        #[cfg(feature = "preempt-hard")]
        worker_metrics.set_suspended_queue_depth(self.inner.queue().len());
        #[cfg(not(feature = "preempt-hard"))]
        let _ = worker_metrics;
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    fn sync_suspended<S: Schedule>(
        &self,
        preempt: &SchedulerPreempt<S>,
        worker_metrics: &WorkerMetrics,
        worker_index: usize,
    ) {
        self.sync_metrics(worker_metrics);
        self.inner
            .sync_suspended_vruntime_in(&preempt.demoted, worker_index, |entry| {
                entry.group().and_then(S::group_of)
            });
    }

    pub(super) fn push_suspended<S: Schedule>(
        &mut self,
        entry: E,
        preempt: &SchedulerPreempt<S>,
        worker_metrics: &WorkerMetrics,
        worker_index: usize,
    ) {
        self.inner
            .push_suspended_in(entry, &preempt.demoted, worker_index, |e| {
                e.group().and_then(S::group_of)
            });
        self.sync_metrics(worker_metrics);
    }

    pub(super) fn pop_suspended_for_resume<'a, S: Schedule>(
        &mut self,
        preempt: &'a SchedulerPreempt<S>,
        worker_metrics: &WorkerMetrics,
        worker_index: usize,
    ) -> Option<(E, FairRunToken<'a, S>)> {
        let popped = self
            .inner
            .pop_suspended_for_resume_in(&preempt.demoted, worker_index, |e| {
                e.group().and_then(S::group_of)
            })?;
        self.sync_metrics(worker_metrics);
        Some(popped)
    }

    pub(super) fn pop_suspended_for_drain<S: Schedule>(
        &mut self,
        preempt: &SchedulerPreempt<S>,
        worker_metrics: &WorkerMetrics,
        worker_index: usize,
    ) -> Option<E> {
        let entry = self
            .inner
            .pop_suspended_for_drain_in(&preempt.demoted, worker_index, |e| {
                e.group().and_then(S::group_of)
            })?;
        self.sync_metrics(worker_metrics);
        Some(entry)
    }

    #[cfg(feature = "rt-multi-thread")]
    pub(super) fn pop_preempted<'a, S: Schedule>(
        &mut self,
        preempt: &'a SchedulerPreempt<S>,
        worker_metrics: &WorkerMetrics,
        worker_index: usize,
    ) -> Option<NextPreempted<'a, E, S>> {
        match self
            .inner
            .pop_preempted(&preempt.demoted, worker_index, |e| {
                e.group().and_then(S::group_of)
            })? {
            PreemptedWork::Suspended(entry, guard) => {
                self.sync_metrics(worker_metrics);
                Some(NextPreempted::Suspended(entry, guard))
            }
            PreemptedWork::Demoted(item, guard) => {
                // SAFETY: Only tasks belonging to scheduler `S` are pushed into
                // this runtime's `demoted` queue.
                Some(NextPreempted::Demoted(unsafe { S::from_item(item) }, guard))
            }
        }
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(super) fn sync_suspended_state<S: Schedule>(
        &self,
        preempt: &SchedulerPreempt<S>,
        worker_metrics: &WorkerMetrics,
        worker_index: usize,
    ) {
        self.sync_suspended(preempt, worker_metrics, worker_index);
    }

    #[cfg(feature = "rt-multi-thread")]
    pub(super) fn drain_suspended_with<'env, S: Schedule, R>(
        &mut self,
        preempt: &SchedulerPreempt<S>,
        worker_metrics: &WorkerMetrics,
        worker_index: usize,
        sync_shared: bool,
        extract: impl FnMut(E) -> SuspendedTask<'env, R>,
    ) where
        R: 'env,
    {
        let drained = self.inner.drain_suspended_entries(extract);
        if !drained.is_empty() {
            if sync_shared {
                self.sync_suspended(preempt, worker_metrics, worker_index);
            }
            self.inner.worker_mut().drain_suspended(drained);
        }
    }
}

cfg_preempt_fair! {
    #[track_caller]
    pub(super) fn bind_task_in_group<F, S: Schedule>(
        owned: &crate::runtime::task::OwnedTasks<S>,
        scheduler: S,
        task_hooks: &crate::runtime::TaskHooks,
        future: F,
        id: crate::runtime::task::Id,
        spawned_at: crate::runtime::task::SpawnLocation,
        group: crate::loom::sync::Arc<crate::runtime::task_group::TaskGroupInner>,
    ) -> (crate::task::JoinHandle<F::Output>, Option<Notified<S>>)
    where
        F: crate::future::Future + Send + 'static,
        F::Output: Send + 'static,
    {
        let (handle, notified) = owned.bind_with_group(future, scheduler, id, spawned_at, group);

        task_hooks.spawn(&crate::runtime::TaskMeta {
            id,
            spawned_at,
            #[cfg(all(tokio_unstable, feature = "schedule-latency"))]
            schedule_latency: None,
            _phantom: Default::default(),
        });

        (handle, notified)
    }
}

impl super::Handle {
    cfg_preempt_fair! {
        #[track_caller]
        pub(in crate::runtime) fn spawn_in_group<F>(
            &self,
            future: F,
            id: crate::runtime::task::Id,
            spawned_at: crate::runtime::task::SpawnLocation,
            group: crate::loom::sync::Arc<crate::runtime::task_group::TaskGroupInner>,
        ) -> crate::task::JoinHandle<F::Output>
        where
            F: crate::future::Future + Send + 'static,
            F::Output: Send + 'static,
        {
            match self {
                Self::CurrentThread(h) => {
                    super::current_thread::Handle::spawn_in_group(h, future, id, spawned_at, group)
                }

                #[cfg(feature = "rt-multi-thread")]
                Self::MultiThread(h) => {
                    super::multi_thread::Handle::spawn_in_group(h, future, id, spawned_at, group)
                }
            }
        }

        pub(in crate::runtime) fn min_vruntime_ns(&self) -> u64 {
            match self {
                Self::CurrentThread(h) => h.min_vruntime_ns(),

                #[cfg(feature = "rt-multi-thread")]
                Self::MultiThread(h) => h.min_vruntime_ns(),
            }
        }
    }

    pub(crate) fn unregister_preempt(&self) {
        match *self {
            Self::CurrentThread(_) => {}

            #[cfg(feature = "rt-multi-thread")]
            Self::MultiThread(ref h) => h.unregister_preempt(),
        }
    }

    cfg_unstable_metrics! {
        pub(crate) fn demoted_queue_depth(&self) -> usize {
            match self {
                Self::CurrentThread(h) => h.demoted_queue_depth(),

                #[cfg(feature = "rt-multi-thread")]
                Self::MultiThread(h) => h.demoted_queue_depth(),
            }
        }
    }
}
