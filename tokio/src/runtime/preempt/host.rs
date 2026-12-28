//! Runtime-level preemption host port ([`PreemptHost`]) and shared runtime
//! state ([`PreemptRuntime`]).

use super::demoted::{DemotedState, TokioDemotedTurn, TokioReadyTurn, TokioTurnDriver};
use super::{ActivityParkGuard, TokioMode};
use crate::loom::sync::Arc;
use crate::runtime::metrics::ScheduleLatencyInstant;
use crate::runtime::task::{LocalNotified, Notified, Schedule};
use crate::runtime::{context, driver, Config, MetricsBatch};
use crate::task::coop;

use preempt::monitor::{ClockMode, DEFAULT_TICK_INTERVAL};
#[cfg(feature = "rt-multi-thread")]
use preempt::worker::WorkerHandoff;
use preempt::worker::{Mode, Worker};
use preempt::Host;
use preempt_sched::driver::{PollStep, TurnDriver};
use preempt_sched::pacer::{DemotionBudget, DEFAULT_SUSPENDED_CAP};

use std::io;
use std::num::NonZeroUsize;
use std::sync::OnceLock;
use std::time::Duration;

pub(crate) type WorkerEnterError = <TokioMode as Mode>::Error;

/// Worker-local preemption counters updated after each poll or resume slice.
pub(crate) trait PreemptSliceMetrics {
    fn inc_soft_preempt_count(&mut self);

    #[cfg(feature = "preempt-hard")]
    fn inc_hard_preempt_count(&mut self);
}

impl PreemptSliceMetrics for MetricsBatch {
    #[inline]
    fn inc_soft_preempt_count(&mut self) {
        MetricsBatch::inc_soft_preempt_count(self);
    }

    #[cfg(feature = "preempt-hard")]
    #[inline]
    fn inc_hard_preempt_count(&mut self) {
        MetricsBatch::inc_hard_preempt_count(self);
    }
}

/// Records soft/hard preemption metrics for one completed or suspended
/// [`PollStep`].
#[inline]
pub(crate) fn record_poll_step_metrics<R>(
    step: &PollStep<R>,
    metrics: &mut impl PreemptSliceMetrics,
) {
    match step {
        PollStep::Completed { signaled: true, .. } => metrics.inc_soft_preempt_count(),
        PollStep::Completed {
            signaled: false, ..
        } => {}
        PollStep::Suspended { .. } => {
            #[cfg(feature = "preempt-hard")]
            metrics.inc_hard_preempt_count();
        }
    }
}

cfg_io_driver_impl! {
    #[inline]
    fn io_driver_enabled(driver: &driver::Handle) -> bool {
        driver.io.as_ref().is_some()
    }
}

cfg_not_io_driver! {
    #[inline]
    fn io_driver_enabled(_driver: &driver::Handle) -> bool {
        false
    }
}

/// Returns `true` if either the I/O or timer driver is enabled on `driver`.
#[inline]
pub(crate) fn is_io_or_time_enabled(driver: &driver::Handle) -> bool {
    #[cfg(feature = "time")]
    {
        io_driver_enabled(driver) || driver.time.is_some()
    }
    #[cfg(not(feature = "time"))]
    {
        io_driver_enabled(driver)
    }
}

/// Narrow scheduler port exposing global work availability for `Sysmon`.
pub(crate) trait PreemptHost: Schedule + Sized {
    fn has_global_work(&self) -> bool;
}

/// Unified scheduler-level preemption core shared by `current_thread` and
/// `multi_thread`, pairing [`Host<TokioMode>`] with [`DemotedState`].
pub(crate) struct PreemptRuntime<H: PreemptHost> {
    enabled: bool,
    host: OnceLock<Host<TokioMode>>,
    slice: Duration,
    demotion_budget: DemotionBudget,
    suspended_cap: NonZeroUsize,
    demoted: DemotedState<H>,
}

impl<H: PreemptHost> PreemptRuntime<H> {
    pub(crate) fn new(slot_capacity: usize, config: &Config) -> Self {
        let enabled = config.preemption.is_some();
        let (slice, demotion_budget, suspended_cap) = match config.preemption {
            Some(ref cfg) => (
                cfg.slice(),
                cfg.demotion_budget_effective(),
                cfg.suspended_cap_value(),
            ),
            None => (
                DEFAULT_TICK_INTERVAL,
                DemotionBudget::default(),
                DEFAULT_SUSPENDED_CAP,
            ),
        };
        Self {
            enabled,
            host: OnceLock::new(),
            slice,
            demotion_budget,
            suspended_cap,
            demoted: DemotedState::new(slot_capacity, slice),
        }
    }

    pub(crate) fn start_arc<T: Send + Sync + 'static>(
        &self,
        handle: &Arc<T>,
        config: &Config,
        worker_capacity: usize,
    ) -> io::Result<()>
    where
        Arc<T>: PreemptHost,
    {
        if let Some(ref preempt_cfg) = config.preemption {
            let weak = Arc::downgrade(handle);
            let host = preempt_cfg.build_host(worker_capacity, move || {
                weak.upgrade().is_some_and(|h| h.has_global_work())
            })?;
            let _ = self.host.set(host);
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[cfg(all(feature = "rt-multi-thread", feature = "preempt-hard"))]
    #[inline]
    pub(crate) fn is_hard(&self) -> bool {
        self.host.get().is_some_and(Host::is_hard)
    }

    #[inline]
    pub(crate) fn slice(&self) -> Duration {
        self.host.get().map_or(self.slice, Host::slice)
    }

    #[inline]
    pub(crate) fn clock_mode(&self) -> ClockMode {
        self.host.get().map_or(ClockMode::Wall, Host::clock_mode)
    }

    #[inline]
    pub(crate) fn park_guard(&self, duration: Option<Duration>) -> Option<ActivityParkGuard<'_>> {
        if !self.enabled || !duration.is_none_or(|d| !d.is_zero()) {
            return None;
        }
        self.host.get().and_then(Host::park_guard)
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(crate) fn begin_handoff(
        &self,
        #[cfg(feature = "preempt-fair")] fair_worker_index: Option<usize>,
    ) -> Option<WorkerHandoff> {
        if !self.enabled {
            return None;
        }
        let host = self.host.get()?;
        #[cfg(feature = "preempt-fair")]
        {
            Some(self.demoted.begin_handoff(host, fair_worker_index))
        }
        #[cfg(not(feature = "preempt-fair"))]
        {
            Some(self.demoted.begin_handoff(host))
        }
    }

    fn enter_driver<'env, R: 'env, O>(
        &self,
        worker: &mut Worker<'_, TokioMode>,
        f: impl FnOnce(TokioTurnDriver<'env, '_, '_, R, H>) -> O,
    ) -> O {
        let slice = self.slice();
        let clock_mode = self.clock_mode();
        let budget = self.demotion_budget;
        let cap = self.suspended_cap;

        #[cfg(feature = "preempt-fair")]
        let driver = TurnDriver::fair(worker, self.demoted.register_worker(clock_mode), slice)
            .with_budget(budget)
            .with_suspended_cap(cap);

        #[cfg(not(feature = "preempt-fair"))]
        let driver = TurnDriver::fifo(worker, self.demoted.queue(), slice, clock_mode)
            .with_budget(budget)
            .with_suspended_cap(cap);

        f(driver)
    }

    /// Registers the calling OS thread on the configured [`Host`], creates its
    /// concrete [`TokioTurnDriver`], and invokes `f`.
    ///
    /// When `allow_soft_fallback` is `true` and OS hard-preemption worker entry
    /// fails (for example on a replacement `block_in_place` thread or nested
    /// `current_thread::block_on`), runs `on_soft_fallback` and falls back
    /// inline to cooperative execution on the same `Worker<'_, TokioMode>`
    /// type.
    pub(crate) fn run_worker<'env, R: 'env, O>(
        &self,
        allow_soft_fallback: bool,
        on_soft_fallback: impl FnOnce(),
        f: impl FnOnce(TokioTurnDriver<'env, '_, '_, R, H>) -> O,
    ) -> Option<Result<O, WorkerEnterError>> {
        let host = self.host.get()?;
        if allow_soft_fallback {
            Some(Ok(host.run_worker_or_soft(|worker, fallback_err| {
                if fallback_err.is_some() {
                    on_soft_fallback();
                }
                self.enter_driver(worker, f)
            })))
        } else {
            Some(host.run_worker(|worker| self.enter_driver(worker, f)))
        }
    }

    /// Registers the calling OS thread on the configured [`Host`] in
    /// cooperative (`Soft`) execution mode, creates its [`TokioTurnDriver`],
    /// and invokes `f`.
    ///
    /// Used when `current_thread::block_on` is entered inside an outer
    /// `task_local!` `sync_scope` or active `taskdump` trace so hard
    /// preemption never switches stacks or disturbs caller-stack TLS frames.
    #[cfg(feature = "preempt-hard")]
    pub(crate) fn run_soft_worker<'env, R: 'env, O>(
        &self,
        f: impl FnOnce(TokioTurnDriver<'env, '_, '_, R, H>) -> O,
    ) -> Option<O> {
        let host = self.host.get()?;
        Some(host.run_worker_soft(|worker| self.enter_driver(worker, f)))
    }

    #[inline]
    pub(crate) fn has_demoted(&self) -> bool {
        self.enabled && self.demoted.has_tasks()
    }

    #[inline]
    pub(crate) fn demoted_len(&self) -> usize {
        self.demoted.len()
    }

    #[inline]
    pub(crate) fn push_demoted(&self, task: Notified<H>) {
        self.demoted.push(task);
    }

    #[inline]
    pub(crate) fn try_demote_sticky(&self, task: Notified<H>) -> Result<(), Notified<H>> {
        if !self.is_enabled() {
            return Err(task);
        }
        self.demoted.try_demote_sticky(task)
    }

    /// Demotes a `yield_now()` task when soft preemption is active on this
    /// poll, running `on_demote` before pushing into the demoted queue.
    #[inline]
    pub(crate) fn try_demote_yield(
        &self,
        task: Notified<H>,
        on_demote: impl FnOnce(&Notified<H>),
    ) -> Result<(), Notified<H>> {
        if self.is_enabled() && coop::was_preempted() {
            on_demote(&task);
            context::mark_poll_demoted();
            self.push_demoted(task);
            Ok(())
        } else {
            Err(task)
        }
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(crate) fn try_schedule_demoted(
        &self,
        task: Notified<H>,
        is_yield: bool,
    ) -> Result<(), Notified<H>> {
        let task = if is_yield {
            match self.try_demote_yield(task, |_| {}) {
                Ok(()) => return Ok(()),
                Err(task) => task,
            }
        } else {
            task
        };

        self.try_demote_sticky(task)
    }

    #[inline]
    pub(crate) fn close_demoted(&self) {
        self.demoted.close();
    }

    pub(crate) fn drain_demoted(&self, on_item: impl FnMut(Notified<H>)) {
        self.demoted.drain(on_item);
    }

    #[inline]
    pub(crate) fn demoted_scheduled_at<R>(
        &self,
        turn: &TokioDemotedTurn<'_, '_, '_, '_, R, H>,
    ) -> ScheduleLatencyInstant {
        self.demoted.demoted_scheduled_at(turn)
    }

    #[inline]
    pub(crate) fn poll_ready_or_soft<'env, R: 'env>(
        &self,
        turn: TokioReadyTurn<'_, 'env, '_, '_, R, H>,
        f: impl FnOnce() -> R + 'env,
        is_demoted: impl FnOnce(&R, bool) -> bool,
    ) -> (PollStep<R>, Option<WorkerEnterError>) {
        self.demoted.poll_ready_or_soft(turn, f, is_demoted)
    }

    #[inline]
    pub(crate) fn poll_ready_task_or_soft<'env, R: 'env>(
        &self,
        turn: TokioReadyTurn<'_, 'env, '_, '_, R, H>,
        task: LocalNotified<H>,
        f: impl FnOnce(LocalNotified<H>) -> R + 'env,
        is_demoted: impl FnOnce(&R, bool) -> bool,
    ) -> (PollStep<R>, Option<WorkerEnterError>)
    where
        H: 'env,
    {
        self.demoted
            .poll_ready_task_or_soft(turn, task, f, is_demoted)
    }

    #[inline]
    pub(crate) fn poll_demoted_or_soft<'env, R: 'env>(
        &self,
        turn: TokioDemotedTurn<'_, 'env, '_, '_, R, H>,
        f: impl FnOnce(Notified<H>) -> R + 'env,
    ) -> (PollStep<R>, Option<WorkerEnterError>) {
        self.demoted.poll_demoted_or_soft(turn, f)
    }

    cfg_preempt_fair! {
        #[cfg(feature = "rt-multi-thread")]
        #[inline]
        pub(crate) fn fair_worker_index<R>(
            &self,
            driver: &TokioTurnDriver<'_, '_, '_, R, H>,
        ) -> Option<usize> {
            self.demoted.fair_worker_index(driver)
        }

        #[inline]
        pub(crate) fn create_task_group(
            &self,
            queue: super::task_group::GroupQueue,
            config: preempt_sched::wfq::FairConfig,
        ) -> Arc<super::task_group::TaskGroupInner> {
            self.demoted.create_group(queue, config)
        }

        #[inline]
        pub(crate) fn fast_poll_threshold(&self) -> Option<Duration> {
            self.enabled.then(|| self.demoted.fast_poll_threshold())
        }
    }
}
