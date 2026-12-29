//! Runtime-level preemption host port ([`PreemptHost`]) and shared runtime
//! state ([`PreemptRuntime`]).

use super::demoted::{DemotedState, TokioWorkerSched};
use super::{ActivityParkGuard, TokioMode};
use crate::loom::sync::Arc;
use crate::runtime::task::{Notified, Schedule};
use crate::runtime::{context, driver, Config, MetricsBatch};
use crate::task::coop;

use preempt::monitor::{ClockMode, WorkDemand, DEFAULT_TICK_INTERVAL};
use preempt::worker::{Mode, Worker};
use preempt::Host;
use preempt_sched::driver::{PollStep, WorkerSched};
use preempt_sched::pacer::{PacerConfig, DEFAULT_SUSPENDED_CAP};

use std::io;
use std::num::NonZeroUsize;
use std::sync::OnceLock;
use std::time::Duration;

pub(crate) type WorkerEnterError = <TokioMode as Mode>::Error;

/// Records soft/hard preemption metrics for one completed or suspended
/// [`PollStep`].
#[inline]
pub(crate) fn record_poll_step_metrics<R>(step: &PollStep<R>, metrics: &mut MetricsBatch) {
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

/// Narrow scheduler port exposing global work demand for `Sysmon`.
pub(crate) trait PreemptHost: Schedule + Sized {
    fn global_work_demand(&self) -> WorkDemand;
}

/// Unified scheduler-level preemption core shared by `current_thread` and
/// `multi_thread`, pairing [`Host<TokioMode>`] with [`DemotedState`].
pub(crate) struct PreemptRuntime<H: PreemptHost> {
    pub(super) enabled: bool,
    pub(super) host: OnceLock<Host<TokioMode>>,
    slice: Duration,
    pacer_config: PacerConfig,
    suspended_cap: NonZeroUsize,
    pub(super) demoted: DemotedState<H>,
}

impl<H: PreemptHost> PreemptRuntime<H> {
    pub(crate) fn new(slot_capacity: usize, config: &Config) -> Self {
        let enabled = config.preemption.is_some();
        let (slice, pacer_config, suspended_cap) = match config.preemption {
            Some(ref cfg) => (
                cfg.slice(),
                cfg.pacer_config_effective(),
                cfg.suspended_cap_value(),
            ),
            None => (
                DEFAULT_TICK_INTERVAL,
                PacerConfig::default(),
                DEFAULT_SUSPENDED_CAP,
            ),
        };
        Self {
            enabled,
            host: OnceLock::new(),
            slice,
            pacer_config,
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
                weak.upgrade()
                    .map_or(WorkDemand::NONE, |h| h.global_work_demand())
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
        self.slice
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

    fn enter_sched<'env, R: 'env, O>(
        &self,
        worker: &mut Worker<'_, TokioMode>,
        f: impl FnOnce(TokioWorkerSched<'env, '_, '_, R, H>) -> O,
    ) -> O {
        let slice = self.slice();
        let clock_mode = self.clock_mode();
        let pacer_config = self.pacer_config;
        let cap = self.suspended_cap;

        #[cfg(feature = "preempt-fair")]
        let sched = WorkerSched::fair(worker, self.demoted.register_worker(clock_mode), slice)
            .with_pacer_config(pacer_config)
            .with_suspended_cap(cap);

        #[cfg(not(feature = "preempt-fair"))]
        let sched = WorkerSched::fifo_in_cluster(
            worker,
            self.demoted.queue(),
            self.demoted.cluster(),
            slice,
            clock_mode,
        )
        .with_pacer_config(pacer_config)
        .with_suspended_cap(cap);

        f(sched)
    }

    /// Registers the calling OS thread on the configured [`Host`], creates its
    /// concrete [`TokioWorkerSched`], and invokes `f`.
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
        f: impl FnOnce(TokioWorkerSched<'env, '_, '_, R, H>) -> O,
    ) -> Option<Result<O, WorkerEnterError>> {
        let host = self.host.get()?;
        if allow_soft_fallback {
            Some(Ok(host.run_worker_or_soft(|worker, fallback_err| {
                if fallback_err.is_some() {
                    on_soft_fallback();
                }
                self.enter_sched(worker, f)
            })))
        } else {
            Some(host.run_worker(|worker| self.enter_sched(worker, f)))
        }
    }

    /// Registers the calling OS thread on the configured [`Host`] in
    /// cooperative (`Soft`) execution mode, creates its [`TokioWorkerSched`],
    /// and invokes `f`.
    ///
    /// Used when `current_thread::block_on` is entered inside an outer
    /// `task_local!` `sync_scope` or active `taskdump` trace so hard
    /// preemption never switches stacks or disturbs caller-stack TLS frames.
    #[cfg(feature = "preempt-hard")]
    pub(crate) fn run_soft_worker<'env, R: 'env, O>(
        &self,
        f: impl FnOnce(TokioWorkerSched<'env, '_, '_, R, H>) -> O,
    ) -> Option<O> {
        let host = self.host.get()?;
        Some(host.run_worker_soft(|worker| self.enter_sched(worker, f)))
    }

    /// Demotes a `yield_now()` task when soft preemption is active on this
    /// poll, running `on_demote` before pushing into the demoted queue.
    #[inline]
    pub(crate) fn try_demote_yield(
        &self,
        task: Notified<H>,
        on_demote: impl FnOnce(&Notified<H>),
    ) -> Result<(), Notified<H>> {
        if self.enabled && coop::should_preempt() {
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

        #[cfg(feature = "preempt-fair")]
        {
            self.try_demote_sticky(task)
        }
        #[cfg(not(feature = "preempt-fair"))]
        {
            Err(task)
        }
    }
}
