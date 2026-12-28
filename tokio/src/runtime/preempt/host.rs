//! Runtime-level preemption host port ([`PreemptHost`]) and shared runtime
//! state ([`PreemptRuntime`]).

use super::demoted::{DemotedState, TokioDemotedSource};
#[cfg(feature = "rt-multi-thread")]
use super::OwnedActivityParkGuard;
#[cfg(feature = "preempt-hard")]
use super::TokioTls;
use super::ActivityParkGuard;
use crate::loom::sync::Arc;
use crate::runtime::task::{Notified, Schedule};
use crate::runtime::{context, driver, Config, MetricsBatch};
use crate::task::coop;

use preempt::monitor::{ClockMode, DEFAULT_TICK_INTERVAL};
#[cfg(feature = "preempt-hard")]
use preempt::worker::{HardError, HardMode};
use preempt::worker::{Mode, SoftMode, Worker};
use preempt::Host;
use preempt_sched::driver::{PollStep, TurnDriver};
use preempt_sched::pacer::{DemotionBudget, DEFAULT_SUSPENDED_CAP};

use std::io;
use std::num::NonZeroUsize;
use std::sync::OnceLock;
use std::time::Duration;

#[cfg(feature = "preempt-hard")]
pub(crate) type WorkerEnterError = HardError;
#[cfg(not(feature = "preempt-hard"))]
pub(crate) type WorkerEnterError = std::convert::Infallible;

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

/// Concrete compile-time monomorphized host wrapper storing either
/// `Host<SoftMode>` or (under `preempt-hard`) `Host<HardMode<TokioTls>>`.
pub(crate) enum TokioHost {
    Soft(Host<SoftMode>),
    #[cfg(feature = "preempt-hard")]
    Hard(Host<HardMode<TokioTls>>),
}

impl TokioHost {
    #[inline]
    fn slice(&self) -> Duration {
        match self {
            Self::Soft(host) => host.slice(),
            #[cfg(feature = "preempt-hard")]
            Self::Hard(host) => host.slice(),
        }
    }

    #[inline]
    fn clock_mode(&self) -> ClockMode {
        match self {
            Self::Soft(host) => host.clock_mode(),
            #[cfg(feature = "preempt-hard")]
            Self::Hard(host) => host.clock_mode(),
        }
    }

    #[cfg(all(feature = "rt-multi-thread", feature = "preempt-hard"))]
    #[inline]
    fn is_hard(&self) -> bool {
        match self {
            Self::Soft(_) => false,
            Self::Hard(host) => host.is_hard(),
        }
    }

    #[inline]
    fn park_guard(&self) -> Option<ActivityParkGuard<'_>> {
        match self {
            Self::Soft(host) => host.park_guard(),
            #[cfg(feature = "preempt-hard")]
            Self::Hard(host) => host.park_guard(),
        }
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    fn owned_park_guard(&self) -> Option<OwnedActivityParkGuard> {
        match self {
            Self::Soft(host) => host.owned_park_guard(),
            #[cfg(feature = "preempt-hard")]
            Self::Hard(host) => host.owned_park_guard(),
        }
    }
}

#[cfg(feature = "preempt-hard")]
fn run_soft_fallback<R>(
    host: &Host<HardMode<TokioTls>>,
    f: impl FnOnce(&mut Worker<'_, SoftMode>) -> R,
) -> R {
    let lease = host.registry().register();
    let active = host.activity().map(preempt::monitor::Activity::active_guard);
    let result = match SoftMode.run(lease.slot(), f) {
        Ok(output) => output,
        Err(never) => match never {},
    };
    drop(active);
    drop(lease);
    result
}

/// Callback receiving a monomorphized [`TurnDriver`] inside a worker thread
/// scope entered via [`PreemptRuntime::run_worker`].
pub(crate) trait TurnDriverVisitor<'env, R: 'env, H: PreemptHost> {
    type Output;

    fn visit<'w, 'slot, M, D>(
        self,
        driver: TurnDriver<'env, 'w, 'slot, R, M, D>,
    ) -> Self::Output
    where
        M: Mode,
        D: TokioDemotedSource<H>;
}

/// Unified scheduler-level preemption core shared by `current_thread` and
/// `multi_thread`, pairing [`TokioHost`] with [`DemotedState`].
pub(crate) struct PreemptRuntime<H: PreemptHost> {
    host: OnceLock<TokioHost>,
    slice: Duration,
    demotion_budget: DemotionBudget,
    suspended_cap: NonZeroUsize,
    demoted: DemotedState<H>,
}

impl<H: PreemptHost> PreemptRuntime<H> {
    pub(crate) fn new(slot_capacity: usize, config: &Config) -> Self {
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
        self.host.get().is_some()
    }

    #[cfg(all(feature = "rt-multi-thread", feature = "preempt-hard"))]
    #[inline]
    pub(crate) fn is_hard(&self) -> bool {
        self.host.get().is_some_and(TokioHost::is_hard)
    }

    #[inline]
    pub(crate) fn slice(&self) -> Duration {
        self.host.get().map_or(self.slice, TokioHost::slice)
    }

    #[inline]
    pub(crate) fn clock_mode(&self) -> ClockMode {
        self.host
            .get()
            .map_or(ClockMode::Wall, TokioHost::clock_mode)
    }

    #[inline]
    pub(crate) fn demotion_budget(&self) -> DemotionBudget {
        self.demotion_budget
    }

    #[inline]
    pub(crate) fn park_guard(&self, duration: Option<Duration>) -> Option<ActivityParkGuard<'_>> {
        if !duration.is_none_or(|d| !d.is_zero()) {
            return None;
        }
        self.host.get().and_then(TokioHost::park_guard)
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(crate) fn owned_park_guard(&self) -> Option<OwnedActivityParkGuard> {
        self.host.get().and_then(TokioHost::owned_park_guard)
    }

    fn enter_driver<'env, R: 'env, M: Mode, V: TurnDriverVisitor<'env, R, H>>(
        &self,
        worker: &mut Worker<'_, M>,
        visitor: V,
    ) -> V::Output {
        let slice = self.slice();
        let clock_mode = self.clock_mode();
        let budget = self.demotion_budget;
        let cap = self.suspended_cap;

        #[cfg(feature = "preempt-fair")]
        {
            match self.demoted.register_worker(clock_mode) {
                Ok(fair_worker) => {
                    let driver = TurnDriver::fair(worker, fair_worker, slice)
                        .with_budget(budget)
                        .with_suspended_cap(cap);
                    visitor.visit(driver)
                }
                Err(_) => {
                    let fallback = self.demoted.fallback_queue();
                    let driver = TurnDriver::fifo(worker, &fallback, slice, clock_mode)
                        .with_budget(budget)
                        .with_suspended_cap(cap);
                    visitor.visit(driver)
                }
            }
        }

        #[cfg(not(feature = "preempt-fair"))]
        {
            let driver = TurnDriver::fifo(worker, self.demoted.queue(), slice, clock_mode)
                .with_budget(budget)
                .with_suspended_cap(cap);
            visitor.visit(driver)
        }
    }

    /// Registers the calling OS thread on the configured [`Host`], creates its
    /// [`TurnDriver`], and invokes `visitor`.
    ///
    /// When `allow_soft_fallback` is `true` and OS hard-preemption worker entry
    /// fails (for example on a replacement `block_in_place` thread or nested
    /// `current_thread::block_on`), runs `on_soft_fallback` and falls back to
    /// `SoftMode` on the same [`SlotRegistry`] and `Sysmon` activity.
    pub(crate) fn run_worker<'env, R: 'env, V: TurnDriverVisitor<'env, R, H>>(
        &self,
        allow_soft_fallback: bool,
        on_soft_fallback: impl FnOnce(),
        visitor: V,
    ) -> Option<Result<V::Output, WorkerEnterError>> {
        let host = self.host.get()?;
        match host {
            TokioHost::Soft(host) => {
                let _ = (allow_soft_fallback, on_soft_fallback);
                Some(Ok(host.run_soft_worker(|worker| {
                    self.enter_driver(worker, visitor)
                })))
            }
            #[cfg(feature = "preempt-hard")]
            TokioHost::Hard(host) => {
                let mut visitor = Some(visitor);
                match host.run_worker(|worker| {
                    let v = visitor.take().expect("visitor consumed once");
                    self.enter_driver(worker, v)
                }) {
                    Ok(out) => Some(Ok(out)),
                    Err(_err) if allow_soft_fallback => {
                        on_soft_fallback();
                        let v = visitor
                            .take()
                            .expect("visitor unused when hard worker entry fails");
                        Some(Ok(run_soft_fallback(host, |worker| {
                            self.enter_driver(worker, v)
                        })))
                    }
                    Err(err) => Some(Err(err)),
                }
            }
        }
    }

    /// Registers the calling OS thread on the configured [`Host`] in
    /// cooperative (`SoftMode`) execution mode, creates its [`TurnDriver`],
    /// and invokes `visitor`.
    ///
    /// Used when `current_thread::block_on` is entered inside an outer
    /// `task_local!` `sync_scope` or active `taskdump` trace so hard
    /// preemption never switches stacks or disturbs caller-stack TLS frames.
    #[cfg(feature = "preempt-hard")]
    pub(crate) fn run_soft_worker<'env, R: 'env, V: TurnDriverVisitor<'env, R, H>>(
        &self,
        visitor: V,
    ) -> Option<V::Output> {
        let host = self.host.get()?;
        match host {
            TokioHost::Soft(host) => Some(host.run_soft_worker(|worker| {
                self.enter_driver(worker, visitor)
            })),
            TokioHost::Hard(host) => Some(run_soft_fallback(host, |worker| {
                self.enter_driver(worker, visitor)
            })),
        }
    }

    #[inline]
    pub(crate) fn has_demoted(&self) -> bool {
        self.demoted.has_tasks()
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

    #[cfg(all(feature = "rt-multi-thread", feature = "preempt-fair"))]
    #[inline]
    pub(crate) fn detach_worker(&self, fair_worker_index: usize) {
        self.demoted.detach_worker(fair_worker_index);
    }

    cfg_preempt_fair! {
        #[inline]
        pub(crate) fn create_task_group(
            &self,
            queue: super::task_group::GroupQueue,
            config: preempt_sched::wfq::FairConfig,
        ) -> Arc<super::task_group::TaskGroupInner> {
            self.demoted.create_group(queue, config)
        }

        #[inline]
        pub(crate) fn fast_poll_threshold(&self) -> Duration {
            self.demoted.fast_poll_threshold()
        }
    }
}
