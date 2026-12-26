//! Runtime-level preemption host port ([`PreemptHost`]) and shared runtime
//! state ([`PreemptRuntime`]).

use super::demoted::DemotedStore;
#[cfg(feature = "rt-multi-thread")]
use super::driver_poll::DriverPollCoalescer;
#[cfg(feature = "rt-multi-thread")]
use super::OwnedActivityParkGuard;
use super::{
    ActivityParkGuard, DemotedQueue, PreemptContext, PreemptState, SlotHints, WorkerTurn, TOKIO_TLS,
};
use crate::loom::sync::Arc;
use crate::runtime::context;
use crate::runtime::task::{Notified, Schedule};
use crate::runtime::Config;
use crate::task::coop;

use std::io;
use std::sync::OnceLock;
use std::time::Duration;

/// Narrow scheduler port exposing only the scheduler state needed by
/// [`PreemptRuntime`] and driver-poll coalescing.
pub(crate) trait PreemptHost: Schedule + Sized {
    fn work_snapshot(&self, hints: SlotHints) -> PreemptContext;
    fn has_driver(&self) -> bool;
    #[cfg(feature = "rt-multi-thread")]
    fn has_per_worker_timer(&self) -> bool {
        false
    }
    #[cfg(feature = "rt-multi-thread")]
    fn is_driver_parked(&self) -> bool {
        false
    }
}

/// Unified scheduler-level preemption core shared by `current_thread` and
/// `multi_thread`, pairing [`PreemptState`] (`RuntimeHost<TokioTls>`) with
/// [`DemotedQueue`] and (on `rt-multi-thread`) cross-worker driver-poll
/// coalescing.
pub(crate) struct PreemptRuntime<H: PreemptHost> {
    host: OnceLock<PreemptState>,
    demoted: DemotedQueue<<H as DemotedStore>::Queue>,
    #[cfg(feature = "rt-multi-thread")]
    driver_poll: DriverPollCoalescer,
}

impl<H: PreemptHost> PreemptRuntime<H> {
    pub(crate) fn new(worker_count: usize, config: &Config) -> Self {
        let mut demoted = DemotedQueue::new(H::new_queue(), worker_count);
        if let Some(ref preempt_cfg) = config.preemption {
            demoted = demoted.with_slice_quantum(preempt_cfg.target_slice());
        }
        Self {
            host: OnceLock::new(),
            demoted,
            #[cfg(feature = "rt-multi-thread")]
            driver_poll: DriverPollCoalescer::new(),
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
            let state =
                PreemptState::start(preempt_cfg, TOKIO_TLS, worker_capacity, move |hints| {
                    weak.upgrade()
                        .map(|h| h.work_snapshot(hints))
                        .unwrap_or_default()
                })?;
            let _ = self.host.set(state);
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
        self.host.get().is_some_and(PreemptState::is_hard)
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(crate) fn startup_handshake(&self) -> super::StartupHandshake {
        #[cfg(feature = "preempt-hard")]
        {
            super::StartupHandshake::new(self.is_hard())
        }
        #[cfg(not(feature = "preempt-hard"))]
        {
            super::StartupHandshake::new(false)
        }
    }

    pub(crate) fn unregister(&self) {
        if let Some(host) = self.host.get() {
            host.unregister();
        }
    }

    #[inline]
    pub(crate) fn park_guard(&self, duration: Option<Duration>) -> Option<ActivityParkGuard<'_>> {
        if !duration.is_none_or(|d| !d.is_zero()) {
            return None;
        }
        self.host.get().and_then(PreemptState::park_guard)
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(crate) fn owned_park_guard(&self) -> Option<OwnedActivityParkGuard> {
        self.host.get().and_then(PreemptState::owned_park_guard)
    }

    /// Registers the calling OS thread, installs both `preempt`'s slot lease
    /// and Tokio's active preemption TLS, enters the preemption backend with a
    /// fresh [`WorkerTurn`], and optionally degrades to a soft backend when
    /// `allow_soft_fallback` is `true` (passing `fell_back = true` to `f`).
    pub(crate) fn enter_worker<E, R>(
        &self,
        allow_soft_fallback: bool,
        mut f: impl FnMut(WorkerTurn<'_, '_, E>, bool) -> R,
    ) -> Option<io::Result<R>> {
        let host = self.host.get()?;
        let lease = host.register_worker();
        Some(lease.scope(|| {
            context::with_active_preempt(lease.slot(), lease.gate(), || {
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

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(crate) fn record_driver_poll(&self) {
        self.driver_poll.record();
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(crate) fn try_claim_driver_poll(&self, min_interval: Duration) -> bool {
        self.driver_poll.try_claim(min_interval)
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
        H::push_demoted(&self.demoted, task);
    }

    #[inline]
    pub(crate) fn try_demote_sticky(&self, task: Notified<H>) -> Result<(), Notified<H>> {
        if !self.is_enabled() {
            return Err(task);
        }
        H::try_demote_sticky(&self.demoted, task)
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
        H::drain_demoted(&self.demoted, on_item);
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(crate) fn detach_worker(&self, worker_index: usize) {
        self.demoted.detach_worker(worker_index);
    }

    cfg_preempt_fair! {
        #[inline]
        pub(crate) fn min_vruntime_ns(&self) -> u64 {
            self.demoted.min_vruntime()
        }

        #[inline]
        pub(crate) fn fast_poll_threshold(&self) -> Duration {
            self.demoted.fast_poll_threshold()
        }
    }

    #[inline]
    pub(super) fn demoted(&self) -> &DemotedQueue<<H as DemotedStore>::Queue> {
        &self.demoted
    }
}
