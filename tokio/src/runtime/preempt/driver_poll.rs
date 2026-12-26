//! Cross-worker driver-poll coalescing for multi-thread preemption.

use super::host::{PreemptHost, PreemptRuntime};
use crate::loom::sync::atomic::{AtomicU64, Ordering};
use crate::runtime::scheduler::multi_thread::MaintenanceAction;

use std::time::{Duration, Instant};

/// Minimum spacing between preemption-triggered zero-timeout shared driver
/// polls across sibling workers.
const DRIVER_POLL_COALESCE_INTERVAL: Duration = Duration::from_micros(250);

/// Lock-free cross-worker coalescer preventing back-to-back zero-timeout
/// shared driver polls when a single `Sysmon` tick preempts multiple workers.
pub(super) struct DriverPollCoalescer {
    epoch: Instant,
    /// `elapsed_ns + 1`, where `0` means no poll recorded yet.
    last_poll_ns: AtomicU64,
}

impl DriverPollCoalescer {
    pub(super) fn new() -> Self {
        Self {
            epoch: Instant::now(),
            last_poll_ns: AtomicU64::new(0),
        }
    }

    fn now_ns(&self) -> u64 {
        let elapsed = u64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX - 1);
        elapsed.min(u64::MAX - 1) + 1
    }

    pub(super) fn record(&self) {
        self.last_poll_ns.store(self.now_ns(), Ordering::Relaxed);
    }

    pub(super) fn try_claim(&self, min_interval: Duration) -> bool {
        let now = self.now_ns();
        let min_ns = u64::try_from(min_interval.as_nanos()).unwrap_or(u64::MAX);
        let last = self.last_poll_ns.load(Ordering::Relaxed);
        if last != 0 && now.saturating_sub(last) < min_ns {
            return false;
        }
        self.last_poll_ns
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    }
}

/// Per-worker driver-poll coalescing policy for multi-thread preemption.
pub(crate) struct DriverPollPolicy {
    ran_ready_since_poll: bool,
}

impl DriverPollPolicy {
    pub(crate) const fn new() -> Self {
        Self {
            ran_ready_since_poll: false,
        }
    }

    #[inline]
    pub(crate) fn note_ready_poll(&mut self) {
        self.ran_ready_since_poll = true;
    }

    #[inline]
    pub(crate) fn note_driver_poll(&mut self) {
        self.ran_ready_since_poll = false;
    }

    pub(in crate::runtime) fn decide_maintenance<H: PreemptHost>(
        &mut self,
        due_maintenance: bool,
        preempt_requested: bool,
        has_ready_work: bool,
        host: &H,
        runtime: &PreemptRuntime<H>,
    ) -> MaintenanceAction {
        if !preempt_requested && !due_maintenance {
            return MaintenanceAction::Skip;
        }
        if !due_maintenance && !Self::can_poll_for_preempt(host, runtime) {
            return MaintenanceAction::DeferOnly {
                wake_deferred: !has_ready_work,
            };
        }
        if due_maintenance {
            runtime.record_driver_poll();
        }
        self.note_driver_poll();
        MaintenanceAction::ParkYield {
            wake_deferred: due_maintenance || !has_ready_work,
        }
    }

    pub(crate) fn should_poll_before_preempted<H: PreemptHost>(
        &mut self,
        host: &H,
        runtime: &PreemptRuntime<H>,
    ) -> bool {
        if !host.has_driver() {
            return false;
        }
        if host.has_per_worker_timer() {
            self.note_driver_poll();
            return true;
        }
        if host.is_driver_parked() {
            return false;
        }
        if self.ran_ready_since_poll {
            runtime.record_driver_poll();
            self.note_driver_poll();
            return true;
        }
        if runtime.try_claim_driver_poll(DRIVER_POLL_COALESCE_INTERVAL) {
            self.note_driver_poll();
            true
        } else {
            false
        }
    }

    #[inline]
    pub(crate) fn can_poll_for_preempt<H: PreemptHost>(
        host: &H,
        runtime: &PreemptRuntime<H>,
    ) -> bool {
        if !host.has_driver() {
            return false;
        }
        if host.has_per_worker_timer() {
            return true;
        }
        !host.is_driver_parked() && runtime.try_claim_driver_poll(DRIVER_POLL_COALESCE_INTERVAL)
    }
}
