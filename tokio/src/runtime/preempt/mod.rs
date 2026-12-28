//! Unstable runtime preemption configuration and scheduler integration.
//!
//! Re-exports `preempt` and `preempt-sched`'s two-crate API
//! ([`Host`], [`HostBuilder`], [`monitor`], [`slot`], [`budget`], [`cpu_clock`],
//! [`protocol`], [`tls`], [`worker`], [`DemotionBudget`], [`SuspendedQueue`])
//! alongside Tokio's [`PreemptionConfig`]. Everything in this module is gated
//! behind `--cfg tokio_unstable` and the `preempt` Cargo feature and compiles
//! to zero overhead when disabled.
//!
//! Enabling `feature = "preempt-hard"` requires compiling with the modified
//! `preempt-std` toolchain and `-Zpreempt-mode=hybrid` (recommended), `async`,
//! or `sync`; `preempt`'s compile guard rejects stock toolchains and
//! `-Zpreempt-mode=off`.

pub use config::PreemptionConfig;
pub use preempt::monitor::{ClockMode, Monitor, PreemptAction, Schedule, WorkerSnapshot};
pub use preempt::slot::{
    checkpoint, exempt, is_requested, poll_proceed, set_local_work, should_yield, Slot,
    SlotRegistry,
};
pub use preempt::worker::{AnyMode, LostWorkerGuard, Mode, SoftMode, WorkerHandoff};
cfg_preempt_hard! {
    pub use preempt::defer;
    #[cfg(unix)]
    #[cfg_attr(docsrs, doc(cfg(unix)))]
    pub use preempt::worker::PreemptSignal;
    pub use preempt::worker::{CodeAddr, CodeRange, HardError, HardMode, PcFilter, StackConfig, StackSize};
}
pub use preempt::{
    budget, cpu_clock, monitor, protocol, slot, tls, worker, Host, HostBuilder, HostError,
};
pub use preempt_sched::pacer::{
    DemotionBudget, SuspendedQueue, TurnDecision, DEFAULT_SUSPENDED_CAP,
};

pub(crate) mod config;
pub(crate) mod demoted;
mod handle;
pub(crate) mod host;
cfg_preempt_fair! {
    pub(crate) mod task_group;
}
#[cfg(all(test, tokio_unstable, feature = "preempt-hard", not(loom)))]
mod tests;

pub(crate) use demoted::{
    TokioDemotedTurn, TokioExternalDemotedTurn, TokioReadyTurn, TokioResumeTurn, TokioTurnDriver,
};
#[cfg(feature = "rt-multi-thread")]
pub(crate) use host::PreemptSliceMetrics;
pub(crate) use host::{
    is_io_or_time_enabled, record_poll_step_metrics, PreemptHost, PreemptRuntime,
};

impl crate::runtime::Builder {
    /// Configures runtime task preemption using [`PreemptionConfig`].
    ///
    /// Accepts [`PreemptionConfig::soft`], [`PreemptionConfig::unmonitored`],
    /// or (with `feature = "preempt-hard"`) `PreemptionConfig::hard`,
    /// `PreemptionConfig::staged`, or `PreemptionConfig::unmonitored_hard`.
    ///
    /// This option requires `--cfg tokio_unstable` and the `preempt` feature
    /// flag.
    #[cfg_attr(docsrs, doc(cfg(all(tokio_unstable, feature = "preempt"))))]
    pub fn preemption(&mut self, config: PreemptionConfig) -> &mut Self {
        self.preemption = Some(config);
        self
    }
}

cfg_preempt_hard! {
    use preempt::tls::{BudgetTls, ScopeStack, TaskTls};

    /// Poll-scoped Tokio [`TaskTls`] hook preserving poll-scoped Tokio task
    /// state across hard preemption suspensions (`task_local!` scopes are
    /// preserved by [`ScopeStack`] in [`TokioTls`]).
    #[derive(Clone, Copy, Debug, Default)]
    pub(crate) struct TokioTaskTls;

    impl TaskTls for TokioTaskTls {
        type Saved = crate::runtime::context::SavedTokioTaskTls;

        fn save_and_reset(&self) -> Self::Saved {
            crate::runtime::context::save_and_reset_task_tls()
        }

        fn restore(&self, saved: Self::Saved) {
            crate::runtime::context::restore_task_tls(saved);
        }

        fn on_suspend(&self, saved: &mut Self::Saved) {
            crate::runtime::context::on_suspend_task_tls(saved);
        }
    }

    pub(crate) type TokioTls = ((BudgetTls, ScopeStack), TokioTaskTls);
    pub(crate) const TOKIO_TLS: TokioTls = ((BudgetTls, ScopeStack), TokioTaskTls);
    pub(crate) type TokioMode = AnyMode<TokioTls>;
}

cfg_not_preempt_hard! {
    pub(crate) type TokioTls = ();
    pub(crate) const TOKIO_TLS: TokioTls = ();
    pub(crate) type TokioMode = AnyMode<()>;
}

pub(crate) use preempt::monitor::ActivityParkGuard;
