//! Unstable runtime preemption configuration and scheduler integration.
//!
//! Re-exports `preempt` and `preempt-sched`'s composable [`meter`], [`policy`],
//! [`monitor`], [`clock`], [`gate`], [`slot`], and [`protocol`] primitives
//! along with [`PreemptionConfig`] and [`PreemptContext`]. Hard-preemption
//! re-exports (`defer` and worker configuration types) additionally require the
//! `preempt-hard` feature. Everything in this module is gated behind
//! `--cfg tokio_unstable` and the `preempt` Cargo feature and compiles to zero
//! overhead when disabled.

pub use preempt::clock::WorkerSample;
pub use preempt::slot::{exempt, exempt_guard, CurrentExemptGuard, CurrentSlot, SlotRegistry};
cfg_preempt_hard! {
    pub use preempt::defer;
    #[cfg(unix)]
    #[cfg_attr(docsrs, doc(cfg(unix)))]
    pub use preempt::worker::PreemptSignal;
    pub use preempt::worker::{CodeAddr, CodeRange, PcFilter, StackConfig, StackSize};
}
pub use preempt::{clock, gate, meter, monitor, policy, protocol, slot};
pub use preempt_sched::clock::AccountingClock;
pub use preempt_sched::demotion::{DemotionContext, ReadyPollSample};
pub use preempt_sched::runtime::{ConfiguredPreemptKind, PreemptContext, PreemptionConfig};

pub(crate) mod demoted;
#[cfg(feature = "rt-multi-thread")]
pub(crate) mod driver_poll;
mod handle;
pub(crate) mod host;
#[cfg(feature = "rt-multi-thread")]
pub(crate) mod startup;
cfg_preempt_fair! {
    pub(crate) mod task_group;
}
pub(crate) mod turn;
#[cfg(all(test, tokio_unstable, feature = "preempt-hard", not(loom)))]
mod tests;

cfg_preempt_fair! {
    pub(in crate::runtime) use demoted::bind_task_in_group;
}
#[cfg(feature = "rt-multi-thread")]
pub(in crate::runtime) use driver_poll::DriverPollPolicy;
pub(crate) use host::{PreemptHost, PreemptRuntime};
#[cfg(feature = "rt-multi-thread")]
pub(crate) use startup::{StartupHandshake, StartupToken};
#[cfg(feature = "rt-multi-thread")]
pub(crate) use turn::NoLocalDemoted;
pub(in crate::runtime) use turn::{
    Either, LocalDemoted, PreemptTurn, PreemptedChoice, Resumed, SliceOutcome, SuspendedEntryGroup,
};

impl crate::runtime::Builder {
    /// Configures runtime task preemption using [`PreemptionConfig`].
    ///
    /// Use the work-aware presets [`PreemptionConfig::soft`],
    /// `PreemptionConfig::hard`, or `PreemptionConfig::staged`, or construct a
    /// custom pipeline with [`PreemptionConfig::new`] and compose cooperative
    /// [`gate::Gate`]s, `Sysmon` [`monitor::Monitor`] pipelines, and/or an
    /// external [`SlotRegistry`] via [`tokio::runtime::preempt`].
    ///
    /// This option requires `--cfg tokio_unstable` and the `preempt` feature
    /// flag.
    ///
    /// [`tokio::runtime::preempt`]: crate::runtime::preempt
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
    }

    pub(crate) type TokioTls = ((TokioTaskTls, BudgetTls), ScopeStack);
    pub(crate) const TOKIO_TLS: TokioTls = ((TokioTaskTls, BudgetTls), ScopeStack);
}

cfg_not_preempt_hard! {
    pub(crate) type TokioTls = ();
    pub(crate) const TOKIO_TLS: TokioTls = ();
}

pub(crate) type PreemptState = preempt_sched::runtime::RuntimeHost<TokioTls>;
pub(crate) type PreemptWorker<'w, 'slot> =
    preempt_sched::runtime::PreemptWorker<'w, 'slot, TokioTls>;
pub(crate) type SuspendedTask<'env, R> = preempt_sched::runtime::SuspendedTask<'env, R, TokioTls>;
pub(crate) type PollOutcome<'env, R> = preempt_sched::runtime::PollOutcome<'env, R, TokioTls>;
pub(crate) type WorkerTurn<'pw, 'slot, E> =
    preempt_sched::runtime::WorkerTurn<'pw, 'slot, E, TokioTls>;

/// Worker-local `Slot::hint` bit indicating the LIFO slot holds a task.
#[cfg(feature = "rt-multi-thread")]
pub(crate) const HINT_LIFO: u32 = 1 << 0;
/// Worker-local `Slot::hint` bit indicating `scheduler::Defer` is non-empty.
pub(crate) const HINT_DEFERRED: u32 = 1 << 1;

pub(crate) use preempt::monitor::ActivityParkGuard;
#[cfg(feature = "rt-multi-thread")]
pub(crate) use preempt::monitor::OwnedActivityParkGuard;
pub(crate) use preempt_sched::clock::{SliceClock, SliceStart};
pub(crate) use preempt_sched::runtime::ActiveGate;
pub(crate) use preempt_sched::runtime::{
    DemotedGroup, DemotedQueue, FairQueue, RunSession, SliceAccounting, SliceReport, SlotHints,
    TurnChoice,
};
