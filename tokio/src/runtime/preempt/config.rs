//! User-facing [`PreemptionConfig`] builder for configuring Tokio runtime
//! preemption atop [`preempt::Host`] and [`preempt_sched::pacer::DemotionBudget`].

use super::host::TokioHost;
#[cfg(feature = "preempt-hard")]
use super::TOKIO_TLS;

use preempt::monitor::{ClockMode, PreemptAction, Schedule, WorkerSnapshot, DEFAULT_TICK_INTERVAL};
use preempt::slot::SlotRegistry;
#[cfg(feature = "preempt-hard")]
use preempt::worker::{HardMode, PcFilter, StackConfig};
#[cfg(all(feature = "preempt-hard", unix))]
use preempt::worker::PreemptSignal;
use preempt::worker::SoftMode;
use preempt::{Host, HostError};
use preempt_sched::pacer::{DemotionBudget, DEFAULT_SUSPENDED_CAP};

use std::fmt;
use std::io;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

type MonitorFactory = Arc<
    dyn Fn() -> Box<dyn FnMut(WorkerSnapshot<'_>) -> PreemptAction + Send + 'static> + Send + Sync,
>;

#[derive(Clone)]
enum MonitorSpec {
    Schedule(Schedule),
    Unmonitored,
    Custom(MonitorFactory),
}

#[derive(Clone)]
enum ModeSpec {
    Soft,
    #[cfg(feature = "preempt-hard")]
    Hard {
        stack_config: StackConfig,
        pc_filter: Option<PcFilter>,
        #[cfg(unix)]
        signal: Option<PreemptSignal>,
    },
}

/// Runtime task preemption configuration passed to
/// [`Builder::preemption`](crate::runtime::Builder::preemption).
///
/// Construct via [`PreemptionConfig::soft`], [`PreemptionConfig::unmonitored`],
/// or (with `feature = "preempt-hard"`) `PreemptionConfig::hard`,
/// `PreemptionConfig::staged`, or `PreemptionConfig::unmonitored_hard`.
#[derive(Clone)]
pub struct PreemptionConfig {
    mode: ModeSpec,
    monitor: MonitorSpec,
    slice: Duration,
    tick_interval: Duration,
    clock_mode: ClockMode,
    registry: Option<SlotRegistry>,
    demotion_budget: Option<DemotionBudget>,
    suspended_cap: NonZeroUsize,
}

impl PreemptionConfig {
    /// Creates a cooperative (`Soft`) preemption configuration targeting
    /// `slice`.
    ///
    /// # Panics
    ///
    /// Panics if `slice` is [`Duration::ZERO`].
    #[track_caller]
    #[must_use]
    pub fn soft(slice: Duration) -> Self {
        let schedule = Schedule::soft(slice);
        Self {
            mode: ModeSpec::Soft,
            slice: schedule.slice(),
            tick_interval: schedule.default_tick_interval(),
            monitor: MonitorSpec::Schedule(schedule),
            clock_mode: ClockMode::Wall,
            registry: None,
            demotion_budget: None,
            suspended_cap: DEFAULT_SUSPENDED_CAP,
        }
    }

    /// Creates an unmonitored cooperative (`Soft`) preemption configuration
    /// (no background `Sysmon` monitor) for tests or externally driven
    /// [`SlotRegistry`] signals.
    ///
    /// # Panics
    ///
    /// Panics if `slice` is [`Duration::ZERO`].
    #[track_caller]
    #[must_use]
    pub fn unmonitored(slice: Duration) -> Self {
        assert!(!slice.is_zero(), "preemption slice must be non-zero");
        Self {
            mode: ModeSpec::Soft,
            monitor: MonitorSpec::Unmonitored,
            slice,
            tick_interval: DEFAULT_TICK_INTERVAL,
            clock_mode: ClockMode::Wall,
            registry: None,
            demotion_budget: None,
            suspended_cap: DEFAULT_SUSPENDED_CAP,
        }
    }

    cfg_preempt_hard! {
        /// Creates an OS asynchronous (`Hard`) preemption configuration
        /// targeting `slice`.
        ///
        /// Requires `feature = "preempt-hard"` compiled with `preempt-std` and
        /// `-Zpreempt-mode=hybrid` (recommended), `async`, or `sync`.
        ///
        /// # Panics
        ///
        /// Panics if `slice` is [`Duration::ZERO`].
        #[track_caller]
        #[must_use]
        pub fn hard(slice: Duration) -> Self {
            let schedule = Schedule::hard(slice);
            Self {
                mode: ModeSpec::Hard {
                    stack_config: StackConfig::new(),
                    pc_filter: None,
                    #[cfg(unix)]
                    signal: None,
                },
                slice: schedule.slice(),
                tick_interval: schedule.default_tick_interval(),
                monitor: MonitorSpec::Schedule(schedule),
                clock_mode: ClockMode::Wall,
                registry: None,
                demotion_budget: None,
                suspended_cap: DEFAULT_SUSPENDED_CAP,
            }
        }

        /// Creates a tiered `Soft` -> `Hard` preemption configuration signaling
        /// cooperative preemption at `soft_slice` and escalating to OS hard
        /// preemption at `hard_slice`.
        ///
        /// # Panics
        ///
        /// Panics if `soft_slice` or `hard_slice` is [`Duration::ZERO`].
        #[track_caller]
        #[must_use]
        pub fn staged(soft_slice: Duration, hard_slice: Duration) -> Self {
            let schedule = Schedule::staged(soft_slice, hard_slice);
            Self {
                mode: ModeSpec::Hard {
                    stack_config: StackConfig::new(),
                    pc_filter: None,
                    #[cfg(unix)]
                    signal: None,
                },
                slice: schedule.slice(),
                tick_interval: schedule.default_tick_interval(),
                monitor: MonitorSpec::Schedule(schedule),
                clock_mode: ClockMode::Wall,
                registry: None,
                demotion_budget: None,
                suspended_cap: DEFAULT_SUSPENDED_CAP,
            }
        }

        /// Creates an unmonitored OS asynchronous (`Hard`) preemption
        /// configuration (no background `Sysmon` monitor) for tests or
        /// externally driven [`SlotRegistry`] interrupts.
        ///
        /// # Panics
        ///
        /// Panics if `slice` is [`Duration::ZERO`].
        #[track_caller]
        #[must_use]
        pub fn unmonitored_hard(slice: Duration) -> Self {
            assert!(!slice.is_zero(), "preemption slice must be non-zero");
            Self {
                mode: ModeSpec::Hard {
                    stack_config: StackConfig::new(),
                    pc_filter: None,
                    #[cfg(unix)]
                    signal: None,
                },
                monitor: MonitorSpec::Unmonitored,
                slice,
                tick_interval: DEFAULT_TICK_INTERVAL,
                clock_mode: ClockMode::Wall,
                registry: None,
                demotion_budget: None,
                suspended_cap: DEFAULT_SUSPENDED_CAP,
            }
        }
    }

    /// Sets the `Sysmon` background scan cadence.
    ///
    /// # Panics
    ///
    /// Panics if `interval` is [`Duration::ZERO`].
    #[track_caller]
    #[must_use]
    pub fn tick_interval(mut self, interval: Duration) -> Self {
        assert!(!interval.is_zero(), "tick_interval must be non-zero");
        self.tick_interval = interval;
        self
    }

    /// Overrides the retry interval when using a [`Schedule`]-based monitor.
    ///
    /// # Panics
    ///
    /// Panics if `retry` is [`Duration::ZERO`].
    #[track_caller]
    #[must_use]
    pub fn retry_interval(mut self, retry: Duration) -> Self {
        assert!(!retry.is_zero(), "retry_interval must be non-zero");
        if let MonitorSpec::Schedule(schedule) = self.monitor {
            self.monitor = MonitorSpec::Schedule(schedule.with_retry(retry));
        }
        self
    }

    /// Selects the time source used by both `Sysmon` and runtime slice
    /// accounting.
    #[must_use]
    pub const fn clock_mode(mut self, clock_mode: ClockMode) -> Self {
        self.clock_mode = clock_mode;
        self
    }

    /// Reuses an existing [`SlotRegistry`] instead of allocating a fresh one.
    #[must_use]
    pub fn registry(mut self, registry: SlotRegistry) -> Self {
        self.registry = Some(registry);
        self
    }

    /// Overrides the per-worker [`DemotionBudget`] pacing ready vs preempted
    /// turns.
    #[must_use]
    pub const fn demotion_budget(mut self, budget: DemotionBudget) -> Self {
        self.demotion_budget = Some(budget);
        self
    }

    /// Overrides the per-worker cap on concurrently hard-suspended tasks.
    #[must_use]
    pub const fn suspended_cap(mut self, cap: NonZeroUsize) -> Self {
        self.suspended_cap = cap;
        self
    }

    /// Replaces the default [`Schedule`] evaluation with a custom per-slot
    /// monitor closure.
    #[must_use]
    pub fn custom_monitor(
        mut self,
        rule: impl Fn(WorkerSnapshot<'_>) -> PreemptAction + Send + Sync + 'static,
    ) -> Self {
        let rule = Arc::new(rule);
        self.monitor = MonitorSpec::Custom(Arc::new(move || {
            let rule = Arc::clone(&rule);
            Box::new(move |snap| rule(snap))
        }));
        self
    }

    /// Replaces the default [`Schedule`] evaluation with a factory producing a
    /// stateful per-runtime monitor closure.
    #[must_use]
    pub fn custom_monitor_factory<F>(
        mut self,
        factory: impl Fn() -> F + Send + Sync + 'static,
    ) -> Self
    where
        F: FnMut(WorkerSnapshot<'_>) -> PreemptAction + Send + 'static,
    {
        self.monitor = MonitorSpec::Custom(Arc::new(move || Box::new(factory())));
        self
    }

    cfg_preempt_hard! {
        /// Configures detached guarded stack sizing and pool retention.
        #[must_use]
        pub fn stack_config(mut self, config: StackConfig) -> Self {
            if let ModeSpec::Hard {
                ref mut stack_config,
                ..
            } = self.mode
            {
                *stack_config = config;
            }
            self
        }

        /// Configures an explicit executable [`PcFilter`].
        #[must_use]
        pub fn pc_filter(mut self, filter: PcFilter) -> Self {
            if let ModeSpec::Hard {
                ref mut pc_filter, ..
            } = self.mode
            {
                *pc_filter = Some(filter);
            }
            self
        }

        /// Configures the Unix signal used for asynchronous preemption.
        #[cfg(unix)]
        #[cfg_attr(docsrs, doc(cfg(unix)))]
        #[must_use]
        pub fn signal(mut self, sig: PreemptSignal) -> Self {
            if let ModeSpec::Hard { ref mut signal, .. } = self.mode {
                *signal = Some(sig);
            }
            self
        }
    }

    /// Returns the target slice quantum.
    #[must_use]
    pub const fn slice(&self) -> Duration {
        self.slice
    }

    /// Returns the configured [`ClockMode`].
    #[must_use]
    pub const fn clock_mode_value(&self) -> ClockMode {
        self.clock_mode
    }

    /// Returns the configured background monitor tick interval.
    #[must_use]
    pub const fn tick_interval_duration(&self) -> Duration {
        self.tick_interval
    }

    /// Returns `true` when this configuration uses OS asynchronous (`Hard`)
    /// preemption.
    #[must_use]
    pub const fn is_hard(&self) -> bool {
        match self.mode {
            ModeSpec::Soft => false,
            #[cfg(feature = "preempt-hard")]
            ModeSpec::Hard { .. } => true,
        }
    }

    /// Returns the effective [`DemotionBudget`] for workers using this
    /// configuration.
    #[must_use]
    pub fn demotion_budget_effective(&self) -> DemotionBudget {
        self.demotion_budget
            .unwrap_or_else(|| DemotionBudget::for_slice(self.slice))
    }

    /// Returns the configured per-worker cap on concurrently hard-suspended
    /// tasks.
    #[must_use]
    pub const fn suspended_cap_value(&self) -> NonZeroUsize {
        self.suspended_cap
    }

    pub(crate) fn build_host(
        &self,
        worker_capacity: usize,
        work_pending: impl FnMut() -> bool + Send + 'static,
    ) -> io::Result<TokioHost> {
        match &self.mode {
            ModeSpec::Soft => {
                let mut builder = match &self.monitor {
                    MonitorSpec::Schedule(Schedule::Soft { slice, retry }) => {
                        Host::soft(*slice).retry_interval(*retry)
                    }
                    #[cfg(feature = "preempt-hard")]
                    MonitorSpec::Schedule(_) => unreachable!("soft mode cannot hold hard schedule"),
                    MonitorSpec::Unmonitored => Host::unmonitored(SoftMode, self.slice),
                    MonitorSpec::Custom(factory) => {
                        Host::unmonitored(SoftMode, self.slice).custom_monitor(factory())
                    }
                };
                builder = builder
                    .tick_interval(self.tick_interval)
                    .clock_mode(self.clock_mode)
                    .worker_capacity(worker_capacity)
                    .work_pending(work_pending);
                if let Some(ref registry) = self.registry {
                    builder = builder.registry(registry.clone());
                }
                builder
                    .start()
                    .map(TokioHost::Soft)
                    .map_err(host_error_to_io)
            }
            #[cfg(feature = "preempt-hard")]
            ModeSpec::Hard {
                stack_config,
                pc_filter,
                #[cfg(unix)]
                signal,
            } => {
                let mut builder = match &self.monitor {
                    MonitorSpec::Schedule(Schedule::Hard { slice, retry }) => {
                        Host::hard(*slice, TOKIO_TLS).retry_interval(*retry)
                    }
                    MonitorSpec::Schedule(Schedule::Staged {
                        soft_slice,
                        hard_slice,
                        retry,
                    }) => Host::staged(*soft_slice, *hard_slice, TOKIO_TLS).retry_interval(*retry),
                    MonitorSpec::Schedule(Schedule::Soft { .. }) => {
                        unreachable!("hard mode cannot hold soft-only schedule")
                    }
                    MonitorSpec::Unmonitored => {
                        Host::unmonitored(HardMode::new(TOKIO_TLS), self.slice)
                    }
                    MonitorSpec::Custom(factory) => {
                        Host::unmonitored(HardMode::new(TOKIO_TLS), self.slice)
                            .custom_monitor(factory())
                    }
                };
                builder = builder
                    .tick_interval(self.tick_interval)
                    .clock_mode(self.clock_mode)
                    .worker_capacity(worker_capacity)
                    .work_pending(work_pending)
                    .stack_config(*stack_config);
                if let Some(ref filter) = pc_filter {
                    builder = builder.pc_filter(filter.clone());
                }
                #[cfg(unix)]
                if let Some(sig) = *signal {
                    builder = builder.signal(sig);
                }
                if let Some(ref registry) = self.registry {
                    builder = builder.registry(registry.clone());
                }
                builder
                    .start()
                    .map(TokioHost::Hard)
                    .map_err(host_error_to_io)
            }
        }
    }
}

impl fmt::Debug for PreemptionConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreemptionConfig")
            .field("is_hard", &self.is_hard())
            .field("slice", &self.slice)
            .field("tick_interval", &self.tick_interval)
            .field("clock_mode", &self.clock_mode)
            .field("demotion_budget", &self.demotion_budget)
            .field("suspended_cap", &self.suspended_cap)
            .field("monitored", &!matches!(self.monitor, MonitorSpec::Unmonitored))
            .finish_non_exhaustive()
    }
}

fn host_error_to_io(err: HostError) -> io::Error {
    match err {
        HostError::Io(err) => err,
        #[cfg(feature = "preempt-hard")]
        HostError::Hard(err) => err.into(),
        other => io::Error::other(other),
    }
}
