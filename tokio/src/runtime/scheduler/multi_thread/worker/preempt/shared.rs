use super::super::{Handle, Launch, Notified};

use crate::loom::sync::atomic::{AtomicU64, Ordering};
use crate::loom::sync::Arc;
use crate::runtime::context;
use crate::runtime::preempt::{
    ActivityParkGuard, OwnedActivityParkGuard, PreemptContext, SlotHints, HINT_LIFO,
};
cfg_taskdump! {
    use crate::runtime::scheduler::inject::InjectQueue;
}
use crate::runtime::scheduler::preempt::SchedulerPreempt;
use crate::runtime::Config;
#[cfg(all(tokio_unstable, feature = "time"))]
use crate::runtime::TimerFlavor;
#[cfg(feature = "preempt-hard")]
use crate::runtime::blocking;
use crate::runtime;
use crate::task::coop;
#[cfg(feature = "preempt-hard")]
use crate::util::trace::SpawnMeta;

#[cfg(feature = "preempt-hard")]
use std::cell::Cell;
use std::io;
#[cfg(feature = "preempt-hard")]
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// Lock-free cross-worker coalescer preventing back-to-back zero-timeout
/// shared driver polls when a single `Sysmon` tick preempts multiple workers.
struct DriverPollCoalescer {
    epoch: Instant,
    /// `elapsed_ns + 1`, where `0` means no poll recorded yet.
    last_poll_ns: AtomicU64,
}

impl DriverPollCoalescer {
    fn new() -> Self {
        Self {
            epoch: Instant::now(),
            last_poll_ns: AtomicU64::new(0),
        }
    }

    fn now_ns(&self) -> u64 {
        let elapsed = u64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX - 1);
        elapsed.min(u64::MAX - 1) + 1
    }

    fn record(&self) {
        self.last_poll_ns.store(self.now_ns(), Ordering::Relaxed);
    }

    fn try_claim(&self, min_interval: Duration) -> bool {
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

cfg_preempt_hard! {
    std::thread_local! {
        static INITIAL_STARTUP_TOKEN: Cell<Option<StartupToken>> = const { Cell::new(None) };
    }

    /// Coordinates initial hard-preemption worker setup between `Launch::launch`
    /// and spawned worker threads without threading an extra parameter through
    /// `worker::run`.
    struct StartupHandshake {
        tx: mpsc::Sender<io::Result<()>>,
        rx: mpsc::Receiver<io::Result<()>>,
        spawned: usize,
    }

    pub(super) struct StartupToken(Option<mpsc::Sender<io::Result<()>>>);

    impl StartupHandshake {
        fn new() -> Self {
            let (tx, rx) = mpsc::channel();
            Self { tx, rx, spawned: 0 }
        }

        fn token(&self) -> StartupToken {
            StartupToken(Some(self.tx.clone()))
        }

        fn record_spawned(&mut self) {
            self.spawned += 1;
        }

        fn with_token<R>(token: StartupToken, f: impl FnOnce() -> R) -> R {
            struct Cleanup;
            impl Drop for Cleanup {
                fn drop(&mut self) {
                    let remaining = INITIAL_STARTUP_TOKEN.with(|slot| slot.replace(None));
                    if let Some(token) = remaining {
                        if std::thread::panicking() {
                            drop(token);
                        } else {
                            token.notify_ready();
                        }
                    }
                }
            }
            INITIAL_STARTUP_TOKEN.with(|slot| slot.set(Some(token)));
            let _cleanup = Cleanup;
            f()
        }

        fn abort(self) {
            drop(self.tx);
            for _ in 0..self.spawned {
                if self.rx.recv().is_err() {
                    break;
                }
            }
        }

        fn wait(self) -> io::Result<()> {
            drop(self.tx);
            let mut first_err: Option<io::Error> = None;
            for _ in 0..self.spawned {
                match self.rx.recv() {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => {
                        first_err.get_or_insert(err);
                    }
                    Err(_) => {
                        first_err.get_or_insert_with(|| {
                            io::Error::other(
                                "worker thread terminated unexpectedly during preemption startup",
                            )
                        });
                        break;
                    }
                }
            }
            match first_err {
                Some(err) => Err(err),
                None => Ok(()),
            }
        }
    }

    impl StartupToken {
        pub(super) fn take_current() -> Self {
            INITIAL_STARTUP_TOKEN
                .with(|slot| slot.replace(None))
                .unwrap_or(Self(None))
        }

        pub(super) const fn is_initial(&self) -> bool {
            self.0.is_some()
        }

        pub(super) fn notify_ready(self) {
            if let Some(tx) = self.0 {
                let _ = tx.send(Ok(()));
            }
        }

        pub(super) fn notify_err(self, err: io::Error) {
            if let Some(tx) = self.0 {
                let _ = tx.send(Err(err));
            }
        }
    }
}

/// Zero-overhead LIFO slot wrapper that mirrors occupancy into the current
/// worker thread's preemption `Slot::hint` word (`HINT_LIFO`).
#[repr(transparent)]
pub(in super::super) struct LifoSlot(Option<Notified>);

impl LifoSlot {
    #[inline]
    pub(in super::super) fn new() -> Self {
        Self(None)
    }

    #[inline]
    pub(in super::super) fn take(&mut self) -> Option<Notified> {
        let task = self.0.take();
        if task.is_some() {
            context::clear_preempt_hint(HINT_LIFO);
        }
        task
    }

    #[inline]
    pub(in super::super) fn replace(&mut self, task: Notified) -> Option<Notified> {
        let prev = self.0.replace(task);
        if prev.is_none() {
            context::set_preempt_hint(HINT_LIFO);
        }
        prev
    }

    #[inline]
    pub(in super::super) fn is_some(&self) -> bool {
        self.0.is_some()
    }

    #[inline]
    pub(super) fn sync_hint(&self) {
        if self.0.is_some() {
            context::set_preempt_hint(HINT_LIFO);
        } else {
            context::clear_preempt_hint(HINT_LIFO);
        }
    }
}

/// Shared preemption state stored inside `multi_thread::worker::Shared`.
pub(in super::super::super) struct SharedPreempt {
    core: SchedulerPreempt<Arc<Handle>>,
    driver_poll: DriverPollCoalescer,
}

impl SharedPreempt {
    pub(in super::super) fn new(size: usize, config: &Config) -> Self {
        Self {
            core: SchedulerPreempt::new(size, config),
            driver_poll: DriverPollCoalescer::new(),
        }
    }

    #[inline]
    pub(super) fn core(&self) -> &SchedulerPreempt<Arc<Handle>> {
        &self.core
    }

    pub(in super::super) fn start(&self, handle: &Arc<Handle>, size: usize) -> io::Result<()> {
        let weak_handle = Arc::downgrade(handle);
        self.core.start(&handle.shared.config, size, move |hints| {
            weak_handle
                .upgrade()
                .map(|h| h.preempt_context(hints))
                .unwrap_or_default()
        })
    }

    #[inline]
    pub(super) fn is_enabled(&self) -> bool {
        self.core.is_enabled()
    }

    #[cfg(feature = "preempt-hard")]
    #[inline]
    pub(super) fn is_hard(&self) -> bool {
        self.core.is_hard()
    }

    fn unregister(&self) {
        self.core.unregister();
    }

    #[inline]
    pub(in super::super) fn park_guard(
        &self,
        duration: Option<Duration>,
    ) -> Option<ActivityParkGuard<'_>> {
        self.core.park_guard(duration)
    }

    #[inline]
    pub(super) fn owned_park_guard(&self) -> Option<OwnedActivityParkGuard> {
        self.core.owned_park_guard()
    }

    #[inline]
    pub(super) fn record_driver_poll(&self) {
        self.driver_poll.record();
    }

    #[inline]
    pub(super) fn try_claim_driver_poll(&self, min_interval: Duration) -> bool {
        self.driver_poll.try_claim(min_interval)
    }

    #[inline]
    pub(in super::super) fn try_schedule_demoted(
        &self,
        task: Notified,
        is_yield: bool,
    ) -> Result<(), Notified> {
        if is_yield && self.is_enabled() && coop::was_preempted() {
            super::super::with_current(|maybe_cx| {
                if let Some(cx) = maybe_cx {
                    cx.preempt.mark_demoted();
                }
            });
            self.core.push_demoted(task);
            return Ok(());
        }

        self.core.try_demote_sticky(task)
    }

    #[inline(always)]
    pub(in super::super) fn try_demote_sticky(&self, task: Notified) -> Result<(), Notified> {
        self.core.try_demote_sticky(task)
    }

    #[inline]
    pub(in super::super) fn has_demoted(&self) -> bool {
        self.core.has_demoted()
    }

    #[inline]
    fn demoted_len(&self) -> usize {
        self.core.demoted_len()
    }

    cfg_preempt_fair! {
        #[inline]
        pub(in super::super::super) fn fast_poll_threshold(&self) -> Duration {
            self.core.fast_poll_threshold()
        }
    }

    pub(in super::super) fn close_demoted(&self) {
        self.core.close_demoted();
    }

    pub(in super::super) fn drain_demoted(&self) {
        self.core.drain_demoted(drop);
    }

    #[inline]
    pub(super) fn detach_worker(&self, worker_index: usize) {
        self.core.detach_worker(worker_index);
    }

    cfg_taskdump! {
        pub(in super::super) fn drain_demoted_into(&self, dst: &InjectQueue<Arc<Handle>>) {
            self.core.drain_demoted(|task| dst.push(task));
        }
    }
}

impl Launch {
    #[cfg(feature = "preempt-hard")]
    fn shutdown_cores(self) {
        for worker in self.0 {
            if let Some(mut core) = worker.core.take() {
                core.pre_shutdown(&worker);
                worker.handle.shutdown_core(core);
            }
        }
    }

    /// Launches workers with a synchronous startup handshake when `Hard`
    /// preemption is configured so OS setup errors propagate back to
    /// `Builder::build`. Returns `Err(self)` when no handshake is needed so the
    /// standard upstream launch path executes untouched.
    #[cfg(feature = "preempt-hard")]
    pub(in super::super) fn try_launch_preempt(
        self,
        rt: &runtime::Handle,
    ) -> Result<io::Result<()>, Self> {
        if !self
            .0
            .first()
            .is_some_and(|w| w.handle.shared.preempt.is_hard())
        {
            return Err(self);
        }

        let mut startup = StartupHandshake::new();

        for worker in &self.0 {
            let worker_to_run = worker.clone();
            let token = startup.token();
            let job = move || {
                StartupHandshake::with_token(token, || super::super::run(worker_to_run));
            };
            let fn_size = size_of_val(&job);
            let (_, spawn_result) = rt.inner.blocking_spawner().spawn_blocking_inner(
                job,
                blocking::Mandatory::NonMandatory,
                SpawnMeta::new_unnamed(fn_size),
                rt,
            );

            if let Err(error) = spawn_result {
                startup.abort();
                self.shutdown_cores();
                return Ok(Err(io::Error::from(error)));
            }

            startup.record_spawned();
        }

        if let Err(err) = startup.wait() {
            if let Some(worker) = self.0.first() {
                worker.handle.close();
            }
            self.shutdown_cores();
            return Ok(Err(err));
        }

        Ok(Ok(()))
    }

    #[cfg(not(feature = "preempt-hard"))]
    #[inline(always)]
    pub(in super::super) fn try_launch_preempt(
        self,
        _rt: &runtime::Handle,
    ) -> Result<io::Result<()>, Self> {
        Err(self)
    }
}

impl Handle {
    pub(crate) fn unregister_preempt(&self) {
        self.shared.preempt.unregister();
    }

    cfg_unstable_metrics! {
        pub(crate) fn demoted_queue_depth(&self) -> usize {
            self.shared.preempt.demoted_len()
        }
    }

    cfg_preempt_fair! {
        #[track_caller]
        pub(in crate::runtime::scheduler) fn spawn_in_group<F>(
            me: &Arc<Self>,
            future: F,
            id: crate::runtime::task::Id,
            spawned_at: crate::runtime::task::SpawnLocation,
            group: Arc<crate::runtime::task_group::TaskGroupInner>,
        ) -> crate::task::JoinHandle<F::Output>
        where
            F: crate::future::Future + Send + 'static,
            F::Output: Send + 'static,
        {
            let (handle, notified) = crate::runtime::scheduler::preempt::bind_task_in_group(
                &me.shared.owned,
                me.clone(),
                &me.task_hooks,
                future,
                id,
                spawned_at,
                group,
            );

            me.schedule_option_task_without_yield(notified);

            handle
        }

        pub(in crate::runtime::scheduler) fn min_vruntime_ns(&self) -> u64 {
            self.shared.preempt.core().min_vruntime_ns()
        }
    }

    #[inline]
    pub(super) fn has_per_worker_timer(&self) -> bool {
        #[cfg(all(tokio_unstable, feature = "time"))]
        {
            matches!(self.timer_flavor, TimerFlavor::Alternative)
        }
        #[cfg(not(all(tokio_unstable, feature = "time")))]
        {
            false
        }
    }

    #[inline]
    pub(super) fn is_driver_parked(&self) -> bool {
        !self.has_per_worker_timer()
            && self
                .shared
                .remotes
                .first()
                .is_some_and(|r| r.unpark.is_driver_parked())
    }

    fn preempt_context(&self, hints: SlotHints) -> PreemptContext {
        let mut stealable_tasks = self
            .shared
            .inject
            .len()
            .saturating_add(self.shared.preempt.demoted_len());
        #[cfg_attr(not(feature = "preempt-hard"), allow(unused_mut))]
        let mut suspended_tasks = 0_usize;
        for remote in &self.shared.remotes[..] {
            stealable_tasks = stealable_tasks.saturating_add(remote.steal.len());
        }
        #[cfg(feature = "preempt-hard")]
        for metrics in &self.shared.worker_metrics[..] {
            suspended_tasks = suspended_tasks.saturating_add(metrics.suspended_queue_depth());
        }
        if self.shared.inject.is_closed() {
            stealable_tasks = stealable_tasks.saturating_add(1);
        }

        PreemptContext::from_hints(hints)
            .with_stealable_tasks(stealable_tasks)
            .with_suspended_tasks(suspended_tasks)
            .with_workers(self.shared.remotes.len(), self.shared.idle.num_unparked())
            .with_unpolled_driver(self.driver.is_io_or_time_enabled() && !self.is_driver_parked())
    }
}
