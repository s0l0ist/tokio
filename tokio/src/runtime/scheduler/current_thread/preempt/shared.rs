use super::super::{Handle, Notified};

use crate::loom::sync::atomic::{AtomicBool, Ordering::Relaxed};
use crate::loom::sync::Arc;
use crate::runtime::metrics::ScheduleLatencyInstant;
use crate::runtime::preempt::{ActivityParkGuard, PreemptContext, SlotHints};
use crate::runtime::scheduler::preempt::SchedulerPreempt;
use crate::runtime::task::Schedule;
use crate::runtime::Config;
use crate::task::coop;

cfg_taskdump! {
    use std::collections::VecDeque;
}
use std::io;
use std::sync::atomic::Ordering::Acquire;
use std::time::{Duration, Instant};

/// Shared preemption state stored inside `current_thread::Shared`.
pub(in super::super) struct SharedPreempt {
    core: SchedulerPreempt<Arc<Handle>>,
    /// Set by `try_demote` when the task currently polled yields into the
    /// demoted queue.
    demoted_this_poll: AtomicBool,
}

impl SharedPreempt {
    pub(in super::super) fn new(config: &Config) -> Self {
        Self {
            core: SchedulerPreempt::new(1, config),
            demoted_this_poll: AtomicBool::new(false),
        }
    }

    #[inline]
    pub(super) fn core(&self) -> &SchedulerPreempt<Arc<Handle>> {
        &self.core
    }

    pub(in super::super) fn start(&self, handle: &Arc<Handle>) -> io::Result<()> {
        let weak_handle = Arc::downgrade(handle);
        self.core.start(&handle.shared.config, 1, move |hints| {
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

    pub(in super::super) fn unregister(&self) {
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
    pub(in super::super) fn yield_now(&self, handle: &Arc<Handle>, task: Notified) {
        if let Err(task) = self.try_demote(task, handle.shared.schedule_latency_start) {
            handle.schedule(task);
        } else {
            handle.driver.unpark_self();
        }
    }

    #[inline]
    fn try_demote(
        &self,
        task: Notified,
        schedule_latency_start: Option<Instant>,
    ) -> Result<(), Notified> {
        if self.is_enabled() && coop::was_preempted() {
            if schedule_latency_start.is_some() {
                task.set_scheduled_at(ScheduleLatencyInstant::new(schedule_latency_start));
            }
            self.demoted_this_poll.store(true, Relaxed);
            self.core.push_demoted(task);
            Ok(())
        } else {
            Err(task)
        }
    }

    #[inline]
    pub(in super::super) fn try_schedule_sticky(
        &self,
        handle: &Arc<Handle>,
        task: Notified,
    ) -> Result<(), Notified> {
        use crate::runtime::scheduler::Context::CurrentThread;

        self.core.try_demote_sticky(task)?;
        crate::runtime::context::with_scheduler(|maybe_cx| match maybe_cx {
            Some(CurrentThread(cx)) if Arc::ptr_eq(handle, &cx.handle) => {
                if let Some(core) = cx.core.borrow_mut().as_mut() {
                    core.metrics.inc_local_schedule_count();
                }
                handle.driver.unpark_self();
            }
            _ => {
                handle.shared.scheduler_metrics.inc_remote_schedule_count();
                handle.unpark();
            }
        });
        Ok(())
    }

    cfg_preempt_fair! {
        #[inline]
        pub(in super::super) fn fast_poll_threshold(&self) -> Duration {
            self.core.fast_poll_threshold()
        }
    }

    #[inline]
    pub(super) fn take_demoted(&self) -> bool {
        self.demoted_this_poll.swap(false, Relaxed)
    }

    #[inline]
    pub(in super::super) fn has_demoted(&self) -> bool {
        self.core.has_demoted()
    }

    #[inline]
    fn demoted_len(&self) -> usize {
        self.core.demoted_len()
    }

    pub(in super::super) fn close_and_drain_demoted(&self) {
        self.core.close_demoted();
        self.core.drain_demoted(drop);
    }

    cfg_taskdump! {
        pub(in super::super) fn drain_demoted_into(&self, dst: &mut VecDeque<Notified>) {
            self.core.drain_demoted(|task| dst.push_back(task));
        }
    }
}

impl Handle {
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

            if let Some(notified) = notified {
                me.schedule(notified);
            }

            handle
        }

        pub(in crate::runtime::scheduler) fn min_vruntime_ns(&self) -> u64 {
            self.shared.preempt.core().min_vruntime_ns()
        }
    }

    fn preempt_context(&self, hints: SlotHints) -> PreemptContext {
        let preempt = &self.shared.preempt;
        let stealable_tasks = self
            .shared
            .inject
            .len()
            .saturating_add(self.shared.worker_metrics.queue_depth())
            .saturating_add(preempt.demoted_len())
            .saturating_add(usize::from(self.shared.woken.load(Acquire)));
        #[cfg(feature = "preempt-hard")]
        let suspended_tasks = self.shared.worker_metrics.suspended_queue_depth();
        #[cfg(not(feature = "preempt-hard"))]
        let suspended_tasks = 0;
        let parked = self.shared.parked.load(Acquire);
        PreemptContext::from_hints(hints)
            .with_stealable_tasks(stealable_tasks)
            .with_suspended_tasks(suspended_tasks)
            .with_workers(1, usize::from(!parked))
            .with_unpolled_driver(self.driver.is_io_or_time_enabled() && !parked)
    }
}
