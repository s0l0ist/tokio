use super::super::{Handle, Notified};

use crate::loom::sync::Arc;
use crate::runtime::metrics::ScheduleLatencyInstant;
use crate::runtime::preempt::{PreemptContext, PreemptHost, SlotHints};
use crate::runtime::task::Schedule;

use std::sync::atomic::Ordering::Acquire;

#[inline]
pub(in super::super) fn yield_now(handle: &Arc<Handle>, task: Notified) {
    let start = handle.shared.schedule_latency_start;
    match handle.shared.preempt.try_demote_yield(task, |task| {
        if start.is_some() {
            task.set_scheduled_at(ScheduleLatencyInstant::new(start));
        }
    }) {
        Ok(()) => handle.driver.unpark_self(),
        Err(task) => handle.schedule(task),
    }
}

#[inline]
pub(in super::super) fn try_schedule_sticky(
    handle: &Arc<Handle>,
    task: Notified,
) -> Result<(), Notified> {
    use crate::runtime::scheduler::Context::CurrentThread;

    handle.shared.preempt.try_demote_sticky(task)?;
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

impl Handle {
    cfg_unstable_metrics! {
        pub(crate) fn demoted_queue_depth(&self) -> usize {
            self.shared.preempt.demoted_len()
        }
    }

    cfg_preempt_fair! {
        #[track_caller]
        pub(in crate::runtime) fn spawn_in_group<F>(
            me: &Arc<Self>,
            future: F,
            id: crate::runtime::task::Id,
            spawned_at: crate::runtime::task::SpawnLocation,
            group: Arc<crate::runtime::preempt::task_group::TaskGroupInner>,
        ) -> crate::task::JoinHandle<F::Output>
        where
            F: crate::future::Future + Send + 'static,
            F::Output: Send + 'static,
        {
            let (handle, notified) = crate::runtime::preempt::bind_task_in_group(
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

        pub(in crate::runtime) fn min_vruntime_ns(&self) -> u64 {
            self.shared.preempt.min_vruntime_ns()
        }
    }
}

impl PreemptHost for Arc<Handle> {
    fn work_snapshot(&self, hints: SlotHints) -> PreemptContext {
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
            .with_unpolled_driver(self.has_driver() && !parked)
    }

    #[inline]
    fn has_driver(&self) -> bool {
        self.driver.is_io_or_time_enabled()
    }
}
