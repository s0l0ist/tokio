use super::super::{Handle, Notified};

use crate::loom::sync::Arc;
use crate::runtime::metrics::ScheduleLatencyInstant;
use crate::runtime::preempt::{is_io_or_time_enabled, PreemptHost};
use crate::runtime::task::Schedule;
use preempt::monitor::WorkDemand;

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

cfg_preempt_fair! {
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
}

impl Handle {
    cfg_unstable_metrics! {
        pub(crate) fn demoted_queue_depth(&self) -> usize {
            self.shared.preempt.demoted_len()
        }
    }

    cfg_preempt_fair! {
        pub(in crate::runtime) fn create_task_group(
            &self,
            queue: crate::runtime::preempt::task_group::GroupQueue,
            config: preempt_sched::wfq::FairConfig,
        ) -> Arc<crate::runtime::preempt::task_group::TaskGroupInner> {
            self.shared.preempt.create_task_group(queue, config)
        }
    }
}

impl PreemptHost for Arc<Handle> {
    fn global_work_demand(&self) -> WorkDemand {
        let queued = self
            .shared
            .inject
            .len()
            .saturating_add(self.shared.worker_metrics.queue_depth())
            .saturating_add(self.shared.preempt.demoted_len());
        let urgent = usize::from(
            self.shared.woken.load(Acquire)
                || (is_io_or_time_enabled(&self.driver) && !self.shared.parked.load(Acquire)),
        );
        WorkDemand { queued, urgent }
    }
}
