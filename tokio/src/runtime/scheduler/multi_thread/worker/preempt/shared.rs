use super::super::Handle;

use crate::loom::sync::Arc;
use crate::runtime::preempt::{PreemptContext, PreemptHost, SlotHints};
#[cfg(all(tokio_unstable, feature = "time"))]
use crate::runtime::TimerFlavor;

impl PreemptHost for Arc<Handle> {
    fn work_snapshot(&self, hints: SlotHints) -> PreemptContext {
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
            .with_unpolled_driver(self.has_driver() && !self.is_driver_parked())
    }

    #[inline]
    fn has_driver(&self) -> bool {
        self.driver.is_io_or_time_enabled()
    }

    #[inline]
    fn has_per_worker_timer(&self) -> bool {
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
    fn is_driver_parked(&self) -> bool {
        !self.has_per_worker_timer()
            && self
                .shared
                .remotes
                .first()
                .is_some_and(|r| r.unpark.is_driver_parked())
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

            me.schedule_option_task_without_yield(notified);

            handle
        }

        pub(in crate::runtime) fn min_vruntime_ns(&self) -> u64 {
            self.shared.preempt.min_vruntime_ns()
        }
    }
}
