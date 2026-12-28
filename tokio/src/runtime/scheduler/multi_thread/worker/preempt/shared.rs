use super::super::Handle;

use crate::loom::sync::Arc;
use crate::runtime::preempt::{is_io_or_time_enabled, PreemptHost};
#[cfg(all(tokio_unstable, feature = "time"))]
use crate::runtime::TimerFlavor;

impl PreemptHost for Arc<Handle> {
    fn has_global_work(&self) -> bool {
        !self.shared.inject.is_empty()
            || self.shared.preempt.has_demoted()
            || self.shared.inject.is_closed()
            || self.shared.remotes.iter().any(|r| !r.steal.is_empty())
            || (is_io_or_time_enabled(&self.driver) && !self.is_driver_parked())
    }
}

impl Handle {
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
