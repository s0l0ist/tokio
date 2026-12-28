use crate::runtime::scheduler;

impl scheduler::Handle {
    cfg_preempt_fair! {
        pub(in crate::runtime) fn create_task_group(
            &self,
            queue: super::task_group::GroupQueue,
            config: preempt_sched::wfq::FairConfig,
        ) -> crate::loom::sync::Arc<super::task_group::TaskGroupInner> {
            match self {
                Self::CurrentThread(h) => h.create_task_group(queue, config),

                #[cfg(feature = "rt-multi-thread")]
                Self::MultiThread(h) => h.create_task_group(queue, config),
            }
        }
    }

    cfg_unstable_metrics! {
        pub(crate) fn demoted_queue_depth(&self) -> usize {
            match self {
                Self::CurrentThread(h) => h.demoted_queue_depth(),

                #[cfg(feature = "rt-multi-thread")]
                Self::MultiThread(h) => h.demoted_queue_depth(),
            }
        }
    }
}
