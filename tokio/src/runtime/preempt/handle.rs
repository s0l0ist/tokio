use crate::runtime::scheduler;

impl scheduler::Handle {
    cfg_preempt_fair! {
        #[track_caller]
        pub(in crate::runtime) fn spawn_in_group<F>(
            &self,
            future: F,
            id: crate::runtime::task::Id,
            spawned_at: crate::runtime::task::SpawnLocation,
            group: crate::loom::sync::Arc<super::task_group::TaskGroupInner>,
        ) -> crate::task::JoinHandle<F::Output>
        where
            F: crate::future::Future + Send + 'static,
            F::Output: Send + 'static,
        {
            match self {
                Self::CurrentThread(h) => {
                    scheduler::current_thread::Handle::spawn_in_group(
                        h, future, id, spawned_at, group,
                    )
                }

                #[cfg(feature = "rt-multi-thread")]
                Self::MultiThread(h) => {
                    scheduler::multi_thread::Handle::spawn_in_group(
                        h, future, id, spawned_at, group,
                    )
                }
            }
        }

        pub(in crate::runtime) fn min_vruntime_ns(&self) -> u64 {
            match self {
                Self::CurrentThread(h) => h.min_vruntime_ns(),

                #[cfg(feature = "rt-multi-thread")]
                Self::MultiThread(h) => h.min_vruntime_ns(),
            }
        }
    }

    pub(crate) fn unregister_preempt(&self) {
        match *self {
            Self::CurrentThread(_) => {}

            #[cfg(feature = "rt-multi-thread")]
            Self::MultiThread(ref h) => h.unregister_preempt(),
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
