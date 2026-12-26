//! Feature-unified demoted-queue storage bridging Tokio's scheduler-parameterized
//! [`Notified<S>`] into [`DemotedQueue`].

use super::{DemotedGroup, DemotedQueue, FairQueue, RunSession, SliceClock};
use crate::runtime::task::fair::GroupHandle;
use crate::runtime::task::{LocalNotified, Notified, Schedule};

/// Bridges Tokio's scheduler-parameterized [`Notified<S>`] into
/// [`DemotedQueue`]'s feature-unified storage (`GroupQueue` under
/// `feature = "preempt-fair"`, or `Inject<S>` otherwise).
///
/// All type-erased `Notified<S>` reconstruction is confined to this module;
/// callers only interact through typed `pop_demoted` / `drain_demoted` methods.
pub(super) trait DemotedStore: Schedule {
    type Queue: FairQueue;

    fn new_queue() -> Self::Queue;

    fn group_of(group: &GroupHandle) -> Option<&DemotedGroup<Self::Queue>>;

    fn local_task_group(task: &LocalNotified<Self>) -> Option<&DemotedGroup<Self::Queue>>;

    fn group_handle(group: Option<&DemotedGroup<Self::Queue>>) -> GroupHandle;

    fn push_demoted(demoted: &DemotedQueue<Self::Queue>, task: Notified<Self>);

    fn try_demote_sticky(
        demoted: &DemotedQueue<Self::Queue>,
        task: Notified<Self>,
    ) -> Result<(), Notified<Self>>;

    fn pop_demoted<'rt>(
        demoted: &'rt DemotedQueue<Self::Queue>,
        session: &mut RunSession<'rt, Self::Queue>,
        clock: &mut SliceClock,
        worker_index: usize,
    ) -> Option<Notified<Self>>;

    fn drain_demoted(demoted: &DemotedQueue<Self::Queue>, on_item: impl FnMut(Notified<Self>));
}

cfg_preempt_fair! {
    use super::task_group::{ErasedNotified, GroupQueue};

    impl<S: Schedule> DemotedStore for S {
        type Queue = GroupQueue;

        #[inline]
        fn new_queue() -> Self::Queue {
            GroupQueue::new(None)
        }

        #[inline]
        fn group_of(group: &GroupHandle) -> Option<&DemotedGroup<Self::Queue>> {
            group.as_arc()
        }

        #[inline]
        fn local_task_group(task: &LocalNotified<Self>) -> Option<&DemotedGroup<Self::Queue>> {
            task.group()
        }

        #[inline]
        fn group_handle(group: Option<&DemotedGroup<Self::Queue>>) -> GroupHandle {
            GroupHandle::from_arc(group)
        }

        #[inline]
        fn push_demoted(demoted: &DemotedQueue<Self::Queue>, task: Notified<Self>) {
            task.mark_cpu_bound();
            let group = task.group().cloned();
            demoted.push(group.as_ref(), ErasedNotified::from_notified(task));
        }

        #[inline]
        fn try_demote_sticky(
            demoted: &DemotedQueue<Self::Queue>,
            task: Notified<Self>,
        ) -> Result<(), Notified<Self>> {
            if let Some(group) = task.group() {
                if task.is_cpu_bound() || demoted.is_group_over_budget(group) {
                    let group = group.clone();
                    demoted.push_group(&group, ErasedNotified::from_notified(task));
                    return Ok(());
                }
                return Err(task);
            }
            if !task.is_cpu_bound() {
                return Err(task);
            }
            demoted.push_default(ErasedNotified::from_notified(task));
            Ok(())
        }

        #[inline]
        fn pop_demoted<'rt>(
            demoted: &'rt DemotedQueue<Self::Queue>,
            session: &mut RunSession<'rt, Self::Queue>,
            clock: &mut SliceClock,
            worker_index: usize,
        ) -> Option<Notified<Self>> {
            let (item, guard) = demoted.pop_for_worker(worker_index)?;
            session.adopt(guard, clock);
            // SAFETY: Only tasks belonging to scheduler `S` are pushed into
            // this runtime's `demoted` queue via `push_demoted` / `try_demote_sticky`.
            Some(unsafe { item.into_notified() })
        }

        fn drain_demoted(
            demoted: &DemotedQueue<Self::Queue>,
            mut on_item: impl FnMut(Notified<Self>),
        ) {
            demoted.drain(|item| {
                // SAFETY: Only tasks belonging to scheduler `S` are pushed into
                // this runtime's `demoted` queue.
                on_item(unsafe { item.into_notified() });
            });
        }
    }

    #[track_caller]
    pub(in crate::runtime) fn bind_task_in_group<F, S: Schedule>(
        owned: &crate::runtime::task::OwnedTasks<S>,
        scheduler: S,
        task_hooks: &crate::runtime::TaskHooks,
        future: F,
        id: crate::runtime::task::Id,
        spawned_at: crate::runtime::task::SpawnLocation,
        group: crate::loom::sync::Arc<super::task_group::TaskGroupInner>,
    ) -> (crate::task::JoinHandle<F::Output>, Option<Notified<S>>)
    where
        F: crate::future::Future + Send + 'static,
        F::Output: Send + 'static,
    {
        let (handle, notified) = owned.bind_with_group(future, scheduler, id, spawned_at, group);

        task_hooks.spawn(&crate::runtime::TaskMeta {
            id,
            spawned_at,
            #[cfg(all(tokio_unstable, feature = "schedule-latency"))]
            schedule_latency: None,
            _phantom: Default::default(),
        });

        (handle, notified)
    }
}

cfg_not_preempt_fair! {
    pub(super) struct InjectFairQueue<S: Schedule>(crate::runtime::scheduler::Inject<S>);

    impl<S: Schedule> FairQueue for InjectFairQueue<S> {
        type Item = Notified<S>;

        #[inline]
        fn push(&self, item: Self::Item) {
            self.0.push(item);
        }

        #[inline]
        fn pop(&self) -> Option<Self::Item> {
            self.0.pop()
        }

        #[inline]
        fn is_empty(&self) -> bool {
            self.0.is_empty()
        }

        #[inline]
        fn len(&self) -> usize {
            self.0.len()
        }

        fn close(&self) {
            self.0.close();
        }
    }

    impl<S: Schedule> DemotedStore for S {
        type Queue = InjectFairQueue<S>;

        #[inline]
        fn new_queue() -> Self::Queue {
            InjectFairQueue(crate::runtime::scheduler::Inject::new())
        }

        #[inline(always)]
        fn group_of(_group: &GroupHandle) -> Option<&DemotedGroup<Self::Queue>> {
            None
        }

        #[inline(always)]
        fn local_task_group(_task: &LocalNotified<Self>) -> Option<&DemotedGroup<Self::Queue>> {
            None
        }

        #[inline(always)]
        fn group_handle(_group: Option<&DemotedGroup<Self::Queue>>) -> GroupHandle {
            GroupHandle
        }

        #[inline]
        fn push_demoted(demoted: &DemotedQueue<Self::Queue>, task: Notified<Self>) {
            demoted.push_default(task);
        }

        #[inline(always)]
        fn try_demote_sticky(
            _demoted: &DemotedQueue<Self::Queue>,
            task: Notified<Self>,
        ) -> Result<(), Notified<Self>> {
            Err(task)
        }

        #[inline]
        fn pop_demoted<'rt>(
            demoted: &'rt DemotedQueue<Self::Queue>,
            session: &mut RunSession<'rt, Self::Queue>,
            clock: &mut SliceClock,
            worker_index: usize,
        ) -> Option<Notified<Self>> {
            let (item, guard) = demoted.pop_for_worker(worker_index)?;
            session.adopt(guard, clock);
            Some(item)
        }

        fn drain_demoted(
            demoted: &DemotedQueue<Self::Queue>,
            on_item: impl FnMut(Notified<Self>),
        ) {
            demoted.drain(on_item);
        }
    }
}
