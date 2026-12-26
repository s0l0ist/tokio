use super::root::{RootSlot, SuspendedEntry};
use super::super::{Context, Core, Handle};

use crate::loom::sync::Arc;
use crate::runtime::preempt::{
    Either, LocalDemoted, PreemptTurn, PreemptWorker, PreemptedChoice, Resumed, SliceOutcome,
    WorkerTurn,
};
use crate::runtime::task::LocalNotified;
use crate::util::WakerRef;

use std::future::Future;
use std::ops::ControlFlow;
use std::pin::Pin;

/// Current-thread [`super::super::loop_driver::BlockOnDriver`] plugging
/// preemption into [`Context::block_on_loop`] without duplicating the
/// `block_on` loop.
pub(super) struct PreemptBlockOn<'ctx, 'w, 'fut, 'pw, 'slot, F: Future> {
    context: &'ctx Context,
    pub(super) turn: PreemptTurn<'ctx, 'pw, 'slot, SuspendedEntry<'ctx, 'w, 'fut, F>, Arc<Handle>>,
    waker: &'w WakerRef<'ctx>,
    pub(super) root: RootSlot<'ctx, 'fut, F>,
}

impl<'ctx, 'w, 'fut, 'pw, 'slot, F: Future> PreemptBlockOn<'ctx, 'w, 'fut, 'pw, 'slot, F> {
    pub(super) fn new(
        context: &'ctx Context,
        turn: WorkerTurn<'pw, 'slot, SuspendedEntry<'ctx, 'w, 'fut, F>>,
        future: Pin<&'fut mut F>,
        waker: &'w WakerRef<'ctx>,
    ) -> Self {
        let turn = PreemptTurn::new(
            turn,
            &context.handle.shared.preempt,
            &context.handle.shared.worker_metrics,
            0,
        );
        Self {
            context,
            turn,
            waker,
            root: RootSlot::new(&context.handle, future),
        }
    }

    #[inline]
    pub(super) fn handle(&self) -> &'ctx Handle {
        &self.context.handle
    }

    #[inline]
    pub(super) fn has_spawned_tasks(&self, core: &Core) -> bool {
        !core.tasks.is_empty() || !self.handle().shared.inject.is_empty()
    }

    #[inline]
    pub(super) fn can_poll_ready(&self) -> bool {
        self.turn.can_poll_ready(&self.root)
    }

    pub(super) fn run_next_preempted(&mut self, mut core: Box<Core>) -> (Box<Core>, Option<F::Output>)
    where
        'fut: 'w,
    {
        match self.turn.next_preempted(&mut self.root) {
            PreemptedChoice::Local(demoted_root) => {
                self.poll_root_fut(core, demoted_root.into_pin(), true)
            }
            PreemptedChoice::Demoted(task) => {
                self.root.clear_prefer_spawned();
                let task = self.handle().shared.owned.assert_owner(task);
                core = self.poll_task(task, core, true);
                (core, None)
            }
            PreemptedChoice::Suspended(resumed) => self.resume_entry(core, resumed),
            PreemptedChoice::None => (core, None),
        }
    }

    fn record_slice_metrics<R>(core: &mut Core, outcome: &SliceOutcome<R>) {
        match outcome {
            SliceOutcome::Completed {
                soft_signaled: true,
                ..
            } => core.metrics.inc_soft_preempt_count(),
            SliceOutcome::Completed {
                soft_signaled: false,
                ..
            } => {}
            SliceOutcome::Suspended => {
                #[cfg(feature = "preempt-hard")]
                core.metrics.inc_hard_preempt_count();
            }
        }
    }

    fn finish_root_outcome(
        &mut self,
        core: &mut Core,
        outcome: SliceOutcome<Option<F::Output>>,
    ) -> Option<F::Output> {
        Self::record_slice_metrics(core, &outcome);
        match outcome {
            SliceOutcome::Completed { value, .. } => value,
            SliceOutcome::Suspended => {
                self.root.on_suspended();
                None
            }
        }
    }

    pub(super) fn poll_ready_root(&mut self, core: Box<Core>) -> (Box<Core>, Option<F::Output>)
    where
        'fut: 'w,
    {
        let has_preempted = self.turn.has_preempted(&self.root);
        let fut = self.root.take_ready(has_preempted);
        self.poll_root_fut(core, fut, false)
    }

    fn poll_root_fut(
        &mut self,
        core: Box<Core>,
        mut fut: Pin<&'fut mut F>,
        is_demoted: bool,
    ) -> (Box<Core>, Option<F::Output>)
    where
        'fut: 'w,
    {
        let waker = self.waker;
        let root = &mut self.root;
        let turn = &mut self.turn;
        let (mut core, outcome) = self.context.enter(core, || {
            turn.run_ungrouped(
                is_demoted,
                move || {
                    let mut cx = std::task::Context::from_waker(waker);
                    let res = crate::task::coop::budget(|| fut.as_mut().poll(&mut cx));
                    (fut, res)
                },
                SuspendedEntry::Root,
                |(fut, res), soft_signaled| root.complete(fut, res, soft_signaled),
            )
        });
        let out = self.finish_root_outcome(&mut core, outcome);
        (core, out)
    }

    pub(super) fn poll_task(
        &mut self,
        task: LocalNotified<Arc<Handle>>,
        mut core: Box<Core>,
        is_preempted: bool,
    ) -> Box<Core> {
        let schedule_latency_context = task
            .get_scheduled_at()
            .prepare(self.handle().shared.schedule_latency_start);
        let task_schedule_latency = core.metrics.start_poll(schedule_latency_context);

        let context = self.context;
        let extra_demoted = self.root.is_demoted();
        let (mut core, outcome) = context.enter(core, || {
            self.turn.run_task(
                task,
                is_preempted,
                extra_demoted,
                move |task| {
                    crate::task::coop::budget(|| context.poll_task(task, task_schedule_latency));
                },
                |task, group| SuspendedEntry::Task { task, group },
            )
        });
        core.metrics.end_poll();
        Self::record_slice_metrics(&mut core, &outcome);
        core
    }

    fn resume_entry(
        &mut self,
        mut core: Box<Core>,
        resumed: Resumed<SuspendedEntry<'ctx, 'w, 'fut, F>>,
    ) -> (Box<Core>, Option<F::Output>)
    where
        'fut: 'w,
    {
        match resumed.split(|entry| match entry {
            SuspendedEntry::Root(susp) => Either::Left(susp),
            SuspendedEntry::Task { task, .. } => Either::Right(task),
        }) {
            Either::Left(resumed) => {
                self.root.on_popped_suspended();
                let root = &mut self.root;
                let turn = &mut self.turn;
                let (mut core, outcome) = self.context.enter(core, || {
                    turn.resume_ungrouped(
                        resumed,
                        SuspendedEntry::Root,
                        |(fut, res), soft_signaled| root.complete(fut, res, soft_signaled),
                    )
                });
                let out = self.finish_root_outcome(&mut core, outcome);
                (core, out)
            }
            Either::Right(resumed) => {
                let _ = core.metrics.start_poll(None);
                let extra_demoted = self.root.is_demoted();
                let (mut core, outcome) = self.context.enter(core, || {
                    self.turn.resume_task(
                        resumed,
                        extra_demoted,
                        |task, group| SuspendedEntry::Task { task, group },
                    )
                });
                core.metrics.end_poll();
                Self::record_slice_metrics(&mut core, &outcome);
                (core, None)
            }
        }
    }

    pub(super) fn drain_with_core(&mut self, core: Box<Core>, catch_panics: bool) -> Box<Core> {
        let context = self.context;
        let root = &mut self.root;
        let mut core = Some(core);
        let _ = self.turn.drain_with::<()>(true, |worker, entry| {
            let c = core.take().expect("core missing");
            let (c, ()) = context.enter(c, || {
                drain_suspended_entry(worker, root, entry, catch_panics);
            });
            core = Some(c);
            ControlFlow::Continue(())
        });
        core.expect("core missing")
    }
}

fn drain_suspended_entry<'ctx, 'w, 'fut, F: Future>(
    worker: &mut PreemptWorker<'_, '_>,
    root: &mut RootSlot<'ctx, 'fut, F>,
    entry: SuspendedEntry<'ctx, 'w, 'fut, F>,
    catch_panics: bool,
) {
    let resume = || match entry {
        SuspendedEntry::Root(susp) => {
            root.on_popped_suspended();
            let _ = worker.resume_uninterrupted(susp);
        }
        SuspendedEntry::Task { task: susp, .. } => {
            worker.resume_uninterrupted(susp);
        }
    };
    if catch_panics {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(resume));
    } else {
        resume();
    }
}

impl<F: Future> Drop for PreemptBlockOn<'_, '_, '_, '_, '_, F> {
    fn drop(&mut self) {
        let root = &mut self.root;
        let _ = self.turn.drain_with::<()>(true, |worker, entry| {
            drain_suspended_entry(worker, root, entry, true);
            ControlFlow::Continue(())
        });
    }
}
