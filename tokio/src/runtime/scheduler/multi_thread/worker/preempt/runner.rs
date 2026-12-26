use super::super::loop_driver::TurnStep;
use super::super::{Context, Core, Handle};

use crate::loom::sync::Arc;
use crate::runtime::preempt::{
    DriverPollPolicy, NoLocalDemoted, PreemptTurn, PreemptedChoice, Resumed, SliceOutcome,
    SuspendedEntryGroup, SuspendedTask, WorkerTurn,
};
use crate::runtime::task::fair::GroupHandle;
use crate::task::coop;

use std::ops::ControlFlow;

pub(super) struct SuspendedWork<'cx> {
    pub(super) task: SuspendedTask<'cx, coop::Budget>,
    pub(super) group: GroupHandle,
}

impl SuspendedEntryGroup for SuspendedWork<'_> {
    #[inline]
    fn group(&self) -> Option<&GroupHandle> {
        Some(&self.group)
    }
}

pub(super) struct CompletedPoll {
    pub(super) budget: coop::Budget,
    pub(super) soft_signaled: bool,
}

/// Multi-thread [`WorkerDriver`](super::super::loop_driver::WorkerDriver)
/// plugging preemption into [`Context::run_loop`] and [`Context::run_task`]
/// without duplicating the scheduler loop.
pub(super) struct PreemptDriver<'cx, 'w, 'slot> {
    pub(super) cx: &'cx Context,
    pub(super) turn: PreemptTurn<'cx, 'w, 'slot, SuspendedWork<'cx>, Arc<Handle>>,
    pub(super) driver_poll: DriverPollPolicy,
    pub(super) budget: coop::Budget,
}

impl<'cx, 'w, 'slot> PreemptDriver<'cx, 'w, 'slot> {
    pub(super) fn new(cx: &'cx Context, turn: WorkerTurn<'w, 'slot, SuspendedWork<'cx>>) -> Self {
        let turn = PreemptTurn::new(
            turn,
            &cx.worker.handle.shared.preempt,
            &cx.worker.handle.shared.worker_metrics[cx.worker.index],
            cx.worker.index,
        );
        Self {
            cx,
            turn,
            driver_poll: DriverPollPolicy::new(),
            budget: coop::Budget::initial(),
        }
    }

    #[inline]
    pub(super) fn has_ready_work(&self, core: &Core) -> bool {
        core.has_tasks() || !self.cx.worker.inject().is_empty()
    }

    #[inline]
    pub(super) fn should_run_preempted(&self) -> bool {
        self.turn.should_run_preempted(&NoLocalDemoted)
    }

    #[inline]
    pub(super) fn should_handoff_to_suspended(&self, core: &Core) -> bool {
        self.turn.has_suspended()
            && (self.turn.suspended_at_cap()
                || (self.has_ready_work(core)
                    && self
                        .cx
                        .worker
                        .handle
                        .shared
                        .idle
                        .has_available_sibling(core.is_searching)))
    }

    pub(super) fn finish_poll(
        &mut self,
        outcome: SliceOutcome<coop::Budget>,
        is_preempted: bool,
    ) -> Option<(Box<Core>, Option<CompletedPoll>)> {
        let Some(mut core) = self.cx.core.borrow_mut().take() else {
            self.turn.release_session();
            return None;
        };
        if self.cx.preempt.take_reclaimed_handoff() {
            core.lifo_slot.sync_hint();
            self.turn.on_core_handoff();
        }
        let completed = match outcome {
            SliceOutcome::Completed {
                value: budget,
                soft_signaled,
                was_demoted,
            } => {
                if !(is_preempted || was_demoted) {
                    self.driver_poll.note_ready_poll();
                }
                if soft_signaled {
                    core.stats.inc_soft_preempt_count();
                    if self.cx.worker.inject().is_closed() {
                        core.is_shutdown = true;
                    }
                }
                Some(CompletedPoll {
                    budget,
                    soft_signaled,
                })
            }
            SliceOutcome::Suspended => {
                #[cfg(feature = "preempt-hard")]
                core.stats.inc_hard_preempt_count();
                None
            }
        };
        core.stats.end_poll();
        Some((core, completed))
    }

    fn resume_entry(
        &mut self,
        core: Box<Core>,
        resumed: Resumed<SuspendedWork<'cx>>,
    ) -> ControlFlow<(), Box<Core>> {
        let has_demoted = self.turn.has_demoted();
        self.cx.run_resumed_frame(core, has_demoted, || {
            let outcome = self.turn.resume_task(
                resumed.map(|entry| entry.task),
                false,
                |task, group| SuspendedWork { task, group },
            );
            self.finish_poll(outcome, true).map(|(core, _)| core)
        })
    }

    pub(super) fn resume_next(&mut self, core: Box<Core>) -> ControlFlow<(), Box<Core>> {
        let resumed = self
            .turn
            .pop_suspended_for_resume()
            .expect("suspended task missing");
        self.resume_entry(core, resumed)
    }

    pub(super) fn next_preempted(&mut self, core: Box<Core>) -> ControlFlow<(), TurnStep> {
        match self.turn.next_preempted(&mut NoLocalDemoted) {
            PreemptedChoice::Suspended(resumed) => {
                ControlFlow::Continue(TurnStep::Handled(self.resume_entry(core, resumed)?))
            }
            PreemptedChoice::Demoted(task) => {
                if self.turn.has_demoted() {
                    self.cx.worker.handle.notify_parked_local();
                }
                ControlFlow::Continue(TurnStep::RunDemoted(core, task))
            }
            PreemptedChoice::Local(never) => match never {},
            PreemptedChoice::None => ControlFlow::Continue(TurnStep::Handled(core)),
        }
    }
}

impl Drop for PreemptDriver<'_, '_, '_> {
    fn drop(&mut self) {
        let sync_shared = self.cx.preempt.is_attached();
        let _ = self.turn.drain_with::<()>(sync_shared, |worker, entry| {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = worker.resume_uninterrupted(entry.task);
            }));
            ControlFlow::Continue(())
        });
    }
}
