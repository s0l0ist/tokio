//! Explicit lifecycle state machine for a preemptive Tokio worker's `Core`.

use std::time::Duration;

use preempt::{SliceOutcome, Suspended};
use preempt_sched::Worker as SchedWorker;

use super::super::{Core, Notified, Worker};
use crate::loom::sync::Arc;
use crate::runtime::scheduler;

/// Kind of in-flight execution turn dispatched by `PreemptWorker::next`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TurnKind {
    /// Fresh task poll (`core.stats.start_poll` is open).
    Poll,
    /// Resumed suspended KLT (no `start_poll`, only `paced` turn is open).
    Resume,
}

/// Active lifecycle phase of a preemptive worker while it owns its `Core`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkerPhase {
    /// Between scheduled-task processing batches (`core.stats` is paused).
    /// When `driver_turn_due` is `true`, the next non-`ResumeOnly` `next()`
    /// call turns the resource driver before selecting another task.
    Idle { driver_turn_due: bool },
    /// Inside a `start_processing_scheduled_tasks()` batch, ready to dispatch.
    Processing,
    /// Dispatched a task (`Poll` or `Resume`) and awaiting `on_completed`,
    /// `on_preempted`, or a synchronous `block_in_place` handoff on the next
    /// `next()` call. `start_processing_scheduled_tasks()` is open.
    InTurn(TurnKind),
}

enum State {
    Active { core: Box<Core>, phase: WorkerPhase },
    Shutdown,
}

/// How an in-flight turn ended.
pub(super) enum TurnExit {
    Completed(SliceOutcome),
    Preempted(Suspended),
    BlockingHandoff,
}

/// Owns a logical worker's `Core` and enforces phase transition invariants
/// across polling, preemption, parking, taskdump tracing, and shutdown.
pub(super) struct WorkerState(State);

impl WorkerState {
    pub(super) fn new(core: Option<Box<Core>>) -> Self {
        Self(match core {
            Some(core) => State::Active {
                core,
                phase: WorkerPhase::Idle {
                    driver_turn_due: false,
                },
            },
            None => State::Shutdown,
        })
    }

    pub(super) fn is_active(&self) -> bool {
        matches!(self.0, State::Active { .. })
    }

    pub(super) fn is_shutdown_requested(&self) -> bool {
        match &self.0 {
            State::Active { core, .. } => core.is_shutdown,
            State::Shutdown => true,
        }
    }

    pub(super) fn has_lifo_work(&self) -> bool {
        matches!(
            &self.0,
            State::Active { core, .. } if core.lifo_slot.is_some()
        )
    }

    pub(super) fn core_mut(&mut self) -> Option<&mut Core> {
        match &mut self.0 {
            State::Active { core, .. } => Some(core),
            State::Shutdown => None,
        }
    }

    /// Advances the worker tick and reports whether a driver turn is due.
    /// Returns `None` if the worker is already shut down or shutdown has been
    /// requested.
    pub(super) fn tick_and_check_driver_due(&mut self, event_interval: u32) -> Option<bool> {
        let State::Active { core, phase } = &mut self.0 else {
            return None;
        };
        if core.is_shutdown {
            return None;
        }
        core.tick();
        Some(
            matches!(
                *phase,
                WorkerPhase::Idle {
                    driver_turn_due: true
                }
            ) || core.tick % event_interval == 0,
        )
    }

    pub(super) fn clear_driver_due(&mut self) {
        self.pause_processing();
        if let State::Active { phase, .. } = &mut self.0 {
            *phase = WorkerPhase::Idle {
                driver_turn_due: false,
            };
        }
    }

    pub(super) fn enter_processing(&mut self) {
        if let State::Active { core, phase } = &mut self.0 {
            debug_assert!(!matches!(*phase, WorkerPhase::InTurn(_)));
            if matches!(*phase, WorkerPhase::Idle { .. }) {
                core.stats.start_processing_scheduled_tasks();
                *phase = WorkerPhase::Processing;
            }
        }
    }

    pub(super) fn pause_processing(&mut self) {
        if let State::Active { core, phase } = &mut self.0 {
            debug_assert!(!matches!(*phase, WorkerPhase::InTurn(_)));
            if *phase == WorkerPhase::Processing {
                core.stats.end_processing_scheduled_tasks();
                *phase = WorkerPhase::Idle {
                    driver_turn_due: false,
                };
            }
        }
    }

    pub(super) fn begin_poll(&mut self, task: &Notified, worker: &Worker) -> Option<Duration> {
        let State::Active { core, phase } = &mut self.0 else {
            return None;
        };
        debug_assert_eq!(*phase, WorkerPhase::Processing);
        let schedule_latency_context = task
            .get_scheduled_at()
            .prepare(worker.handle.shared.schedule_latency_start);
        let task_schedule_latency = core.stats.start_poll(schedule_latency_context);
        *phase = WorkerPhase::InTurn(TurnKind::Poll);
        task_schedule_latency
    }

    pub(super) fn begin_resume(&mut self) {
        let State::Active { core, phase } = &mut self.0 else {
            return;
        };
        debug_assert!(!matches!(*phase, WorkerPhase::InTurn(_)));
        if matches!(*phase, WorkerPhase::Idle { .. }) {
            core.stats.start_processing_scheduled_tasks();
        }
        *phase = WorkerPhase::InTurn(TurnKind::Resume);
    }

    pub(super) fn finish_turn(
        &mut self,
        exit: TurnExit,
        worker: &Worker,
        sched: &mut SchedWorker<Notified>,
    ) {
        let State::Active { core, phase } = &mut self.0 else {
            return;
        };
        let WorkerPhase::InTurn(kind) = *phase else {
            debug_assert!(false, "finish_turn called outside InTurn: {phase:?}");
            return;
        };
        if kind == TurnKind::Poll {
            core.stats.end_poll();
        }
        match exit {
            TurnExit::Completed(outcome) => {
                sched.on_completed(&outcome);
                *phase = WorkerPhase::Processing;
            }
            TurnExit::Preempted(suspended) => {
                sched.on_preempted(suspended);
                core.stats.end_processing_scheduled_tasks();
                *phase = WorkerPhase::Idle {
                    driver_turn_due: true,
                };
                worker.handle.notify_parked_remote();
            }
            TurnExit::BlockingHandoff => {
                sched.on_blocking_handoff();
                *phase = WorkerPhase::Processing;
            }
        }
    }

    /// Temporarily takes ownership of `Core` to run a taskdump trace if
    /// `core.is_traced` is set, restoring the core and phase afterward.
    pub(super) fn trace_if_requested(
        &mut self,
        trace: impl FnOnce(Box<Core>) -> Box<Core>,
    ) -> bool {
        let is_traced = matches!(&self.0, State::Active { core, .. } if core.is_traced);
        if !is_traced {
            return false;
        }
        self.pause_processing();
        let State::Active { core, phase } = std::mem::replace(&mut self.0, State::Shutdown) else {
            return false;
        };
        let core = trace(core);
        self.0 = State::Active { core, phase };
        true
    }

    pub(super) fn shutdown(&mut self, worker: &Worker, sched: &mut SchedWorker<Notified>) {
        let State::Active { mut core, phase } = std::mem::replace(&mut self.0, State::Shutdown)
        else {
            return;
        };
        match phase {
            WorkerPhase::InTurn(TurnKind::Poll) => {
                core.stats.end_poll();
                core.stats.end_processing_scheduled_tasks();
            }
            WorkerPhase::InTurn(TurnKind::Resume) | WorkerPhase::Processing => {
                core.stats.end_processing_scheduled_tasks();
            }
            WorkerPhase::Idle { .. } => {}
        }
        sched.on_idle();
        core.stats
            .submit(&worker.handle.shared.worker_metrics[worker.index]);
        let sched_handle = scheduler::Handle::MultiThread(Arc::clone(&worker.handle));
        let shutdown = || {
            core.pre_shutdown(worker);
            worker.handle.shutdown_core(core);
        };
        if crate::runtime::context::current_enter_context().is_entered() {
            // `PoolHandle::detach()` may drop the final worker boxes on an
            // outer runtime's worker thread if all KLTs have already exited.
            // Set only the current handle rather than re-entering a runtime.
            let _enter = crate::runtime::context::try_set_current(&sched_handle);
            shutdown();
        } else {
            crate::runtime::context::enter_runtime(&sched_handle, true, |_| shutdown());
        }
    }
}
