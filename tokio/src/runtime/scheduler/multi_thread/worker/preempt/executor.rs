//! [`::preempt::Executor`] implementation bridging a multi-threaded Tokio
//! worker to the preemption pool.

use std::thread::ThreadId;
use std::time::Duration;

use preempt::{PollBudget, SliceOutcome, Step, Suspended};
use preempt_sched::Worker as SchedWorker;

use super::super::{Core, Handle, Notified, Worker};
use super::worker_state::{TurnExit, WorkerState};
use crate::loom::sync::Arc;
use crate::runtime::scheduler;
use crate::runtime::scheduler::multi_thread::park::HadDriver;
use crate::task::coop;

/// Per-worker state owned by the preemption pool for a logical Tokio worker.
pub(super) struct PreemptWorker {
    worker: Arc<Worker>,
    state: WorkerState,
    sched: SchedWorker<Notified>,
    last_thread_id: Option<ThreadId>,
}

impl ::preempt::Executor for PreemptWorker {
    type Task = (Notified, Arc<Handle>, Option<Duration>);

    fn next(&mut self, budget: PollBudget) -> Step<Self::Task> {
        if budget == PollBudget::ResumeOnly {
            if let Some(step) = self.try_resume_only() {
                return step;
            }
        }

        self.sync_thread_id();
        let _ = self.trace_if_requested();

        let mut retried_after_trace = false;
        loop {
            if !self.run_periodic_maintenance() {
                return Step::Exit;
            }

            if let Some(step) = self.try_dispatch(budget) {
                return step;
            }

            if !self.refresh_before_park() {
                return Step::Exit;
            }

            if self.trace_if_requested()
                && budget == PollBudget::Any
                && !retried_after_trace
                && (!self.worker.inject().is_empty() || self.sched.has_work())
            {
                retried_after_trace = true;
                continue;
            }

            self.sched.on_idle();
            return Step::Park;
        }
    }

    fn run_task((task, handle, task_schedule_latency): Self::Task) {
        let task = handle.shared.owned.assert_owner(task);
        let task_meta = task.task_meta(task_schedule_latency);
        let sched_handle = scheduler::Handle::MultiThread(Arc::clone(&handle));
        crate::runtime::context::enter_runtime(&sched_handle, true, |_| {
            coop::budget(|| {
                handle.task_hooks.poll_start_callback(&task_meta);
                let poll_guard = handle.shared.preempt.enter_poll(task.preempt_meta());
                task.run();
                drop(poll_guard);
                handle.task_hooks.poll_stop_callback(&task_meta);
            });
        });
    }

    fn on_completed(&mut self, outcome: SliceOutcome) {
        self.state
            .finish_turn(TurnExit::Completed(outcome), &self.worker, &mut self.sched);
    }

    fn on_preempted(&mut self, suspended: Suspended) {
        self.state.finish_turn(
            TurnExit::Preempted(suspended),
            &self.worker,
            &mut self.sched,
        );
    }

    fn on_blocking_handoff(&mut self) {
        self.state
            .finish_turn(TurnExit::BlockingHandoff, &self.worker, &mut self.sched);
    }

    fn park(&mut self) {
        self.state.pause_processing();
        let Some(core) = self.state.core_mut() else {
            return;
        };
        if core.is_shutdown || core.has_work_or_traced(&self.worker) {
            return;
        }

        if let Some(f) = &self.worker.handle.shared.config.before_park {
            f();
        }

        if core.transition_to_parked(&self.worker) {
            while !core.is_shutdown && !core.is_traced {
                core.stats.about_to_park();
                core.stats
                    .submit(&self.worker.handle.shared.worker_metrics[self.worker.index]);
                Self::turn_driver(core, &self.worker, None);
                core.stats.unparked();
                core.maintenance(&self.worker);
                if core.transition_from_parked(&self.worker) {
                    break;
                }
            }
        }

        if let Some(f) = &self.worker.handle.shared.config.after_unpark {
            f();
        }
    }

    fn has_local_work(&self) -> bool {
        // Only non-stealable LIFO work belongs in `slot.local_work`: stealable
        // tasks in `core.run_queue` (`remotes[i].steal`) are tracked live by
        // `PreemptShared::work_demand` so a sibling stealing the batch does not
        // leave a stale `local_work` flag triggering spurious preemptions.
        self.state.has_lifo_work()
    }
}

impl PreemptWorker {
    pub(super) fn new(
        worker: Arc<Worker>,
        core: Option<Box<Core>>,
        sched: SchedWorker<Notified>,
    ) -> Self {
        Self {
            worker,
            state: WorkerState::new(core),
            sched,
            last_thread_id: None,
        }
    }

    /// Lock-free, allocation-free fast path for `PollBudget::ResumeOnly`:
    /// resumes suspended work immediately so lock holders can make progress and
    /// return standby threads to the pool.
    fn try_resume_only(&mut self) -> Option<Step<<Self as ::preempt::Executor>::Task>> {
        if self.state.is_shutdown_requested() {
            return None;
        }
        let Some(Step::Resume(suspended)) = self.sched.next_suspended() else {
            return None;
        };
        self.state.begin_resume();
        Some(Step::Resume(suspended))
    }

    /// Advances the worker tick, runs periodic or post-preemption driver turns
    /// and maintenance, and transitions to `Processing`.
    ///
    /// Returns `false` if the runtime is shutting down.
    fn run_periodic_maintenance(&mut self) -> bool {
        let Some(driver_due) = self
            .state
            .tick_and_check_driver_due(self.worker.handle.shared.config.event_interval)
        else {
            self.state.shutdown(&self.worker, &mut self.sched);
            return false;
        };

        if driver_due {
            self.state.clear_driver_due();
            if let Some(core) = self.state.core_mut() {
                Self::turn_driver(core, &self.worker, Some(Duration::ZERO));
                core.maintenance(&self.worker);
            }
            if self.state.is_shutdown_requested() {
                self.state.shutdown(&self.worker, &mut self.sched);
                return false;
            }
            let _ = self.trace_if_requested();
        }

        self.state.enter_processing();
        self.state.is_active()
    }

    /// Attempts to pop and dispatch the next ready or suspended task.
    fn try_dispatch(
        &mut self,
        budget: PollBudget,
    ) -> Option<Step<<Self as ::preempt::Executor>::Task>> {
        let worker = &self.worker;
        let step = {
            let Some(core) = self.state.core_mut() else {
                return Some(Step::Exit);
            };
            self.sched.next_step(budget, || {
                core.next_task(worker).or_else(|| core.steal_work(worker))
            })?
        };

        Some(match step {
            Step::Poll(task) => {
                if let Some(core) = self.state.core_mut() {
                    Self::after_pop(core, worker, self.sched.has_work());
                }
                let task_schedule_latency = self.state.begin_poll(&task, worker);
                Step::Poll((task, Arc::clone(&worker.handle), task_schedule_latency))
            }
            Step::Resume(suspended) => {
                if let Some(core) = self.state.core_mut() {
                    Self::after_pop(core, worker, self.sched.has_work());
                }
                self.state.begin_resume();
                Step::Resume(suspended)
            }
            Step::Park | Step::Exit => {
                unreachable!("Worker::next_step returns only Poll or Resume")
            }
        })
    }

    /// Refreshes shutdown/trace flags and pauses processing stats before
    /// parking. Returns `false` if the runtime is shutting down.
    fn refresh_before_park(&mut self) -> bool {
        if let Some(core) = self.state.core_mut() {
            core.maintenance(&self.worker);
        }
        if self.state.is_shutdown_requested() {
            self.state.shutdown(&self.worker, &mut self.sched);
            return false;
        }
        self.state.pause_processing();
        true
    }

    fn turn_driver(core: &mut Core, worker: &Worker, timeout: Option<Duration>) {
        if let Some(mut park) = core.park.take() {
            let handle = &worker.handle;
            let had_driver = match timeout {
                Some(dur) => park.park_timeout(&handle.driver, dur),
                None => park.park(&handle.driver),
            };
            if had_driver == HadDriver::Yes {
                handle.shared.preempt.record_driver_turn();
            }
            core.park = Some(park);
            core.had_driver = had_driver;
        }
    }

    /// Runs a requested taskdump trace inside a full runtime and scheduler
    /// context so traced tasks can access runtime handles and re-wake
    /// themselves.
    ///
    /// Returns `true` if a trace ran.
    fn trace_if_requested(&mut self) -> bool {
        let worker = &self.worker;
        self.state.trace_if_requested(|core| {
            let sched_handle = scheduler::Handle::MultiThread(Arc::clone(&worker.handle));
            crate::runtime::context::enter_runtime(&sched_handle, true, |_| {
                let cx = scheduler::Context::MultiThread(super::super::Context {
                    worker: Arc::clone(worker),
                    core: std::cell::RefCell::new(None),
                    defer: crate::runtime::scheduler::Defer::new(),
                });
                crate::runtime::context::set_scheduler(&cx, || worker.handle.trace_core(core))
            })
        })
    }

    fn after_pop(core: &mut Core, worker: &Worker, has_fair_work: bool) {
        let notified = core.transition_from_searching(worker);
        let eager_driver_handoff = cfg!(tokio_unstable)
            && core.enable_eager_driver_handoff
            && core.had_driver == HadDriver::Yes;
        if eager_driver_handoff {
            core.had_driver = HadDriver::No;
        }
        if !notified
            && (eager_driver_handoff
                || core.has_tasks()
                || core.should_notify_others()
                || !worker.inject().is_empty()
                || has_fair_work)
        {
            worker.handle.notify_parked_local();
        }
    }

    fn sync_thread_id(&mut self) {
        let tid = std::thread::current().id();
        if self.last_thread_id != Some(tid) {
            self.last_thread_id = Some(tid);
            self.worker.handle.shared.worker_metrics[self.worker.index].set_thread_id(tid);
        }
    }
}

impl Drop for PreemptWorker {
    fn drop(&mut self) {
        self.state.shutdown(&self.worker, &mut self.sched);
    }
}
