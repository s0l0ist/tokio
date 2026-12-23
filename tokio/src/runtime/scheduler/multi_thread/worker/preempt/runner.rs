use super::super::loop_driver::{PollStep, TurnStep, WorkerDriver};
use super::super::{Context, Core, Handle, Worker};
#[cfg(feature = "preempt-hard")]
use super::shared::StartupToken;

use crate::loom::sync::Arc;
use crate::runtime::preempt::{
    protocol::Outcome, PollOutcome, RunGuard, SliceAccounting, SliceReport, SliceStart,
    SuspendedTask, WorkerTurn,
};
use crate::runtime::scheduler::preempt::{
    FairRunToken, NextPreempted, PreemptTurnState, SchedulerPreempt, SuspendedEntryGroup,
};
use crate::runtime::task;
use crate::runtime::task::fair::{GroupHandle, LiveHeader};
use crate::runtime::WorkerMetrics;
use crate::task::coop;

use std::ops::ControlFlow;
use std::time::Duration;

/// Minimum spacing between preemption-triggered zero-timeout shared driver
/// polls across sibling workers.
const DRIVER_POLL_COALESCE_INTERVAL: Duration = Duration::from_micros(250);

struct SuspendedWork<'cx> {
    task: SuspendedTask<'cx, coop::BurstBudget>,
    group: GroupHandle,
}

impl SuspendedEntryGroup for SuspendedWork<'_> {
    #[inline]
    fn group(&self) -> Option<&GroupHandle> {
        Some(&self.group)
    }
}

/// Multi-thread [`WorkerDriver`] plugging preemption into [`Context::run_loop`]
/// and [`Context::run_task`] without duplicating the scheduler loop.
struct PreemptDriver<'cx, 'w, 'slot> {
    cx: &'cx Context,
    turn: PreemptTurnState<'w, 'slot, SuspendedWork<'cx>>,
    ran_ready_since_driver_poll: bool,
    budget: coop::BurstBudget,
    pending_run_guard: FairRunToken<'cx, Arc<Handle>>,
}

impl<'cx, 'w, 'slot> PreemptDriver<'cx, 'w, 'slot> {
    fn new(cx: &'cx Context, turn: WorkerTurn<'w, 'slot, SuspendedWork<'cx>>) -> Self {
        Self {
            cx,
            turn: PreemptTurnState::new(turn),
            ran_ready_since_driver_poll: false,
            budget: coop::BurstBudget::initial(),
            pending_run_guard: RunGuard::none(),
        }
    }

    #[inline]
    fn preempt(&self) -> &'cx SchedulerPreempt<Arc<Handle>> {
        self.cx.worker.handle.shared.preempt.core()
    }

    #[inline]
    fn worker_metrics(&self) -> &'cx WorkerMetrics {
        &self.cx.worker.handle.shared.worker_metrics[self.cx.worker.index]
    }

    #[inline]
    fn has_ready_work(&self, core: &Core) -> bool {
        core.has_tasks() || !self.cx.worker.inject().is_empty()
    }

    #[inline]
    fn has_demoted(&self) -> bool {
        self.preempt().has_demoted()
    }

    #[inline]
    fn should_run_preempted(&self) -> bool {
        self.turn.should_run_preempted(self.preempt(), 0)
    }

    #[inline]
    fn should_handoff_to_suspended(&self, core: &Core) -> bool {
        let q = self.turn.queue();
        !q.is_empty()
            && (q.at_cap()
                || (self.has_ready_work(core)
                    && self
                        .cx
                        .worker
                        .handle
                        .shared
                        .idle
                        .has_available_sibling(core.is_searching)))
    }

    fn push(&mut self, susp: SuspendedTask<'cx, coop::BurstBudget>, group: GroupHandle) {
        let (preempt, metrics, idx) = (self.preempt(), self.worker_metrics(), self.cx.worker.index);
        self.turn
            .push_suspended(SuspendedWork { task: susp, group }, preempt, metrics, idx);
    }

    fn pop_for_resume(&mut self) -> Option<(SuspendedWork<'cx>, FairRunToken<'cx, Arc<Handle>>)> {
        let (preempt, metrics, idx) = (self.preempt(), self.worker_metrics(), self.cx.worker.index);
        self.turn.pop_suspended_for_resume(preempt, metrics, idx)
    }

    fn pop_for_drain(&mut self) -> Option<SuspendedWork<'cx>> {
        let (preempt, metrics, idx) = (self.preempt(), self.worker_metrics(), self.cx.worker.index);
        self.turn.pop_suspended_for_drain(preempt, metrics, idx)
    }

    fn drain_without_core(&mut self) {
        let (preempt, metrics, idx) = (self.preempt(), self.worker_metrics(), self.cx.worker.index);
        let sync_shared = !self.cx.preempt.core_handed_off();
        self.turn
            .drain_suspended_with(preempt, metrics, idx, sync_shared, |e| e.task);
    }

    #[inline]
    fn should_poll_driver_for_preempt(&self) -> bool {
        let handle = &self.cx.worker.handle;
        if !handle.driver.is_io_or_time_enabled() {
            return false;
        }
        if handle.has_per_worker_timer() {
            return true;
        }
        !handle.is_driver_parked()
            && handle
                .shared
                .preempt
                .try_claim_driver_poll(DRIVER_POLL_COALESCE_INTERVAL)
    }

    #[inline]
    fn should_poll_driver_before_preempted(&self) -> bool {
        let handle = &self.cx.worker.handle;
        if !handle.driver.is_io_or_time_enabled() {
            return false;
        }
        if handle.has_per_worker_timer() {
            return true;
        }
        if handle.is_driver_parked() {
            return false;
        }
        if self.ran_ready_since_driver_poll {
            handle.shared.preempt.record_driver_poll();
            return true;
        }
        handle
            .shared
            .preempt
            .try_claim_driver_poll(DRIVER_POLL_COALESCE_INTERVAL)
    }

    fn wake_local_deferred(&self, core: Box<Core>) -> Box<Core> {
        if self.cx.defer.is_empty() {
            return core;
        }
        *self.cx.core.borrow_mut() = Some(core);
        self.cx.wake_deferred_after_park();
        self.cx.core.borrow_mut().take().expect("core missing")
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_poll(
        &mut self,
        step: PollOutcome<'cx, coop::BurstBudget>,
        slice_start: SliceStart,
        is_preempted: bool,
        active_header: LiveHeader,
        run_guard: FairRunToken<'cx, Arc<Handle>>,
        group: GroupHandle,
    ) -> Option<(Box<Core>, Option<coop::BurstBudget>, SliceReport)> {
        let was_demoted = self.cx.preempt.take_demoted();
        let (preempt, metrics) = (self.preempt(), self.worker_metrics());
        let (outcome, report) = self.turn.complete_slice(metrics, slice_start, step);
        self.turn.account_slice(
            preempt,
            &report,
            SliceAccounting::new(is_preempted, was_demoted),
            &run_guard,
            &group,
        );
        let completed = match outcome {
            Outcome::Completed(budget) => {
                if !(is_preempted || was_demoted) {
                    self.ran_ready_since_driver_poll = true;
                }
                Some(budget)
            }
            Outcome::Suspended(susp) => {
                // SAFETY: On `Outcome::Suspended`, `LocalNotified` (and its
                // live task refcount) is still frozen inside the suspended
                // stack frame.
                unsafe { active_header.mark_cpu_bound() };
                self.push(susp, group);
                None
            }
        };
        // Keep `run_guard` live until after `self.push` has published
        // `worker_min_vruntime` so `min_vruntime` never sees an unanchored gap.
        run_guard.finish();

        let mut core = self.cx.core.borrow_mut().take()?;
        if self.cx.preempt.take_core_handed_off() {
            core.lifo_slot.sync_hint();
            let (preempt, metrics, idx) =
                (self.preempt(), self.worker_metrics(), self.cx.worker.index);
            self.turn.sync_suspended_state(preempt, metrics, idx);
        }
        if report.hard_suspended {
            #[cfg(feature = "preempt-hard")]
            core.stats.inc_hard_preempt_count();
        } else if report.soft_signaled() {
            core.stats.inc_soft_preempt_count();
            if self.cx.worker.inject().is_closed() {
                core.is_shutdown = true;
            }
        }
        core.stats.end_poll();
        Some((core, completed, report))
    }

    fn resume_entry(
        &mut self,
        mut core: Box<Core>,
        entry: SuspendedWork<'cx>,
        run_guard: FairRunToken<'cx, Arc<Handle>>,
    ) -> ControlFlow<(), Box<Core>> {
        if let Some(lifo_task) = core.lifo_slot.take() {
            core.run_queue.push_back_or_overflow(
                lifo_task,
                &*self.cx.worker.handle,
                &mut core.stats,
            );
        }

        let already_notified = self.cx.begin_poll_handoff(&mut core);
        if !already_notified && (self.has_ready_work(&core) || self.has_demoted()) {
            self.cx.worker.handle.notify_parked_local();
        }

        self.cx.assert_lifo_enabled_is_correct(&core);

        let _ = core.stats.start_poll(None);
        *self.cx.core.borrow_mut() = Some(core);

        self.cx.preempt.take_demoted();
        let slice_start = self
            .turn
            .start_slice_for::<Arc<Handle>>(true, &entry.group);
        let step = self.turn.worker_mut().resume(entry.task);
        let Some((mut core, _, _)) = self.finish_poll(
            step,
            slice_start,
            true,
            LiveHeader::none(),
            run_guard,
            entry.group,
        ) else {
            return ControlFlow::Break(());
        };
        self.cx.reset_lifo_enabled(&mut core);
        ControlFlow::Continue(core)
    }

    fn resume_next(&mut self, core: Box<Core>) -> ControlFlow<(), Box<Core>> {
        let (entry, run_guard) = self.pop_for_resume().expect("suspended task missing");
        self.resume_entry(core, entry, run_guard)
    }

    fn next_preempted(&mut self, core: Box<Core>) -> ControlFlow<(), TurnStep> {
        let (preempt, metrics, idx) = (self.preempt(), self.worker_metrics(), self.cx.worker.index);
        match self.turn.pop_preempted(preempt, metrics, idx) {
            Some(NextPreempted::Suspended(entry, run_guard)) => {
                ControlFlow::Continue(TurnStep::Handled(self.resume_entry(core, entry, run_guard)?))
            }
            Some(NextPreempted::Demoted(task, run_guard)) => {
                if self.has_demoted() {
                    self.cx.worker.handle.notify_parked_local();
                }
                self.pending_run_guard = run_guard;
                ControlFlow::Continue(TurnStep::RunDemoted(core, task))
            }
            None => ControlFlow::Continue(TurnStep::Handled(core)),
        }
    }
}

impl<'cx> WorkerDriver<'cx> for PreemptDriver<'cx, '_, '_> {
    fn maintenance(&mut self, cx: &'cx Context, mut core: Box<Core>) -> (Box<Core>, bool) {
        let due_maintenance = core.tick % cx.worker.handle.shared.config.event_interval == 0;
        if !self.turn.poll_driver && !due_maintenance {
            return (core, false);
        }
        self.turn.poll_driver = false;
        if !due_maintenance && !self.should_poll_driver_for_preempt() {
            if !self.has_ready_work(&core) {
                core = self.wake_local_deferred(core);
            }
            core.maintenance(&cx.worker);
            return (core, true);
        }
        if due_maintenance {
            cx.worker.handle.shared.preempt.record_driver_poll();
        }
        self.ran_ready_since_driver_poll = false;
        self.turn.invalidate_clock();
        let wake_deferred = due_maintenance || !self.has_ready_work(&core);

        super::super::super::counters::inc_num_maintenance();
        core.stats.end_processing_scheduled_tasks();
        core = if wake_deferred {
            cx.park_yield(core)
        } else {
            cx.preempt.without_defer_wake(|| cx.park_yield(core))
        };
        core.maintenance(&cx.worker);
        core.stats.start_processing_scheduled_tasks();
        (core, true)
    }

    fn before_ready(&mut self, _cx: &'cx Context, core: Box<Core>) -> ControlFlow<(), TurnStep> {
        if self.should_handoff_to_suspended(&core) {
            return ControlFlow::Continue(TurnStep::Handled(self.resume_next(core)?));
        }
        if self.should_run_preempted() {
            return self.next_preempted(core);
        }
        ControlFlow::Continue(TurnStep::Continue(core))
    }

    fn with_task_budget<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        self.budget = coop::BurstBudget::initial();
        f(self)
    }

    fn poll_once(
        &mut self,
        cx: &'cx Context,
        task: task::LocalNotified<Arc<Handle>>,
        task_schedule_latency: Option<Duration>,
        is_demoted: bool,
    ) -> ControlFlow<(), (Box<Core>, PollStep)> {
        cx.preempt.take_demoted();
        let (header, group) = task.fair_poll_meta();
        let run_guard =
            self.preempt()
                .or_begin_run(self.pending_run_guard.take(), cx.worker.index, &group);
        let budget = self.budget;
        let slice_start = self
            .turn
            .start_slice_for::<Arc<Handle>>(is_demoted, &group);
        let step = self.turn.worker_mut().poll(move || {
            budget.run(|| cx.poll_task(task, task_schedule_latency)).1
        });
        let Some((core, completed, report)) =
            self.finish_poll(step, slice_start, is_demoted, header, run_guard, group)
        else {
            return ControlFlow::Break(());
        };
        #[cfg(feature = "preempt-hard")]
        let Some(budget) = completed else {
            return ControlFlow::Continue((core, PollStep::Suspended));
        };
        #[cfg(not(feature = "preempt-hard"))]
        let budget = completed.expect("soft backend never suspends");
        self.budget = budget;
        let allow_lifo = !report.soft_signaled()
            && self.budget.has_remaining()
            && !self.should_run_preempted()
            && !self.turn.worker().gate_is_signaled();
        ControlFlow::Continue((core, PollStep::Completed { allow_lifo }))
    }

    fn on_idle(
        &mut self,
        cx: &'cx Context,
        mut core: Box<Core>,
        just_polled_driver: bool,
    ) -> ControlFlow<(), TurnStep> {
        if self.turn.queue().is_empty() && !self.has_demoted() {
            self.turn.invalidate_clock();
            return ControlFlow::Continue(TurnStep::Continue(core));
        }

        if core.is_searching {
            core.is_searching = false;
            if cx
                .worker
                .handle
                .shared
                .idle
                .transition_worker_from_searching()
            {
                cx.worker.handle.notify_if_work_pending();
            }
        }

        if !just_polled_driver {
            if self.should_poll_driver_before_preempted() {
                self.ran_ready_since_driver_poll = false;
                self.turn.invalidate_clock();
                core = cx.park_yield(core);
            } else {
                core = self.wake_local_deferred(core);
            }
            core.maintenance(&cx.worker);
        }
        core.stats.start_processing_scheduled_tasks();

        if core.is_shutdown || core.is_traced {
            return ControlFlow::Continue(TurnStep::Handled(core));
        }
        if self.has_ready_work(&core)
            && !self.should_handoff_to_suspended(&core)
            && !self.should_run_preempted()
        {
            return ControlFlow::Continue(TurnStep::Handled(core));
        }

        self.next_preempted(core)
    }

    fn on_shutdown(&mut self, cx: &'cx Context, mut core: Box<Core>) -> Option<Box<Core>> {
        while let Some(entry) = self.pop_for_drain() {
            *cx.core.borrow_mut() = Some(core);
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = self.turn.worker_mut().resume_uninterrupted(entry.task);
            }));
            core = cx.core.borrow_mut().take()?;
        }
        Some(core)
    }
}

impl Drop for PreemptDriver<'_, '_, '_> {
    fn drop(&mut self) {
        if !self.turn.queue().is_empty() {
            self.drain_without_core();
        }
    }
}

impl Context {
    /// Drives `core` through [`Context::run_loop`] with [`PreemptDriver`] if
    /// preemption is configured on this runtime. Returns `Some(core)` when
    /// preemption is disabled so the caller runs [`PlainDriver`](super::super::PlainDriver).
    pub(in super::super) fn try_run_preempt(&self, core: Box<Core>) -> Option<Box<Core>> {
        #[cfg(feature = "preempt-hard")]
        let startup = StartupToken::take_current();
        if !self.worker.handle.shared.preempt.is_enabled() {
            #[cfg(feature = "preempt-hard")]
            startup.notify_ready();
            return Some(core);
        }

        struct ClearCoreLost<'a>(&'a Context);
        impl Drop for ClearCoreLost<'_> {
            fn drop(&mut self) {
                self.0.preempt.clear_core_lost();
            }
        }

        struct RestoreCoreOnUnwind<'a>(&'a Worker, Option<Box<Core>>);
        impl RestoreCoreOnUnwind<'_> {
            fn take(&mut self) -> Box<Core> {
                self.1.take().expect("core still guarded")
            }

            fn restore(&mut self) {
                if let Some(core) = self.1.take() {
                    self.0.core.set(core);
                }
            }
        }
        impl Drop for RestoreCoreOnUnwind<'_> {
            fn drop(&mut self) {
                self.restore();
            }
        }

        // Declare `startup` before `core_guard` so an unwind restores `core`
        // BEFORE dropping `startup`'s channel sender and unblocking launch.
        #[cfg(feature = "preempt-hard")]
        let allow_fallback = !startup.is_initial();
        #[cfg(not(feature = "preempt-hard"))]
        let allow_fallback = true;
        #[cfg(feature = "preempt-hard")]
        let mut startup = Some(startup);
        let mut core_guard = RestoreCoreOnUnwind(&self.worker, Some(core));
        if let Some(Err(err)) = self.worker.handle.shared.preempt.core().enter_worker(
            allow_fallback,
            |turn, fell_back| {
                let _clear_core_lost = ClearCoreLost(self);
                #[cfg(feature = "preempt-hard")]
                {
                    if fell_back {
                        // Replacement worker spawned by `block_in_place`:
                        // degrade to soft preemption rather than abandoning
                        // `core`.
                        self.worker.handle.shared.worker_metrics[self.worker.index]
                            .inc_hard_preempt_fallback_count();
                    }
                    startup
                        .take()
                        .expect("startup token missing")
                        .notify_ready();
                }
                #[cfg(not(feature = "preempt-hard"))]
                let _ = fell_back;
                let core = core_guard.take();
                core.lifo_slot.sync_hint();
                let mut driver = PreemptDriver::new(self, turn);
                self.run_loop(core, &mut driver);
            },
        ) {
            core_guard.restore();
            #[cfg(feature = "preempt-hard")]
            startup
                .take()
                .expect("startup token missing")
                .notify_err(err);
            #[cfg(not(feature = "preempt-hard"))]
            let _ = err;
        }
        None
    }
}
