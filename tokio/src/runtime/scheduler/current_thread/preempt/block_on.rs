use super::super::loop_driver::{BlockOnDriver, BlockOnStep};
use super::super::{Context, Core, Handle};

use crate::loom::sync::Arc;
use crate::runtime::context;
use crate::runtime::preempt::{
    protocol::Outcome, PollOutcome, RunGuard, SliceAccounting, SliceStart, SuspendedTask,
    TurnChoice, WorkerTurn,
};
use crate::runtime::scheduler::preempt::{
    FairRunToken, PreemptTurnState, SchedulerPreempt, SuspendedEntryGroup,
};
use crate::runtime::scheduler::Defer;
use crate::runtime::task::fair::{GroupHandle, LiveHeader};
use crate::runtime::task::LocalNotified;
use crate::runtime::WorkerMetrics;
use crate::util::WakerRef;

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::Ordering::Acquire;
use std::task::Poll::{Pending, Ready};

/// Flushes any deferred wakers left behind when `CoreGuard` drops (e.g. if
/// `block_on` unwound mid-poll or while draining hard-suspended tasks) so tasks
/// are never stranded without a wakeup.
pub(in super::super) fn flush_deferred(defer: &Defer) {
    if !defer.is_empty() {
        if std::thread::panicking() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                defer.wake();
            }));
        } else {
            defer.wake();
        }
    }
}

enum SuspendedEntry<'ctx, 'w, 'fut, F: Future> {
    Root(SuspendedTask<'w, (Pin<&'fut mut F>, std::task::Poll<F::Output>)>),
    Task {
        task: SuspendedTask<'ctx, ()>,
        group: GroupHandle,
    },
}

impl<F: Future> SuspendedEntryGroup for SuspendedEntry<'_, '_, '_, F> {
    #[inline]
    fn group(&self) -> Option<&GroupHandle> {
        match self {
            Self::Task { group, .. } => Some(group),
            Self::Root(_) => None,
        }
    }
}

/// Current-thread [`BlockOnDriver`] plugging preemption into
/// [`Context::block_on_loop`] without duplicating the `block_on` loop.
struct PreemptBlockOn<'ctx, 'w, 'fut, 'pw, 'slot, F: Future> {
    context: &'ctx Context,
    turn: PreemptTurnState<'pw, 'slot, SuspendedEntry<'ctx, 'w, 'fut, F>>,
    waker: &'w WakerRef<'ctx>,
    root_future: Option<Pin<&'fut mut F>>,
    root_suspended: bool,
    root_demoted: bool,
    /// Ensures spawned tasks cannot starve behind a self-yielding root future
    /// when a strict demotion controller yields to preempted work after 1
    /// ready poll.
    prefer_spawned: bool,
    just_polled_driver: bool,
}

impl<'ctx, 'w, 'fut, 'pw, 'slot, F: Future> PreemptBlockOn<'ctx, 'w, 'fut, 'pw, 'slot, F> {
    fn new(
        context: &'ctx Context,
        turn: WorkerTurn<'pw, 'slot, SuspendedEntry<'ctx, 'w, 'fut, F>>,
        future: Pin<&'fut mut F>,
        waker: &'w WakerRef<'ctx>,
    ) -> Self {
        Self {
            context,
            turn: PreemptTurnState::new(turn),
            waker,
            root_future: Some(future),
            root_suspended: false,
            root_demoted: false,
            prefer_spawned: false,
            just_polled_driver: false,
        }
    }

    #[inline]
    fn handle(&self) -> &'ctx Handle {
        &self.context.handle
    }

    #[inline]
    fn preempt(&self) -> &'ctx SchedulerPreempt<Arc<Handle>> {
        self.handle().shared.preempt.core()
    }

    #[inline]
    fn worker_metrics(&self) -> &'ctx WorkerMetrics {
        &self.handle().shared.worker_metrics
    }

    #[inline]
    fn has_spawned_tasks(&self, core: &Core) -> bool {
        !core.tasks.is_empty() || !self.handle().shared.inject.is_empty()
    }

    #[inline]
    fn has_demoted_spawned(&self) -> bool {
        self.preempt().has_demoted()
    }

    #[inline]
    fn has_demoted(&self) -> bool {
        self.root_demoted || self.has_demoted_spawned()
    }

    #[inline]
    fn can_poll_ready(&self) -> bool {
        self.turn
            .can_poll_ready(self.preempt(), usize::from(self.root_demoted))
    }

    #[inline]
    fn can_poll_root_inner(&self, has_spawned: bool) -> bool {
        !self.root_suspended
            && !self.root_demoted
            && self.can_poll_ready()
            && !(self.prefer_spawned && has_spawned)
    }

    fn run_next_preempted(&mut self, core: Box<Core>) -> (Box<Core>, Option<F::Output>)
    where
        'fut: 'w,
    {
        match self.turn.next_preempted(self.has_demoted()) {
            TurnChoice::ResumeSuspended => self.resume_next(core),
            TurnChoice::PollDemoted => {
                let (core, out, ran) = self.poll_next_demoted(core);
                if ran || out.is_some() {
                    return (core, out);
                }
                if !self.turn.queue().is_empty() {
                    return self.resume_next(core);
                }
                (core, None)
            }
            TurnChoice::Ready | TurnChoice::Idle => (core, None),
        }
    }

    fn push_root(
        &mut self,
        susp: SuspendedTask<'w, (Pin<&'fut mut F>, std::task::Poll<F::Output>)>,
    ) {
        debug_assert!(!self.root_suspended);
        self.root_suspended = true;
        let (preempt, metrics) = (self.preempt(), self.worker_metrics());
        self.turn
            .push_suspended(SuspendedEntry::Root(susp), preempt, metrics, 0);
    }

    fn push_task(&mut self, susp: SuspendedTask<'ctx, ()>, group: GroupHandle) {
        let (preempt, metrics) = (self.preempt(), self.worker_metrics());
        self.turn.push_suspended(
            SuspendedEntry::Task { task: susp, group },
            preempt,
            metrics,
            0,
        );
    }

    fn pop_for_resume(
        &mut self,
    ) -> Option<(
        SuspendedEntry<'ctx, 'w, 'fut, F>,
        FairRunToken<'ctx, Arc<Handle>>,
    )> {
        let (preempt, metrics) = (self.preempt(), self.worker_metrics());
        let (entry, run_guard) = self.turn.pop_suspended_for_resume(preempt, metrics, 0)?;
        if matches!(entry, SuspendedEntry::Root(_)) {
            self.root_suspended = false;
        }
        Some((entry, run_guard))
    }

    fn pop_for_drain(&mut self) -> Option<SuspendedEntry<'ctx, 'w, 'fut, F>> {
        let (preempt, metrics) = (self.preempt(), self.worker_metrics());
        let entry = self.turn.pop_suspended_for_drain(preempt, metrics, 0)?;
        if matches!(entry, SuspendedEntry::Root(_)) {
            self.root_suspended = false;
        }
        Some(entry)
    }

    fn finish_root(
        &mut self,
        core: &mut Core,
        step: PollOutcome<'w, (Pin<&'fut mut F>, std::task::Poll<F::Output>)>,
        slice_start: SliceStart,
        is_preempted: bool,
    ) -> Option<F::Output>
    where
        'fut: 'w,
    {
        let (preempt, metrics) = (self.preempt(), self.worker_metrics());
        let (outcome, report) = self.turn.complete_slice(metrics, slice_start, step);
        let out = match outcome {
            Outcome::Completed((fut, res)) => {
                if report.soft_signaled() {
                    core.metrics.inc_soft_preempt_count();
                }
                self.root_future = Some(fut);
                match res {
                    Ready(v) => Some(v),
                    Pending => {
                        if report.soft_signaled() && self.handle().shared.woken.load(Acquire) {
                            self.root_demoted = true;
                        }
                        None
                    }
                }
            }
            Outcome::Suspended(susp) => {
                #[cfg(feature = "preempt-hard")]
                core.metrics.inc_hard_preempt_count();
                self.push_root(susp);
                None
            }
        };
        let accounting = SliceAccounting::new(is_preempted, self.root_demoted)
            .with_extra_demoted(self.root_demoted);
        self.turn.account_slice(
            preempt,
            &report,
            accounting,
            &RunGuard::none(),
            &GroupHandle::default(),
        );
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_task(
        &mut self,
        core: &mut Core,
        step: PollOutcome<'ctx, ()>,
        slice_start: SliceStart,
        is_preempted: bool,
        active_header: LiveHeader,
        run_guard: FairRunToken<'ctx, Arc<Handle>>,
        group: GroupHandle,
    ) {
        let was_demoted = self.handle().shared.preempt.take_demoted();
        let (preempt, metrics) = (self.preempt(), self.worker_metrics());
        let (outcome, report) = self.turn.complete_slice(metrics, slice_start, step);
        let accounting =
            SliceAccounting::new(is_preempted, was_demoted).with_extra_demoted(self.root_demoted);
        self.turn
            .account_slice(preempt, &report, accounting, &run_guard, &group);
        match outcome {
            Outcome::Completed(()) => {
                if report.soft_signaled() {
                    core.metrics.inc_soft_preempt_count();
                }
            }
            Outcome::Suspended(susp) => {
                #[cfg(feature = "preempt-hard")]
                core.metrics.inc_hard_preempt_count();
                // SAFETY: On `Outcome::Suspended`, `LocalNotified` (and its
                // live task refcount) is still frozen inside the suspended
                // stack frame.
                unsafe { active_header.mark_cpu_bound() };
                self.push_task(susp, group);
            }
        }
        // Keep `run_guard` live until after `self.push_task` has published
        // `worker_min_vruntime` so `min_vruntime` never sees an unanchored gap.
        run_guard.finish();
    }

    fn yield_to_driver(&mut self, mut core: Box<Core>) -> Box<Core> {
        self.turn.invalidate_clock();
        core.metrics.end_processing_scheduled_tasks();
        core = self.context.park_yield(core, self.handle());
        core.metrics.start_processing_scheduled_tasks();
        core
    }

    fn poll_root_inner(
        &mut self,
        core: Box<Core>,
        is_demoted: bool,
    ) -> (Box<Core>, Option<F::Output>)
    where
        'fut: 'w,
    {
        self.root_demoted = false;
        if is_demoted {
            self.turn.reset_demotion();
            self.prefer_spawned = true;
        } else if !self.turn.queue().is_empty() || self.has_demoted() {
            self.prefer_spawned = true;
        }
        let mut fut = self.root_future.take().expect("root future missing");
        let waker = self.waker;
        let slice_start = self
            .turn
            .start_slice_for::<Arc<Handle>>(is_demoted, &GroupHandle::default());
        let (mut core, step) = self.context.enter(core, || {
            self.turn.worker_mut().poll(move || {
                let mut cx = std::task::Context::from_waker(waker);
                let res = crate::task::coop::budget(|| fut.as_mut().poll(&mut cx));
                (fut, res)
            })
        });
        let out = self.finish_root(&mut core, step, slice_start, is_demoted);
        (core, out)
    }

    fn poll_next_demoted(&mut self, mut core: Box<Core>) -> (Box<Core>, Option<F::Output>, bool)
    where
        'fut: 'w,
    {
        if self.root_demoted
            && (!self.prefer_spawned || !self.has_demoted_spawned())
            && self.handle().reset_woken()
        {
            self.turn.note_demoted_chosen();
            let (core, out) = self.poll_root_inner(core, true);
            return (core, out, true);
        }
        if let Some((task, run_guard)) = self.preempt().pop_demoted_for_worker(0) {
            self.prefer_spawned = false;
            self.turn.note_demoted_chosen();
            let task = self.handle().shared.owned.assert_owner(task);
            core = self.poll_task(task, core, true, run_guard);
            return (core, None, true);
        }
        if self.root_demoted {
            if self.handle().reset_woken() {
                self.turn.note_demoted_chosen();
                let (core, out) = self.poll_root_inner(core, true);
                return (core, out, true);
            }
            self.root_demoted = false;
        }
        (core, None, false)
    }

    fn poll_task(
        &mut self,
        task: LocalNotified<Arc<Handle>>,
        mut core: Box<Core>,
        is_preempted: bool,
        run_guard: FairRunToken<'ctx, Arc<Handle>>,
    ) -> Box<Core> {
        let schedule_latency_context = task
            .get_scheduled_at()
            .prepare(self.handle().shared.schedule_latency_start);
        let task_schedule_latency = core.metrics.start_poll(schedule_latency_context);

        self.handle().shared.preempt.take_demoted();
        let (header, group) = task.fair_poll_meta();
        let run_guard = self.preempt().or_begin_run(run_guard, 0, &group);
        let slice_start = self
            .turn
            .start_slice_for::<Arc<Handle>>(is_preempted, &group);
        let context = self.context;
        let (mut core, step) = context.enter(core, || {
            self.turn.worker_mut().poll(move || {
                crate::task::coop::budget(|| context.poll_task(task, task_schedule_latency));
            })
        });
        core.metrics.end_poll();
        self.finish_task(
            &mut core,
            step,
            slice_start,
            is_preempted,
            header,
            run_guard,
            group,
        );
        core
    }

    fn resume_next(&mut self, mut core: Box<Core>) -> (Box<Core>, Option<F::Output>)
    where
        'fut: 'w,
    {
        let (entry, run_guard) = self.pop_for_resume().expect("suspended entry missing");
        match entry {
            SuspendedEntry::Root(susp) => {
                run_guard.finish();
                let slice_start = self
                    .turn
                    .start_slice_for::<Arc<Handle>>(true, &GroupHandle::default());
                let (mut core, step) = self
                    .context
                    .enter(core, || self.turn.worker_mut().resume(susp));
                let out = self.finish_root(&mut core, step, slice_start, true);
                (core, out)
            }
            SuspendedEntry::Task { task: susp, group } => {
                let _ = core.metrics.start_poll(None);
                self.handle().shared.preempt.take_demoted();
                let slice_start = self.turn.start_slice_for::<Arc<Handle>>(true, &group);
                let (mut core, step) = self
                    .context
                    .enter(core, || self.turn.worker_mut().resume(susp));
                core.metrics.end_poll();
                self.finish_task(
                    &mut core,
                    step,
                    slice_start,
                    true,
                    LiveHeader::none(),
                    run_guard,
                    group,
                );
                (core, None)
            }
        }
    }

    fn resume_entry(&mut self, entry: SuspendedEntry<'ctx, 'w, 'fut, F>, catch_panics: bool) {
        let resume = || match entry {
            SuspendedEntry::Root(susp) => {
                let _ = self.turn.worker_mut().resume_uninterrupted(susp);
            }
            SuspendedEntry::Task { task: susp, .. } => {
                self.turn.worker_mut().resume_uninterrupted(susp);
            }
        };
        if catch_panics {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(resume));
        } else {
            resume();
        }
    }

    fn drain_with_core(&mut self, mut core: Box<Core>, catch_panics: bool) -> Box<Core> {
        while let Some(entry) = self.pop_for_drain() {
            let (c, ()) = self
                .context
                .enter(core, || self.resume_entry(entry, catch_panics));
            core = c;
        }
        core
    }
}

impl<'w, 'fut: 'w, F: Future> BlockOnDriver<F::Output> for PreemptBlockOn<'_, 'w, 'fut, '_, '_, F> {
    fn on_outer_start(&mut self, _context: &Context, mut core: Box<Core>) -> Box<Core> {
        self.just_polled_driver = false;
        if std::mem::replace(&mut self.turn.poll_driver, false) {
            core = self.yield_to_driver(core);
            self.just_polled_driver = true;
        }
        if !self.has_spawned_tasks(&core) {
            self.prefer_spawned = false;
        }
        core
    }

    fn can_poll_root(&mut self, _context: &Context, core: &Core) -> bool {
        self.can_poll_root_inner(self.has_spawned_tasks(core))
    }

    fn poll_root(&mut self, _context: &Context, core: Box<Core>) -> (Box<Core>, Option<F::Output>) {
        self.just_polled_driver = false;
        self.poll_root_inner(core, false)
    }

    fn before_ready_task(
        &mut self,
        _context: &Context,
        mut core: Box<Core>,
    ) -> BlockOnStep<F::Output> {
        if std::mem::replace(&mut self.turn.poll_driver, false) {
            core = self.yield_to_driver(core);
            self.just_polled_driver = true;
            if self.can_poll_root_inner(self.has_spawned_tasks(&core))
                && self.handle().shared.woken.load(Acquire)
            {
                return BlockOnStep::ContinueOuter(core);
            }
        }

        if !self.can_poll_ready() {
            self.just_polled_driver = false;
            let (core, maybe_out) = self.run_next_preempted(core);
            return match maybe_out {
                Some(v) => BlockOnStep::Done(core, Some(v)),
                None => BlockOnStep::ContinueInner(core),
            };
        }

        BlockOnStep::Continue(core)
    }

    fn poll_ready_task(
        &mut self,
        _context: &Context,
        task: LocalNotified<Arc<Handle>>,
        core: Box<Core>,
    ) -> Box<Core> {
        self.just_polled_driver = false;
        self.prefer_spawned = false;
        self.poll_task(task, core, false, RunGuard::none())
    }

    fn on_idle(&mut self, _context: &Context, mut core: Box<Core>) -> BlockOnStep<F::Output> {
        self.prefer_spawned = false;
        if !self.turn.queue().is_empty() || self.has_demoted() {
            if !self.just_polled_driver {
                core = self.yield_to_driver(core);
            }
            self.just_polled_driver = false;

            if self.can_poll_ready()
                && ((!self.root_suspended
                    && !self.root_demoted
                    && self.handle().shared.woken.load(Acquire))
                    || self.has_spawned_tasks(&core))
            {
                return BlockOnStep::ContinueOuter(core);
            }

            let (core, maybe_out) = self.run_next_preempted(core);
            return match maybe_out {
                Some(v) => BlockOnStep::Done(core, Some(v)),
                None => BlockOnStep::ContinueInner(core),
            };
        }

        self.turn.invalidate_clock();
        BlockOnStep::Continue(core)
    }

    fn on_event_interval_end(&mut self, _context: &Context, core: Box<Core>) -> Box<Core> {
        debug_assert!(!self.just_polled_driver);
        self.turn.poll_driver = false;
        self.turn.invalidate_clock();
        core
    }

    fn finish(
        mut self,
        context: &Context,
        mut core: Box<Core>,
        out: Option<F::Output>,
    ) -> (Box<Core>, Option<F::Output>) {
        core = self.drain_with_core(core, out.is_none());
        let (mut core, ()) = context.enter(core, || context.defer.wake());
        let out = if core.unhandled_panic { None } else { out };
        core.submit_metrics(self.handle());
        (core, out)
    }
}

impl<F: Future> Drop for PreemptBlockOn<'_, '_, '_, '_, '_, F> {
    fn drop(&mut self) {
        while let Some(entry) = self.pop_for_drain() {
            self.resume_entry(entry, true);
        }
    }
}

impl Context {
    /// Drives `future` through [`Context::block_on_loop`] with
    /// [`PreemptBlockOn`] if preemption is configured on this runtime. Returns
    /// `Err((core, future))` when preemption is disabled so the caller runs
    /// `PlainBlockOn`.
    #[allow(clippy::type_complexity)]
    pub(in super::super) fn try_block_on_preempt<'ctx, 'w, 'fut: 'w, F: Future>(
        &'ctx self,
        core: Box<Core>,
        future: Pin<&'fut mut F>,
        waker: &'w WakerRef<'ctx>,
    ) -> Result<(Box<Core>, Option<F::Output>), (Box<Core>, Pin<&'fut mut F>)> {
        if !self.handle.shared.preempt.is_enabled() {
            return Err((core, future));
        }

        // Keep `core` stored in `self.core` across setup so any panic (for
        // example in a user `Gate::clone()`) lets `CoreGuard::drop` return
        // `core` cleanly to `CurrentThread`.
        *self.core.borrow_mut() = Some(core);

        let mut future = Some(future);
        let res = self
            .handle
            .shared
            .preempt
            .core()
            .enter_worker(true, |turn, fell_back| {
                // E.g. nested `current_thread::block_on` with `Hard` inside
                // a `multi_thread` `block_in_place` whose worker already
                // holds `ACTIVE_STATE`, or transient OS stack-setup failure:
                // degrade to soft preemption rather than panicking.
                #[cfg(feature = "preempt-hard")]
                if fell_back {
                    self.handle
                        .shared
                        .worker_metrics
                        .inc_hard_preempt_fallback_count();
                }
                #[cfg(not(feature = "preempt-hard"))]
                let _ = fell_back;
                let _outer_tls_defer = context::defer_outer_tls();
                let core = self.core.borrow_mut().take().expect("core missing");
                let future = future.take().expect("future missing");
                let driver = PreemptBlockOn::new(self, turn, future, waker);
                self.block_on_loop(core, driver)
            })
            .expect("preemption state checked above")
            .expect("soft fallback is infallible");
        Ok(res)
    }
}
