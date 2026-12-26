//! Preemptible slice execution and accounting on [`PreemptTurn`].

use super::{PreemptTurn, Resumed, SliceOutcome, SuspendedEntryGroup};
use crate::runtime::context;
use crate::runtime::preempt::demoted::DemotedStore;
use crate::runtime::preempt::host::PreemptHost;
use crate::runtime::preempt::{
    protocol::Outcome, PollOutcome, PreemptWorker, SliceAccounting, SliceReport, SliceStart,
    SuspendedTask,
};
use crate::runtime::task::fair::GroupHandle;
use crate::runtime::task::LocalNotified;

impl<'rt, 'pw, 'slot, E: SuspendedEntryGroup, H: PreemptHost>
    PreemptTurn<'rt, 'pw, 'slot, E, H>
{
    /// Executes a single task poll slice inside this turn's sticky session,
    /// handling demotion-latch scoping, slice timing/accounting, and
    /// suspended-entry publication atomically.
    pub(in crate::runtime) fn run_task<'env, R>(
        &mut self,
        task: LocalNotified<H>,
        is_preempted: bool,
        extra_demoted: bool,
        poll: impl FnOnce(LocalNotified<H>) -> R + 'env,
        wrap_suspended: impl FnOnce(SuspendedTask<'env, R>, GroupHandle) -> E,
    ) -> SliceOutcome<R>
    where
        R: 'env,
    {
        self.session
            .prepare(H::local_task_group(&task), self.inner.clock_mut());
        self.exec_slice(
            is_preempted,
            extra_demoted,
            |worker| {
                let demoted_scope = context::DemotionScope::enter();
                let step = worker.poll(move || poll(task));
                (step, demoted_scope.finish())
            },
            |value, _soft_signaled, was_demoted| (value, was_demoted, extra_demoted),
            wrap_suspended,
        )
    }

    /// Resumes a previously suspended grouped task represented by a linear
    /// [`Resumed`] token, re-pushing it under the active group guard if
    /// suspended again.
    pub(in crate::runtime) fn resume_task<'env, R>(
        &mut self,
        resumed: Resumed<SuspendedTask<'env, R>>,
        extra_demoted: bool,
        wrap_suspended: impl FnOnce(SuspendedTask<'env, R>, GroupHandle) -> E,
    ) -> SliceOutcome<R>
    where
        R: 'env,
    {
        self.exec_slice(
            true,
            extra_demoted,
            |worker| {
                let demoted_scope = context::DemotionScope::enter();
                let step = worker.resume(resumed.0);
                (step, demoted_scope.finish())
            },
            |value, _soft_signaled, was_demoted| (value, was_demoted, extra_demoted),
            wrap_suspended,
        )
    }

    /// Executes one ungrouped poll slice (such as `current_thread`'s root
    /// future), letting `on_completed` classify whether the completed poll
    /// demoted the future before slice accounting runs.
    pub(crate) fn run_ungrouped<'env, R, O>(
        &mut self,
        is_demoted: bool,
        poll: impl FnOnce() -> R + 'env,
        wrap_suspended: impl FnOnce(SuspendedTask<'env, R>) -> E,
        on_completed: impl FnOnce(R, bool) -> (O, bool),
    ) -> SliceOutcome<O>
    where
        R: 'env,
    {
        self.session.prepare(None, self.inner.clock_mut());
        self.exec_slice(
            is_demoted,
            false,
            |worker| (worker.poll(poll), false),
            |value, soft_signaled, _| {
                let (output, demoted) = on_completed(value, soft_signaled);
                (output, demoted, demoted)
            },
            |susp, _group| wrap_suspended(susp),
        )
    }

    /// Resumes an ungrouped suspended entry represented by a linear [`Resumed`]
    /// token.
    pub(crate) fn resume_ungrouped<'env, R, O>(
        &mut self,
        resumed: Resumed<SuspendedTask<'env, R>>,
        wrap_suspended: impl FnOnce(SuspendedTask<'env, R>) -> E,
        on_completed: impl FnOnce(R, bool) -> (O, bool),
    ) -> SliceOutcome<O>
    where
        R: 'env,
    {
        self.exec_slice(
            true,
            false,
            |worker| (worker.resume(resumed.0), false),
            |value, soft_signaled, _| {
                let (output, demoted) = on_completed(value, soft_signaled);
                (output, demoted, demoted)
            },
            |susp, _group| wrap_suspended(susp),
        )
    }

    /// Unified slice pipeline: starts slice timing in the active session,
    /// executes `run`, records fallback/driver-poll signals, accounts the slice
    /// while the session guard is anchored, and publishes any suspended entry.
    fn exec_slice<'env, R, O>(
        &mut self,
        is_preempted: bool,
        extra_demoted_on_suspend: bool,
        run: impl FnOnce(&mut PreemptWorker<'pw, 'slot>) -> (PollOutcome<'env, R>, bool),
        on_completed: impl FnOnce(R, bool, bool) -> (O, bool, bool),
        wrap_suspended: impl FnOnce(SuspendedTask<'env, R>, GroupHandle) -> E,
    ) -> SliceOutcome<O>
    where
        R: 'env,
    {
        let slice_start = self
            .inner
            .start_slice_in_session(&self.session, is_preempted);
        let (step, scoped_demoted) = run(self.inner.worker_mut());
        let (outcome, report) = self.complete_slice(slice_start, step);
        match outcome {
            Outcome::Completed(value) => {
                let soft_signaled = report.soft_signaled();
                let (output, was_demoted, extra_demoted) =
                    on_completed(value, soft_signaled, scoped_demoted);
                let accounting = SliceAccounting::new(is_preempted, was_demoted)
                    .with_extra_demoted(extra_demoted);
                self.account_slice(&report, accounting);
                SliceOutcome::Completed {
                    value: output,
                    soft_signaled,
                    was_demoted,
                }
            }
            Outcome::Suspended(susp) => {
                let accounting = SliceAccounting::new(is_preempted, scoped_demoted)
                    .with_extra_demoted(extra_demoted_on_suspend);
                self.account_slice(&report, accounting);
                let group = H::group_handle(self.session.active_group());
                // Keep the active run guard live until after `push_suspended`
                // publishes `worker_min_vruntime` so `min_vruntime` never sees
                // an unanchored gap.
                self.push_suspended(wrap_suspended(susp, group));
                SliceOutcome::Suspended
            }
        }
    }

    /// Completes timing `slice_start` for `step`, recording any hard-to-soft
    /// fallback metric and latching `poll_driver` when an external monitor
    /// preempted this slice.
    #[inline]
    fn complete_slice<'env, R>(
        &mut self,
        slice_start: SliceStart,
        step: PollOutcome<'env, R>,
    ) -> (Outcome<R, SuspendedTask<'env, R>>, SliceReport)
    where
        R: 'env,
    {
        let (outcome, report) = self.inner.complete_slice(slice_start, step);
        #[cfg(feature = "preempt-hard")]
        if report.fell_back_to_soft() {
            self.worker_metrics.inc_hard_preempt_fallback_count();
        }
        if report.monitor_preempted() {
            self.poll_driver = true;
        }
        (outcome, report)
    }

    #[inline]
    fn account_slice(&mut self, report: &SliceReport, accounting: SliceAccounting) {
        self.inner.account_slice_in_session(
            self.preempt.demoted(),
            &mut self.session,
            report,
            accounting,
        );
    }
}
