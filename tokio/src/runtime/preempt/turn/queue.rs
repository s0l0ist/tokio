//! Suspended and demoted queue operations, turn selection, draining, and core
//! handoff on [`PreemptTurn`].

use super::{LocalDemoted, PreemptTurn, PreemptedChoice, Resumed, SuspendedEntryGroup};
use crate::runtime::preempt::demoted::DemotedStore;
use crate::runtime::preempt::host::PreemptHost;
use crate::runtime::preempt::{PreemptWorker, TurnChoice};
use crate::runtime::task::Notified;

use std::ops::ControlFlow;

impl<'rt, 'pw, 'slot, E: SuspendedEntryGroup, H: PreemptHost>
    PreemptTurn<'rt, 'pw, 'slot, E, H>
{
    #[inline]
    fn sync_metrics(&self) {
        #[cfg(feature = "preempt-hard")]
        self.worker_metrics
            .set_suspended_queue_depth(self.inner.queue().len());
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    fn sync_suspended(&self) {
        self.sync_metrics();
        self.inner
            .sync_suspended_vruntime_in(self.preempt.demoted(), self.worker_index, |entry| {
                entry.group().and_then(H::group_of)
            });
    }

    pub(super) fn push_suspended(&mut self, entry: E) {
        self.inner
            .push_suspended_in(entry, self.preempt.demoted(), self.worker_index, |e| {
                e.group().and_then(H::group_of)
            });
        self.sync_metrics();
    }

    fn pop_demoted(&mut self) -> Option<Notified<H>> {
        if !self.preempt.has_demoted() {
            return None;
        }
        self.release_session();
        H::pop_demoted(
            self.preempt.demoted(),
            &mut self.session,
            self.inner.clock_mut(),
            self.worker_index,
        )
    }

    fn pop_suspended_for_drain(&mut self, sync_shared: bool) -> Option<E> {
        if sync_shared {
            let entry = self.inner.pop_suspended_for_drain_in(
                self.preempt.demoted(),
                self.worker_index,
                |e| e.group().and_then(H::group_of),
            )?;
            self.sync_metrics();
            Some(entry)
        } else {
            self.inner.pop_suspended_for_drain()
        }
    }

    pub(crate) fn pop_suspended_for_resume(&mut self) -> Option<Resumed<E>> {
        self.release_session();
        let (entry, guard) = self.inner.pop_suspended_for_resume_in(
            self.preempt.demoted(),
            self.worker_index,
            |e| e.group().and_then(H::group_of),
        )?;
        self.sync_metrics();
        self.session.adopt(guard, self.inner.clock_mut());
        Some(Resumed(entry))
    }

    /// Selects and pops the next preempted work item (hard-suspended entry,
    /// shared demoted task, or scheduler-local demoted item), updating the
    /// alternation and demotion-controller bookkeeping atomically.
    pub(crate) fn next_preempted<L: LocalDemoted>(
        &mut self,
        local: &mut L,
    ) -> PreemptedChoice<E, H, L::Item> {
        let has_demoted = local.is_demoted() || self.has_demoted();
        match self.inner.next_preempted(has_demoted) {
            TurnChoice::ResumeSuspended => self
                .pop_suspended_for_resume()
                .map_or(PreemptedChoice::None, PreemptedChoice::Suspended),
            TurnChoice::PollDemoted => {
                if local.is_demoted() && (!local.prefer_shared() || !self.has_demoted()) {
                    if let Some(item) = local.try_take() {
                        self.inner.note_demoted_chosen();
                        return PreemptedChoice::Local(item);
                    }
                }
                if let Some(task) = self.pop_demoted() {
                    self.inner.note_demoted_chosen();
                    return PreemptedChoice::Demoted(task);
                }
                if local.is_demoted() {
                    if let Some(item) = local.try_take() {
                        self.inner.note_demoted_chosen();
                        return PreemptedChoice::Local(item);
                    }
                }
                self.pop_suspended_for_resume()
                    .map_or(PreemptedChoice::None, PreemptedChoice::Suspended)
            }
            TurnChoice::Ready | TurnChoice::Idle => PreemptedChoice::None,
        }
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(crate) fn on_core_handoff(&mut self) {
        self.release_session();
        self.inner.clock_mut().invalidate();
        self.sync_suspended();
    }

    /// Drains queued hard-suspended entries in FIFO order, releasing any active
    /// session first and passing the worker + each entry to `on_entry`.
    ///
    /// Shared per-worker metrics and `vruntime` are updated only when
    /// `sync_shared` is `true` (avoiding races after a lost `Core` handoff).
    pub(crate) fn drain_with<B>(
        &mut self,
        sync_shared: bool,
        mut on_entry: impl FnMut(&mut PreemptWorker<'pw, 'slot>, E) -> ControlFlow<B>,
    ) -> ControlFlow<B> {
        self.release_session();
        while let Some(entry) = self.pop_suspended_for_drain(sync_shared) {
            on_entry(self.inner.worker_mut(), entry)?;
        }
        ControlFlow::Continue(())
    }
}
