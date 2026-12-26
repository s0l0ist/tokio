//! Per-worker preemption turn adapter bridging [`WorkerTurn`] and
//! [`RunSession`] into `current_thread` and `multi_thread`.

mod queue;
mod slice;

use super::demoted::DemotedStore;
use super::host::{PreemptHost, PreemptRuntime};
use super::{RunSession, WorkerTurn};
use crate::runtime::task::fair::GroupHandle;
use crate::runtime::task::{Notified, Schedule};
use crate::runtime::WorkerMetrics;

/// Extracts optional fair-scheduling group metadata from a worker's
/// hard-suspended entry type.
pub(in crate::runtime) trait SuspendedEntryGroup {
    fn group(&self) -> Option<&GroupHandle>;
}

/// Optional scheduler-local demoted item participating alongside the shared
/// demoted queue (used by `current_thread`'s root future; [`NoLocalDemoted`]
/// compiles to zero overhead for `multi_thread`).
pub(in crate::runtime) trait LocalDemoted {
    type Item;

    fn is_demoted(&self) -> bool;
    fn prefer_shared(&self) -> bool;
    fn try_take(&mut self) -> Option<Self::Item>;
}

/// Zero-sized [`LocalDemoted`] implementation for schedulers without a local
/// demoted future (`multi_thread`).
#[cfg(feature = "rt-multi-thread")]
pub(crate) struct NoLocalDemoted;

#[cfg(feature = "rt-multi-thread")]
impl LocalDemoted for NoLocalDemoted {
    type Item = std::convert::Infallible;

    #[inline(always)]
    fn is_demoted(&self) -> bool {
        false
    }

    #[inline(always)]
    fn prefer_shared(&self) -> bool {
        false
    }

    #[inline(always)]
    fn try_take(&mut self) -> Option<Self::Item> {
        None
    }
}

/// Result of executing one preemptible poll or resume slice.
pub(crate) enum SliceOutcome<R> {
    Completed {
        value: R,
        soft_signaled: bool,
        #[cfg_attr(not(feature = "rt-multi-thread"), allow(dead_code))]
        was_demoted: bool,
    },
    Suspended,
}

/// Binary split helper for [`Resumed::split`].
pub(crate) enum Either<L, R> {
    Left(L),
    Right(R),
}

/// Linear token proving that [`PreemptTurn`] has released its prior session and
/// adopted the popped entry's `RunGuard` for resumption.
pub(crate) struct Resumed<T>(T);

impl<T> Resumed<T> {
    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(crate) fn map<U>(self, f: impl FnOnce(T) -> U) -> Resumed<U> {
        Resumed(f(self.0))
    }

    #[inline]
    pub(crate) fn split<L, R>(
        self,
        f: impl FnOnce(T) -> Either<L, R>,
    ) -> Either<Resumed<L>, Resumed<R>> {
        match f(self.0) {
            Either::Left(l) => Either::Left(Resumed(l)),
            Either::Right(r) => Either::Right(Resumed(r)),
        }
    }
}

/// Next preempted work item selected by [`PreemptTurn::next_preempted`].
pub(in crate::runtime) enum PreemptedChoice<E, S: Schedule, L> {
    Suspended(Resumed<E>),
    Demoted(Notified<S>),
    Local(L),
    None,
}

/// Per-worker Tokio turn adapter pairing [`WorkerTurn`], its sticky
/// [`RunSession`], and the owning worker's preemption/metrics context.
pub(in crate::runtime) struct PreemptTurn<'rt, 'pw, 'slot, E, H: PreemptHost> {
    inner: WorkerTurn<'pw, 'slot, E>,
    session: RunSession<'rt, <H as DemotedStore>::Queue>,
    preempt: &'rt PreemptRuntime<H>,
    #[cfg(feature = "preempt-hard")]
    worker_metrics: &'rt WorkerMetrics,
    worker_index: usize,
    poll_driver: bool,
}

impl<E, H: PreemptHost> Drop for PreemptTurn<'_, '_, '_, E, H> {
    fn drop(&mut self) {
        self.session.release(self.inner.clock_mut());
    }
}

impl<'rt, 'pw, 'slot, E: SuspendedEntryGroup, H: PreemptHost>
    PreemptTurn<'rt, 'pw, 'slot, E, H>
{
    pub(crate) fn new(
        turn: WorkerTurn<'pw, 'slot, E>,
        preempt: &'rt PreemptRuntime<H>,
        worker_metrics: &'rt WorkerMetrics,
        worker_index: usize,
    ) -> Self {
        #[cfg(not(feature = "preempt-hard"))]
        let _ = worker_metrics;
        let session = RunSession::new(preempt.demoted(), worker_index);
        Self {
            inner: turn,
            session,
            preempt,
            #[cfg(feature = "preempt-hard")]
            worker_metrics,
            worker_index,
            poll_driver: false,
        }
    }

    #[inline]
    pub(crate) fn take_driver_poll_request(&mut self) -> bool {
        std::mem::replace(&mut self.poll_driver, false)
    }

    #[inline]
    pub(crate) fn clear_driver_poll_request(&mut self) {
        self.poll_driver = false;
    }

    #[inline]
    pub(crate) fn has_demoted(&self) -> bool {
        self.preempt.has_demoted()
    }

    #[inline]
    pub(crate) fn has_preempted<L: LocalDemoted>(&self, local: &L) -> bool {
        !self.inner.queue().is_empty() || self.has_demoted() || local.is_demoted()
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(crate) fn has_suspended(&self) -> bool {
        !self.inner.queue().is_empty()
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(crate) fn suspended_at_cap(&self) -> bool {
        self.inner.queue().at_cap()
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(crate) fn gate_is_signaled(&self) -> bool {
        self.inner.worker().gate_is_signaled()
    }

    #[inline]
    pub(crate) fn release_session(&mut self) {
        self.session.release(self.inner.clock_mut());
    }

    #[inline]
    pub(crate) fn on_untracked_gap(&mut self) {
        self.session.on_untracked_gap(self.inner.clock_mut());
    }

    #[inline]
    pub(crate) fn on_idle(&mut self) {
        self.release_session();
        self.inner.on_idle();
    }

    #[inline]
    pub(crate) fn can_poll_ready<L: LocalDemoted>(&self, local: &L) -> bool {
        self.inner.can_poll_ready(
            self.preempt.demoted().last_preempt_duration(),
            self.preempt.demoted_len() + usize::from(local.is_demoted()),
        )
    }

    #[cfg(feature = "rt-multi-thread")]
    #[inline]
    pub(crate) fn should_run_preempted<L: LocalDemoted>(&self, local: &L) -> bool {
        self.inner.should_run_preempted(
            self.preempt.demoted().last_preempt_duration(),
            self.preempt.demoted_len() + usize::from(local.is_demoted()),
        )
    }
}
