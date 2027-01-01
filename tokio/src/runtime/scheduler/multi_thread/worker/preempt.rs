//! Experimental preemptive worker bridge for Tokio's multi-threaded scheduler.
//!
//! Enabled solely via `--cfg tokio_unstable --features preempt`. When disabled,
//! the sibling `preempt_mock` module provides zero-sized no-op stubs.

mod executor;
mod fair_group;
mod pool;
mod stats;
mod worker_state;

pub use fair_group::FairGroup;
pub(crate) use pool::PreemptPool;
pub use stats::PreemptStats;

use std::io;

use preempt_sched::{Config, PollGuard, RuntimeHooks, Scheduler, TaskSlot, Weight};

use self::executor::PreemptWorker;
use super::{Handle, Notified, Worker};
use crate::loom::sync::Arc;
use crate::runtime::task::PreemptTaskMeta;
use crate::task::coop;

pub(crate) type PreemptTaskSlot = TaskSlot<Notified>;

struct TokioHooks(Arc<Handle>);

impl RuntimeHooks for TokioHooks {
    fn wake_one(&self) {
        self.0.notify_parked_remote();
    }

    fn external_ready_len(&self) -> usize {
        let local_queued: usize = self.0.shared.remotes.iter().map(|r| r.steal.len()).sum();
        self.0.shared.inject.len().saturating_add(local_queued)
    }

    fn urgent_demand(&self) -> usize {
        if self.0.shared.trace_status.trace_requested() {
            // Preempt busy workers promptly so all logical workers reach the
            // taskdump barrier before its timeout.
            self.0.shared.remotes.len()
        } else {
            0
        }
    }

    fn driver_check_needed(&self) -> bool {
        self.0.driver.has_driver() && self.0.shared.idle.is_all_unparked()
    }
}

/// Optional [`Scheduler<Notified>`] slot embedded directly in multi-threaded
/// `Shared`.
///
/// Encapsulating the `Option` here lets `preempt_mock::PreemptSlot` be a true
/// zero-sized type when preemption is compiled out.
pub(crate) struct PreemptSlot(Option<Arc<Scheduler<Notified>>>);

impl PreemptSlot {
    pub(super) fn new(config: Option<Config>) -> Self {
        Self(config.map(|cfg| {
            Scheduler::new(cfg).expect("PreemptConfig was validated before runtime creation")
        }))
    }

    pub(super) fn is_enabled(&self) -> bool {
        self.0.is_some()
    }

    pub(super) fn launch(
        &self,
        workers: Vec<Arc<Worker>>,
        handle: &Arc<Handle>,
    ) -> io::Result<PreemptPool> {
        let Some(sched) = self.0.as_ref() else {
            return Ok(PreemptPool::none());
        };
        let preempt_workers = workers
            .into_iter()
            .map(|worker| {
                let core = worker.core.take();
                PreemptWorker::new(worker, core, sched.register_worker())
            })
            .collect();
        let pool = sched
            .launch(preempt_workers, TokioHooks(Arc::clone(handle)))
            .map_err(io::Error::from)?;
        Ok(PreemptPool::running(pool, Arc::clone(handle)))
    }

    pub(super) fn try_schedule(&self, handle: &Handle, task: Notified) -> Result<(), Notified> {
        let Some(sched) = self.0.as_ref() else {
            return Err(task);
        };
        sched
            .route(
                task,
                |notified| notified.preempt_meta().slot(),
                handle.shared.idle.is_all_parked(),
            )
            .map(|()| {
                handle.notify_parked_remote();
            })
    }

    pub(super) fn close_fair(&self) {
        if let Some(sched) = self.0.as_ref() {
            sched.close();
        }
    }

    pub(super) fn drain_fair(&self) {
        if let Some(sched) = self.0.as_ref() {
            sched.drain();
        }
    }

    pub(super) fn has_fair_work(&self) -> bool {
        self.0.as_ref().is_some_and(|sched| sched.has_work())
    }

    pub(super) fn fair_queue_depth(&self) -> usize {
        self.0.as_ref().map_or(0, |sched| sched.queue_depth())
    }

    pub(super) fn enter_poll(&self, meta: &PreemptTaskMeta) -> Option<PollGuard> {
        self.0.as_ref().map(|sched| sched.enter_poll(meta.slot()))
    }

    pub(super) fn record_driver_turn(&self) {
        if let Some(sched) = self.0.as_ref() {
            sched.record_driver_turn();
        }
    }

    pub(crate) fn new_task_meta(&self) -> PreemptTaskMeta {
        match self.0.as_ref() {
            Some(sched) => PreemptTaskMeta::from_slot(sched.new_task_slot()),
            None => PreemptTaskMeta::new(),
        }
    }

    pub(crate) fn record_poll_end(&self, meta: &PreemptTaskMeta) {
        if let Some(sched) = self.0.as_ref() {
            sched.on_poll_pending(meta.slot());
        }
    }

    pub(crate) fn stats(&self) -> Option<PreemptStats> {
        self.0
            .as_ref()
            .and_then(|sched| sched.stats())
            .map(PreemptStats::from_raw)
    }

    #[track_caller]
    pub(crate) fn create_group(&self, handle: Arc<Handle>, weight: u32) -> Option<FairGroup> {
        self.0.as_ref().map(|sched| {
            let weight = Weight::try_from(weight).unwrap_or_else(|err| panic!("{err}"));
            FairGroup::new(handle, sched.group(weight))
        })
    }

    cfg_taskdump! {
        pub(super) fn drain_fair_ready(&self, out: &mut Vec<Notified>) {
            if let Some(sched) = self.0.as_ref() {
                sched.drain_ready(out);
            }
        }
    }
}

pub(crate) fn current_worker_index() -> Option<usize> {
    ::preempt::current_worker_index()
}

pub(super) fn is_active_worker() -> bool {
    ::preempt::current_worker_index().is_some()
}

/// Runs `f` via `preempt::block_in_place` while clearing the current task's
/// cooperative budget and entered-runtime state (matching vanilla Tokio's
/// `block_in_place` semantics so nested `Handle::block_on` works).
#[track_caller]
pub(super) fn block_in_place<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    use crate::runtime::context::EnterRuntime;

    match crate::runtime::context::current_enter_context() {
        EnterRuntime::Entered {
            allow_block_in_place: false,
        } => {
            panic!(
                "cannot call `block_in_place` from a `current_thread` runtime or from within a `LocalSet`"
            );
        }
        EnterRuntime::NotEntered => return f(),
        EnterRuntime::Entered {
            allow_block_in_place: true,
        } => {}
    }

    struct CoopGuard(coop::Budget);
    impl Drop for CoopGuard {
        fn drop(&mut self) {
            coop::set(self.0);
        }
    }

    let _coop = CoopGuard(coop::stop());
    ::preempt::block_in_place(|| crate::runtime::context::exit_runtime(f))
}
