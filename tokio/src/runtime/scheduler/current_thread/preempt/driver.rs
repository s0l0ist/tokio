use super::block_on::PreemptBlockOn;
use super::super::loop_driver::{BlockOnDriver, BlockOnIdleAction};
use super::super::{Context, Core, Handle};

use crate::loom::sync::Arc;
use crate::runtime::context;
use crate::runtime::task::LocalNotified;
use crate::util::WakerRef;

use std::future::Future;
use std::pin::Pin;

impl<'w, 'fut: 'w, F: Future> BlockOnDriver<F::Output> for PreemptBlockOn<'_, 'w, 'fut, '_, '_, F> {
    fn take_driver_poll_request(&mut self) -> bool {
        self.turn.take_driver_poll_request()
    }

    fn clear_driver_poll_request(&mut self) {
        self.turn.clear_driver_poll_request();
    }

    fn on_driver_yield(&mut self) {
        if self.handle().driver.is_io_or_time_enabled() {
            self.turn.on_untracked_gap();
        }
    }

    fn on_outer_start(&mut self, core: &Core) {
        if !self.has_spawned_tasks(core) {
            self.root.clear_prefer_spawned();
        }
    }

    fn can_poll_root(&mut self, _context: &Context, core: &Core) -> bool {
        self.root.can_poll_ready(self.has_spawned_tasks(core)) && self.can_poll_ready()
    }

    fn poll_root(&mut self, _context: &Context, core: Box<Core>) -> (Box<Core>, Option<F::Output>) {
        self.poll_ready_root(core)
    }

    fn can_poll_ready(&self) -> bool {
        PreemptBlockOn::can_poll_ready(self)
    }

    fn run_next_preempted(
        &mut self,
        _context: &Context,
        core: Box<Core>,
    ) -> (Box<Core>, Option<F::Output>) {
        PreemptBlockOn::run_next_preempted(self, core)
    }

    fn poll_ready_task(
        &mut self,
        _context: &Context,
        task: LocalNotified<Arc<Handle>>,
        core: Box<Core>,
    ) -> Box<Core> {
        self.root.clear_prefer_spawned();
        self.poll_task(task, core, false)
    }

    fn idle_action(&mut self, just_polled_driver: bool) -> BlockOnIdleAction {
        self.root.clear_prefer_spawned();
        if self.turn.has_preempted(&self.root) {
            return BlockOnIdleAction::RunPreempted {
                poll_driver: !just_polled_driver,
            };
        }

        self.turn.on_idle();
        BlockOnIdleAction::Park
    }

    fn finish(
        mut self,
        context: &Context,
        mut core: Box<Core>,
        out: Option<F::Output>,
    ) -> (Box<Core>, Option<F::Output>) {
        self.turn.release_session();
        core = self.drain_with_core(core, out.is_none());
        let (mut core, ()) = context.enter(core, || context.defer.wake());
        let out = if core.unhandled_panic { None } else { out };
        core.submit_metrics(self.handle());
        (core, out)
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
