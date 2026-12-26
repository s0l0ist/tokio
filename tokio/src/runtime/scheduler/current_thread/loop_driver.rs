use super::{Context, Core, Handle};

use crate::loom::sync::Arc;
use crate::runtime::task::LocalNotified;
use crate::util::WakerRef;

use std::future::Future;
use std::pin::Pin;
use std::task::Poll::{Pending, Ready};
use std::time::Duration;

pub(super) enum BlockOnIdleAction {
    Park,
    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    RunPreempted {
        poll_driver: bool,
    },
}

/// Strategy trait parameterizing [`Context::block_on_loop`] so standard
/// `block_on` calls ([`PlainBlockOn`]) and preemptive `block_on` calls share a
/// single monomorphized scheduler loop.
pub(super) trait BlockOnDriver<O> {
    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    fn take_driver_poll_request(&mut self) -> bool;
    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    fn clear_driver_poll_request(&mut self);
    fn on_driver_yield(&mut self);
    fn on_outer_start(&mut self, core: &Core);
    fn can_poll_root(&mut self, context: &Context, core: &Core) -> bool;
    fn poll_root(&mut self, context: &Context, core: Box<Core>) -> (Box<Core>, Option<O>);
    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    fn can_poll_ready(&self) -> bool;
    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    fn run_next_preempted(&mut self, context: &Context, core: Box<Core>) -> (Box<Core>, Option<O>);
    fn poll_ready_task(
        &mut self,
        context: &Context,
        task: LocalNotified<Arc<Handle>>,
        core: Box<Core>,
    ) -> Box<Core>;
    fn idle_action(&mut self, just_polled_driver: bool) -> BlockOnIdleAction;
    fn finish(self, context: &Context, core: Box<Core>, out: Option<O>) -> (Box<Core>, Option<O>);
}

pub(super) struct PlainBlockOn<'ctx, 'w, 'fut, F> {
    pub(super) future: Pin<&'fut mut F>,
    pub(super) waker: &'w WakerRef<'ctx>,
}

impl<F: Future> BlockOnDriver<F::Output> for PlainBlockOn<'_, '_, '_, F> {
    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    #[inline(always)]
    fn take_driver_poll_request(&mut self) -> bool {
        false
    }

    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    #[inline(always)]
    fn clear_driver_poll_request(&mut self) {}

    #[inline(always)]
    fn on_driver_yield(&mut self) {}

    #[inline(always)]
    fn on_outer_start(&mut self, _core: &Core) {}

    #[inline(always)]
    fn can_poll_root(&mut self, _context: &Context, _core: &Core) -> bool {
        true
    }

    #[inline(always)]
    fn poll_root(&mut self, context: &Context, core: Box<Core>) -> (Box<Core>, Option<F::Output>) {
        let mut cx = std::task::Context::from_waker(self.waker);
        let (core, res) = context.enter(core, || {
            crate::task::coop::budget(|| self.future.as_mut().poll(&mut cx))
        });
        let out = match res {
            Ready(v) => Some(v),
            Pending => None,
        };
        (core, out)
    }

    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    #[inline(always)]
    fn can_poll_ready(&self) -> bool {
        true
    }

    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    #[inline(always)]
    fn run_next_preempted(
        &mut self,
        _context: &Context,
        _core: Box<Core>,
    ) -> (Box<Core>, Option<F::Output>) {
        unreachable!("PlainBlockOn never schedules preempted tasks")
    }

    #[inline(always)]
    fn poll_ready_task(
        &mut self,
        context: &Context,
        task: LocalNotified<Arc<Handle>>,
        core: Box<Core>,
    ) -> Box<Core> {
        context.run_task(task, core)
    }

    #[inline(always)]
    fn idle_action(&mut self, _just_polled_driver: bool) -> BlockOnIdleAction {
        BlockOnIdleAction::Park
    }

    #[inline(always)]
    fn finish(
        self,
        _context: &Context,
        core: Box<Core>,
        out: Option<F::Output>,
    ) -> (Box<Core>, Option<F::Output>) {
        (core, out)
    }
}

impl Context {
    #[inline(always)]
    pub(super) fn poll_task(
        &self,
        task: LocalNotified<Arc<Handle>>,
        _task_schedule_latency: Option<Duration>,
    ) {
        #[cfg(tokio_unstable)]
        let task_meta = task.task_meta(_task_schedule_latency);

        #[cfg(tokio_unstable)]
        self.handle.task_hooks.poll_start_callback(&task_meta);

        task.run();

        #[cfg(tokio_unstable)]
        self.handle.task_hooks.poll_stop_callback(&task_meta);
    }
}
