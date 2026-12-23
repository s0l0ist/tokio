use super::{Context, Core, Handle};

use crate::loom::sync::Arc;
use crate::runtime::task::LocalNotified;
use crate::util::WakerRef;

use std::future::Future;
use std::pin::Pin;
use std::task::Poll::{Pending, Ready};
use std::time::Duration;

pub(super) enum BlockOnStep<O> {
    Continue(Box<Core>),
    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    ContinueInner(Box<Core>),
    #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
    ContinueOuter(Box<Core>),
    #[cfg_attr(
        not(all(tokio_unstable, feature = "preempt", not(loom))),
        allow(dead_code)
    )]
    Done(Box<Core>, Option<O>),
}

/// Strategy trait parameterizing [`Context::block_on_loop`] so standard
/// `block_on` calls ([`PlainBlockOn`]) and preemptive `block_on` calls share a
/// single monomorphized scheduler loop.
pub(super) trait BlockOnDriver<O> {
    fn on_outer_start(&mut self, context: &Context, core: Box<Core>) -> Box<Core>;
    fn can_poll_root(&mut self, context: &Context, core: &Core) -> bool;
    fn poll_root(&mut self, context: &Context, core: Box<Core>) -> (Box<Core>, Option<O>);
    fn before_ready_task(&mut self, context: &Context, core: Box<Core>) -> BlockOnStep<O>;
    fn poll_ready_task(
        &mut self,
        context: &Context,
        task: LocalNotified<Arc<Handle>>,
        core: Box<Core>,
    ) -> Box<Core>;
    fn on_idle(&mut self, context: &Context, core: Box<Core>) -> BlockOnStep<O>;
    fn on_event_interval_end(&mut self, context: &Context, core: Box<Core>) -> Box<Core>;
    fn finish(self, context: &Context, core: Box<Core>, out: Option<O>) -> (Box<Core>, Option<O>);
}

pub(super) struct PlainBlockOn<'ctx, 'w, 'fut, F> {
    pub(super) future: Pin<&'fut mut F>,
    pub(super) waker: &'w WakerRef<'ctx>,
}

impl<F: Future> BlockOnDriver<F::Output> for PlainBlockOn<'_, '_, '_, F> {
    #[inline(always)]
    fn on_outer_start(&mut self, _context: &Context, core: Box<Core>) -> Box<Core> {
        core
    }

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

    #[inline(always)]
    fn before_ready_task(&mut self, _context: &Context, core: Box<Core>) -> BlockOnStep<F::Output> {
        BlockOnStep::Continue(core)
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
    fn on_idle(&mut self, _context: &Context, core: Box<Core>) -> BlockOnStep<F::Output> {
        BlockOnStep::Continue(core)
    }

    #[inline(always)]
    fn on_event_interval_end(&mut self, _context: &Context, core: Box<Core>) -> Box<Core> {
        core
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
