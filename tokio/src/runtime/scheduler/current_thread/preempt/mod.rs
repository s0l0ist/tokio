//! Preemption support for the `current_thread` scheduler.

mod block_on;
mod shared;

pub(super) type SharedPreempt =
    crate::runtime::preempt::PreemptRuntime<crate::loom::sync::Arc<super::Handle>>;

pub(super) use block_on::flush_deferred;
#[cfg(feature = "preempt-fair")]
pub(super) use shared::try_schedule_sticky;
pub(super) use shared::yield_now;
