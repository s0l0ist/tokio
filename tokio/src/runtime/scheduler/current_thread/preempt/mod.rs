//! Preemption support for the `current_thread` scheduler.

mod block_on;
mod driver;
mod root;
mod shared;

pub(super) type SharedPreempt =
    crate::runtime::preempt::PreemptRuntime<crate::loom::sync::Arc<super::Handle>>;

pub(super) use root::flush_deferred;
pub(super) use shared::{try_schedule_sticky, yield_now};
