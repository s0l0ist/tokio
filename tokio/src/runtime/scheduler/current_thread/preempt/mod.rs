//! Preemption support for the `current_thread` scheduler.

mod block_on;
mod shared;

pub(super) use block_on::flush_deferred;
pub(super) use shared::SharedPreempt;
