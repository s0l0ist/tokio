//! Preemption support for the `multi_thread` worker scheduler.

mod context;
mod run;
mod shared;
cfg_preempt_hard! {
    mod startup;
}

use super::Handle;
use crate::loom::sync::Arc;

pub(super) type SharedPreempt = crate::runtime::preempt::PreemptRuntime<Arc<Handle>>;

pub(super) use self::context::{block_in_place_scope, sync_local_work, ContextPreempt};
cfg_preempt_hard! {
    pub(super) use self::startup::launch_hard;
}
