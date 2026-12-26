//! Preemption support for the `multi_thread` worker scheduler.

mod context;
mod driver;
mod lifo;
mod runner;
mod shared;

pub(in super::super) type SharedPreempt =
    crate::runtime::preempt::PreemptRuntime<crate::loom::sync::Arc<super::Handle>>;

pub(super) use crate::runtime::preempt::{StartupHandshake, StartupToken};
pub(super) use context::{block_in_place_guard, ContextPreempt};
pub(super) use lifo::LifoSlot;
