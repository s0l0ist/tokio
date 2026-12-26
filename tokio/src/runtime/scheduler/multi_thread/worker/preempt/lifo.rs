use super::super::Notified;

use crate::runtime::context;
use crate::runtime::preempt::HINT_LIFO;

/// Zero-overhead LIFO slot wrapper that mirrors occupancy into the current
/// worker thread's preemption `Slot::hint` word (`HINT_LIFO`).
#[repr(transparent)]
pub(in super::super) struct LifoSlot(Option<Notified>);

impl LifoSlot {
    #[inline]
    pub(in super::super) fn new() -> Self {
        Self(None)
    }

    #[inline]
    pub(in super::super) fn take(&mut self) -> Option<Notified> {
        let task = self.0.take();
        if task.is_some() {
            context::clear_preempt_hint(HINT_LIFO);
        }
        task
    }

    #[inline]
    pub(in super::super) fn replace(&mut self, task: Notified) -> Option<Notified> {
        let prev = self.0.replace(task);
        if prev.is_none() {
            context::set_preempt_hint(HINT_LIFO);
        }
        prev
    }

    #[inline]
    pub(in super::super) fn is_some(&self) -> bool {
        self.0.is_some()
    }

    #[inline]
    pub(super) fn sync_hint(&self) {
        if self.0.is_some() {
            context::set_preempt_hint(HINT_LIFO);
        } else {
            context::clear_preempt_hint(HINT_LIFO);
        }
    }
}
