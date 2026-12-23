use super::{Context, Frame, TraceMeta};
use std::ptr::NonNull;

#[derive(Clone, Copy, Debug)]
pub(crate) struct SavedTrace {
    active_frame: Option<NonNull<Frame>>,
    #[allow(clippy::type_complexity)]
    trace_leaf_fn: Option<NonNull<dyn FnMut(&TraceMeta)>>,
}

impl SavedTrace {
    pub(crate) const EMPTY: Self = Self {
        active_frame: None,
        trace_leaf_fn: None,
    };
}

impl Context {
    pub(crate) fn is_active(&self) -> bool {
        self.active_frame.get().is_some() || self.trace_leaf_fn.get().is_some()
    }

    pub(crate) fn save_and_reset(&self) -> SavedTrace {
        SavedTrace {
            active_frame: self.active_frame.replace(None),
            trace_leaf_fn: self.trace_leaf_fn.replace(None),
        }
    }

    pub(crate) fn restore(&self, saved: SavedTrace) {
        self.active_frame.set(saved.active_frame);
        self.trace_leaf_fn.set(saved.trace_leaf_fn);
    }
}
