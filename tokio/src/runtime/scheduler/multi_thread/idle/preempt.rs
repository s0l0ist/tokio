use super::{Idle, State};
use std::sync::atomic::Ordering;

impl Idle {
    pub(in super::super) fn num_unparked(&self) -> usize {
        State::load(&self.state, Ordering::Relaxed).num_unparked()
    }

    /// Returns `true` if another worker is parked or searching for work.
    pub(in super::super) fn has_available_sibling(&self, self_is_searching: bool) -> bool {
        let state = State::load(&self.state, Ordering::Relaxed);
        state.num_unparked() < self.num_workers
            || state.num_searching() > usize::from(self_is_searching)
    }
}
