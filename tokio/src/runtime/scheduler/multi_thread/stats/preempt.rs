use super::Stats;

impl Stats {
    pub(in super::super) fn inc_soft_preempt_count(&mut self) {
        self.batch.inc_soft_preempt_count();
    }

    #[cfg(feature = "preempt-hard")]
    pub(in super::super) fn inc_hard_preempt_count(&mut self) {
        self.batch.inc_hard_preempt_count();
    }
}
