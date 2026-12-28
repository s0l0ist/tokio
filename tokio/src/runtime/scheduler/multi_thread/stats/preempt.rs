use super::Stats;
use crate::runtime::preempt::PreemptSliceMetrics;

impl PreemptSliceMetrics for Stats {
    #[inline]
    fn inc_soft_preempt_count(&mut self) {
        self.batch.inc_soft_preempt_count();
    }

    #[cfg(feature = "preempt-hard")]
    #[inline]
    fn inc_hard_preempt_count(&mut self) {
        self.batch.inc_hard_preempt_count();
    }
}
