//! Per-task preemptive scheduling metadata (and zero-sized stubs when
//! preemption is compiled out).

cfg_preempt! {
    use crate::runtime::scheduler::multi_thread::PreemptTaskSlot;

    /// Per-task preemptive scheduling metadata stored in `Trailer`.
    pub(crate) struct PreemptTaskMeta {
        slot: PreemptTaskSlot,
    }

    impl PreemptTaskMeta {
        #[inline]
        pub(crate) const fn new() -> Self {
            Self {
                slot: PreemptTaskSlot::new(),
            }
        }

        #[inline]
        pub(crate) const fn from_slot(slot: PreemptTaskSlot) -> Self {
            Self { slot }
        }

        #[inline]
        pub(crate) const fn slot(&self) -> &PreemptTaskSlot {
            &self.slot
        }
    }

    const _: () = {
        assert!(size_of::<PreemptTaskMeta>() == 16);
    };
}

cfg_not_preempt! {
    /// Zero-sized placeholder for per-task preemptive scheduling metadata when
    /// preemption is compiled out.
    pub(crate) struct PreemptTaskMeta;

    impl PreemptTaskMeta {
        #[inline]
        pub(crate) const fn new() -> Self {
            Self
        }
    }

    const _: () = {
        assert!(size_of::<PreemptTaskMeta>() == 0);
    };
}
