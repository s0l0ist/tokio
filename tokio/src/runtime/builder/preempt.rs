//! Preemptive scheduling configuration for [`super::Builder`] (and zero-sized
//! stubs when preemption is compiled out).

use std::fmt;
#[cfg(feature = "rt-multi-thread")]
use std::io;

#[cfg(feature = "rt-multi-thread")]
use super::ThreadNameFn;
#[cfg(feature = "rt-multi-thread")]
use crate::runtime::{Callback, TimerFlavor};

cfg_preempt! {
    use std::time::Duration;

    use super::Builder;

    pub(crate) struct PreemptConfigSlot(Option<preempt_sched::Config>);

    impl PreemptConfigSlot {
        pub(crate) fn none() -> Self {
            Self(None)
        }

        pub(crate) fn is_some(&self) -> bool {
            self.0.is_some()
        }

        pub(crate) fn take(&mut self) -> Option<preempt_sched::Config> {
            self.0.take()
        }
    }

    pub(super) struct PreemptBuilder {
        slice: Option<Duration>,
        max_threads: Option<usize>,
        cpu_billing: bool,
    }

    impl PreemptBuilder {
        pub(super) fn new() -> Self {
            Self {
                slice: None,
                max_threads: None,
                cpu_billing: false,
            }
        }

        pub(super) fn build_config(
            &self,
            worker_threads: usize,
            timer_flavor: TimerFlavor,
            thread_name: &ThreadNameFn,
            thread_stack_size: Option<usize>,
            after_start: &Option<Callback>,
            before_stop: &Option<Callback>,
        ) -> io::Result<PreemptConfigSlot> {
            let Some(slice) = self.slice else {
                return Ok(PreemptConfigSlot::none());
            };
            if matches!(timer_flavor, TimerFlavor::Alternative) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "preemption does not support the alternative timer flavor",
                ));
            }
            let thread_name = thread_name.clone();
            let mut config = preempt_sched::Config::new(worker_threads)
                .slice(slice)
                .cpu_billing(self.cpu_billing)
                .thread_name_fn(move || thread_name());
            if let Some(max_threads) = self.max_threads {
                config = config.max_threads(max_threads);
            }
            if let Some(stack_size) = thread_stack_size {
                config = config.stack_size(stack_size);
            }
            if let Some(after_start) = after_start.clone() {
                config = config.on_thread_start(move || after_start());
            }
            if let Some(before_stop) = before_stop.clone() {
                config = config.on_thread_stop(move || before_stop());
            }
            config.validate().map_err(io::Error::from)?;
            Ok(PreemptConfigSlot(Some(config)))
        }

        pub(super) fn blocking_pool_sizing(
            max_blocking_threads: usize,
            worker_threads: usize,
            config: &PreemptConfigSlot,
        ) -> (usize, usize) {
            if config.is_some() {
                (max_blocking_threads, 0)
            } else {
                (max_blocking_threads + worker_threads, worker_threads)
            }
        }

        pub(super) fn debug_fields(&self, debug: &mut fmt::DebugStruct<'_, '_>) {
            debug
                .field("preempt_slice", &self.slice)
                .field("preempt_max_threads", &self.max_threads)
                .field("preempt_cpu_billing", &self.cpu_billing);
        }
    }

    impl Builder {
        /// Enables preemptive scheduling on the multi-threaded scheduler with
        /// target preemption quantum `slice`.
        ///
        /// When a worker task runs continuously without yielding for roughly
        /// `slice`, the runtime interrupts the worker so other queued tasks,
        /// timers, and I/O events can make progress.
        ///
        /// This option only applies to the multi-threaded runtime and is
        /// ignored by [`Builder::new_current_thread`]. Other preemption options
        /// ([`preempt_max_threads`] and [`preempt_cpu_billing`]) may be called
        /// either before or after `enable_preempt`.
        ///
        /// **Note**: This is an [unstable API][unstable]. The public API of
        /// this method may break in 1.x releases. See [the documentation on
        /// unstable features][unstable] for details.
        ///
        /// [unstable]: crate#unstable-features
        /// [`preempt_max_threads`]: Builder::preempt_max_threads
        /// [`preempt_cpu_billing`]: Builder::preempt_cpu_billing
        ///
        /// # Panics
        ///
        /// Panics if `slice` is zero.
        #[track_caller]
        pub fn enable_preempt(&mut self, slice: Duration) -> &mut Self {
            assert!(!slice.is_zero(), "preemption slice must be non-zero");
            self.preempt.slice = Some(slice);
            self
        }

        /// Sets the maximum number of OS worker threads that the preemptive
        /// scheduler may keep alive concurrently (active workers plus suspended
        /// and standby threads).
        ///
        /// This method may be called either before or after
        /// [`Builder::enable_preempt`]. It has no effect unless preemption is
        /// enabled. If `max_threads` is less than the configured
        /// [`worker_threads`], [`Builder::build`] returns an
        /// [`io::ErrorKind::InvalidInput`] error.
        ///
        /// **Note**: This is an [unstable API][unstable]. The public API of
        /// this method may break in 1.x releases. See [the documentation on
        /// unstable features][unstable] for details.
        ///
        /// [unstable]: crate#unstable-features
        /// [`worker_threads`]: Builder::worker_threads
        ///
        /// # Panics
        ///
        /// Panics if `max_threads` is `0`.
        #[track_caller]
        pub fn preempt_max_threads(&mut self, max_threads: usize) -> &mut Self {
            assert!(
                max_threads > 0,
                "preempt_max_threads must be greater than zero"
            );
            self.preempt.max_threads = Some(max_threads);
            self
        }

        /// Enables per-slice thread-CPU billing for fair group resource
        /// accounting.
        ///
        /// When enabled, [`FairGroup`] usage and virtual runtime are billed
        /// using thread CPU time instead of wall-clock time.
        ///
        /// This method may be called either before or after
        /// [`Builder::enable_preempt`]. It has no effect unless preemption is
        /// enabled.
        ///
        /// **Default:** `false`.
        ///
        /// **Note**: This is an [unstable API][unstable]. The public API of
        /// this method may break in 1.x releases. See [the documentation on
        /// unstable features][unstable] for details.
        ///
        /// [unstable]: crate#unstable-features
        /// [`FairGroup`]: crate::runtime::FairGroup
        pub fn preempt_cpu_billing(&mut self, enabled: bool) -> &mut Self {
            self.preempt.cpu_billing = enabled;
            self
        }
    }
}

cfg_not_preempt! {
    pub(crate) struct PreemptConfigSlot;

    impl PreemptConfigSlot {
        #[inline]
        pub(crate) fn none() -> Self {
            Self
        }

        #[cfg(feature = "rt-multi-thread")]
        #[inline]
        pub(crate) fn take(&mut self) -> Self {
            Self
        }
    }

    pub(super) struct PreemptBuilder;

    impl PreemptBuilder {
        #[inline]
        pub(super) fn new() -> Self {
            Self
        }

        #[cfg(feature = "rt-multi-thread")]
        #[inline]
        pub(super) fn build_config(
            &self,
            _worker_threads: usize,
            _timer_flavor: TimerFlavor,
            _thread_name: &ThreadNameFn,
            _thread_stack_size: Option<usize>,
            _after_start: &Option<Callback>,
            _before_stop: &Option<Callback>,
        ) -> io::Result<PreemptConfigSlot> {
            Ok(PreemptConfigSlot)
        }

        #[cfg(feature = "rt-multi-thread")]
        #[inline]
        pub(super) fn blocking_pool_sizing(
            max_blocking_threads: usize,
            worker_threads: usize,
            _config: &PreemptConfigSlot,
        ) -> (usize, usize) {
            (max_blocking_threads + worker_threads, worker_threads)
        }

        #[inline]
        pub(super) fn debug_fields(&self, _debug: &mut fmt::DebugStruct<'_, '_>) {}
    }

    const _: () = {
        assert!(size_of::<PreemptBuilder>() == 0);
        assert!(size_of::<PreemptConfigSlot>() == 0);
    };
}
