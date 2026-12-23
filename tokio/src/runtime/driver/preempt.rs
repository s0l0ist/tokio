use super::Handle;

impl Handle {
    pub(crate) fn is_io_or_time_enabled(&self) -> bool {
        let enabled = false;
        #[cfg(feature = "time")]
        let enabled = enabled || self.time.is_some();
        #[cfg(any(
            feature = "net",
            all(unix, feature = "process"),
            all(unix, feature = "signal"),
            all(
                tokio_unstable,
                feature = "io-uring",
                feature = "rt",
                feature = "fs",
                target_os = "linux"
            )
        ))]
        let enabled = enabled || self.io.as_ref().is_some();
        enabled
    }
}
