//! Synchronous worker startup handshake propagating initial hard-preemption
//! setup errors back to `Builder::build`.

use std::io;

cfg_preempt_hard! {
    use std::sync::mpsc;

    struct HandshakeInner {
        tx: mpsc::Sender<io::Result<()>>,
        rx: mpsc::Receiver<io::Result<()>>,
        spawned: usize,
    }

    /// Coordinates initial hard-preemption worker setup between `Launch::launch`
    /// and spawned worker threads by passing [`StartupToken`] explicitly.
    pub(crate) struct StartupHandshake(Option<HandshakeInner>);

    /// Explicit per-worker startup notification handle passed into worker
    /// threads. Dropping an unnotified token during normal exit notifies
    /// readiness so early exits never hang [`StartupHandshake::wait`], whereas
    /// unwinding drops the sender without sending so `wait` detects the crash.
    pub(crate) struct StartupToken(Option<mpsc::Sender<io::Result<()>>>);

    impl StartupHandshake {
        pub(crate) fn new(enabled: bool) -> Self {
            if enabled {
                let (tx, rx) = mpsc::channel();
                Self(Some(HandshakeInner { tx, rx, spawned: 0 }))
            } else {
                Self(None)
            }
        }

        pub(crate) fn token(&self) -> StartupToken {
            StartupToken(self.0.as_ref().map(|inner| inner.tx.clone()))
        }

        pub(crate) fn record_spawned(&mut self) {
            if let Some(inner) = self.0.as_mut() {
                inner.spawned += 1;
            }
        }

        pub(crate) fn abort(self) {
            let Some(inner) = self.0 else {
                return;
            };
            drop(inner.tx);
            for _ in 0..inner.spawned {
                if inner.rx.recv().is_err() {
                    break;
                }
            }
        }

        pub(crate) fn wait(self) -> io::Result<()> {
            let Some(inner) = self.0 else {
                return Ok(());
            };
            drop(inner.tx);
            let mut first_err: Option<io::Error> = None;
            for _ in 0..inner.spawned {
                match inner.rx.recv() {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => {
                        first_err.get_or_insert(err);
                    }
                    Err(_) => {
                        first_err.get_or_insert_with(|| {
                            io::Error::other(
                                "worker thread terminated unexpectedly during preemption startup",
                            )
                        });
                        break;
                    }
                }
            }
            match first_err {
                Some(err) => Err(err),
                None => Ok(()),
            }
        }
    }

    impl StartupToken {
        #[inline]
        pub(crate) const fn none() -> Self {
            Self(None)
        }

        #[inline]
        pub(crate) const fn is_initial(&self) -> bool {
            self.0.is_some()
        }

        #[inline]
        pub(crate) fn notify_ready(mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(Ok(()));
            }
        }

        #[inline]
        pub(crate) fn notify_err(mut self, err: io::Error) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(Err(err));
            }
        }
    }

    impl Drop for StartupToken {
        fn drop(&mut self) {
            if let Some(tx) = self.0.take() {
                if !std::thread::panicking() {
                    let _ = tx.send(Ok(()));
                }
            }
        }
    }
}

cfg_not_preempt_hard! {
    /// Zero-sized no-op startup handshake when `preempt-hard` is disabled.
    pub(crate) struct StartupHandshake;

    /// Zero-sized no-op startup token when `preempt-hard` is disabled.
    pub(crate) struct StartupToken;

    impl StartupHandshake {
        #[inline(always)]
        pub(crate) const fn new(_enabled: bool) -> Self {
            Self
        }

        #[inline(always)]
        pub(crate) const fn token(&self) -> StartupToken {
            StartupToken
        }

        #[inline(always)]
        pub(crate) fn record_spawned(&mut self) {}

        #[inline(always)]
        pub(crate) fn abort(self) {}

        #[inline(always)]
        pub(crate) fn wait(self) -> io::Result<()> {
            Ok(())
        }
    }

    impl StartupToken {
        #[inline(always)]
        pub(crate) const fn none() -> Self {
            Self
        }

        #[inline(always)]
        pub(crate) const fn is_initial(&self) -> bool {
            false
        }

        #[inline(always)]
        pub(crate) fn notify_ready(self) {}

        #[inline(always)]
        pub(crate) fn notify_err(self, _err: io::Error) {}
    }
}
