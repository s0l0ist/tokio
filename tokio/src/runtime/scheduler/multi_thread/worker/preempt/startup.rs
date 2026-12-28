//! Synchronous initial worker startup handshake propagating hard-preemption
//! setup errors back to `Builder::build`.

use super::super::{run, Launch, Worker};

use crate::loom::sync::Arc;
use crate::runtime::{self, blocking};
use crate::util::trace::SpawnMeta;

use std::cell::RefCell;
use std::io;
use std::sync::mpsc;

thread_local! {
    static STARTUP_TOKEN: RefCell<Option<StartupToken>> = const { RefCell::new(None) };
}

/// Per-worker startup notification handle passed via thread-local into
/// `run_preempt`. Dropping an unnotified token during normal exit notifies
/// readiness so early exits never hang [`StartupHandshake::wait`], whereas
/// unwinding drops the sender without sending so `wait` detects the crash.
pub(super) struct StartupToken(Option<mpsc::Sender<io::Result<()>>>);

impl StartupToken {
    pub(super) fn take_current() -> Option<Self> {
        STARTUP_TOKEN
            .try_with(|cell| cell.borrow_mut().take())
            .ok()
            .flatten()
    }

    pub(super) fn notify_ready(mut self) {
        if let Some(tx) = self.0.take() {
            let _ = tx.send(Ok(()));
        }
    }

    pub(super) fn notify_err(mut self, err: io::Error) {
        if let Some(tx) = self.0.take() {
            let _ = tx.send(Err(err));
        }
    }
}

impl Drop for StartupToken {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(Ok(()));
            }
        }
    }
}

struct StartupHandshake {
    tx: mpsc::Sender<io::Result<()>>,
    rx: mpsc::Receiver<io::Result<()>>,
    spawned: usize,
}

impl StartupHandshake {
    fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        Self { tx, rx, spawned: 0 }
    }

    fn token(&self) -> StartupToken {
        StartupToken(Some(self.tx.clone()))
    }

    fn record_spawned(&mut self) {
        self.spawned += 1;
    }

    fn abort(self) {
        drop(self.tx);
        for _ in 0..self.spawned {
            if self.rx.recv().is_err() {
                break;
            }
        }
    }

    fn wait(self) -> io::Result<()> {
        drop(self.tx);
        let mut first_err: Option<io::Error> = None;
        for _ in 0..self.spawned {
            match self.rx.recv() {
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
                }
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

fn run_with_startup(worker: Arc<Worker>, token: StartupToken) {
    struct ClearToken;
    impl Drop for ClearToken {
        fn drop(&mut self) {
            let _ = STARTUP_TOKEN.try_with(|cell| {
                let _ = cell.borrow_mut().take();
            });
        }
    }

    let _ = STARTUP_TOKEN.try_with(|cell| {
        *cell.borrow_mut() = Some(token);
    });
    let _clear = ClearToken;
    run(worker);
}

fn shutdown_cores(launch: Launch) {
    for worker in launch.0 {
        if let Some(mut core) = worker.core.take() {
            core.pre_shutdown(&worker);
            worker.handle.shutdown_core(core);
        }
    }
}

pub(in super::super) fn launch_hard(launch: Launch) -> io::Result<()> {
    let rt = runtime::Handle::current();
    let mut startup = StartupHandshake::new();

    for worker in &launch.0 {
        let worker_to_run = worker.clone();
        let token = startup.token();
        let job = move || run_with_startup(worker_to_run, token);
        let fn_size = size_of_val(&job);
        let (_, result) = rt.inner.blocking_spawner().spawn_blocking_inner(
            job,
            blocking::Mandatory::NonMandatory,
            SpawnMeta::new_unnamed(fn_size),
            &rt,
        );

        if let Err(error) = result {
            startup.abort();
            shutdown_cores(launch);
            return Err(io::Error::from(error));
        }

        startup.record_spawned();
    }

    if let Err(err) = startup.wait() {
        if let Some(worker) = launch.0.first() {
            worker.handle.close();
        }
        shutdown_cores(launch);
        return Err(err);
    }

    Ok(())
}
