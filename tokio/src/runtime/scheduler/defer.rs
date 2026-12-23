use std::cell::RefCell;
use std::task::Waker;

pub(crate) struct Defer {
    deferred: RefCell<Vec<Waker>>,
}

impl Defer {
    pub(crate) fn new() -> Defer {
        Defer {
            deferred: RefCell::default(),
        }
    }

    pub(crate) fn defer(&self, waker: &Waker) {
        let mut deferred = self.deferred.borrow_mut();

        // If the same task adds itself a bunch of times, then only add it once.
        if let Some(last) = deferred.last() {
            if last.will_wake(waker) {
                return;
            }
        }

        deferred.push(waker.clone());
        #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
        if deferred.len() == 1 {
            crate::runtime::context::set_preempt_hint(crate::runtime::preempt::HINT_DEFERRED);
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.deferred.borrow().is_empty()
    }

    pub(crate) fn wake(&self) {
        while let Some(waker) = {
            let mut deferred = self.deferred.borrow_mut();
            let waker = deferred.pop();
            #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
            if waker.is_some() && deferred.is_empty() {
                crate::runtime::context::clear_preempt_hint(
                    crate::runtime::preempt::HINT_DEFERRED,
                );
            }
            waker
        } {
            waker.wake();
        }
    }

    #[cfg(all(tokio_unstable, feature = "taskdump"))]
    pub(crate) fn take_deferred(&self) -> Vec<Waker> {
        let mut deferred = self.deferred.borrow_mut();
        let wakers = std::mem::take(&mut *deferred);
        #[cfg(all(tokio_unstable, feature = "preempt", not(loom)))]
        if !wakers.is_empty() {
            crate::runtime::context::clear_preempt_hint(crate::runtime::preempt::HINT_DEFERRED);
        }
        wakers
    }
}
