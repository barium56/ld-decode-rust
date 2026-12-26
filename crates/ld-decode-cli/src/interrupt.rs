//! Ctrl-C (SIGINT / console Ctrl-C) flag, port of the reference `main.py`
//! `KeyboardInterrupt` cleanup path (Gap 14).
//!
//! The handler only sets an atomic flag (safe in a signal/console handler).
//! The decode loop checks it between fields and returns; the caller then
//! closes the outputs, finalizes the `.tbc.db` capture row and exits 1.

use std::sync::atomic::{AtomicBool, Ordering};

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// True once Ctrl-C has been seen since [`install`].
pub fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::Relaxed)
}

#[cfg(windows)]
mod imp {
    use super::INTERRUPTED;
    use std::sync::atomic::Ordering;

    type HandlerRoutine = unsafe extern "system" fn(u32) -> i32;

    #[link(name = "kernel32")]
    extern "system" {
        fn SetConsoleCtrlHandler(handler: Option<HandlerRoutine>, add: i32) -> i32;
    }

    unsafe extern "system" fn console_handler(ctrl_type: u32) -> i32 {
        // CTRL_C_EVENT = 0, CTRL_BREAK_EVENT = 1. Returning TRUE keeps the
        // process alive so the decode loop can close its outputs cleanly.
        if ctrl_type == 0 || ctrl_type == 1 {
            INTERRUPTED.store(true, Ordering::SeqCst);
            1
        } else {
            0
        }
    }

    pub fn install() {
        INTERRUPTED.store(false, Ordering::SeqCst);
        unsafe {
            SetConsoleCtrlHandler(Some(console_handler), 1);
        }
    }
}

#[cfg(unix)]
mod imp {
    use super::INTERRUPTED;
    use std::sync::atomic::Ordering;

    const SIGINT: i32 = 2;
    type SigHandler = extern "C" fn(i32);

    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
    }

    extern "C" fn handler(_sig: i32) {
        INTERRUPTED.store(true, Ordering::SeqCst);
    }

    pub fn install() {
        INTERRUPTED.store(false, Ordering::SeqCst);
        unsafe {
            signal(SIGINT, handler as *const () as usize);
        }
    }
}

#[cfg(not(any(windows, unix)))]
mod imp {
    pub fn install() {}
}

pub use imp::install;
