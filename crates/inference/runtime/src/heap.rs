//! Giving freed heap memory back to the OS.
//!
//! glibc keeps memory that was freed in its malloc arenas, one per thread
//! group, and returns little of it on its own. A worker that loads and unloads
//! models and runs realtime voice sessions on many threads (ONNX Runtime's C++
//! allocations go through the same malloc) therefore grows by hundreds of MiB
//! per voice session although nothing is leaked: measured on the CUDA worker,
//! about 450 MiB per `/v1/realtime` session, never returned, until the OOM
//! killer stops the process. `malloc_trim` hands the free pages of every
//! arena back after the moments that free the most: a model unload and the
//! end of a voice session.

use std::sync::atomic::{AtomicBool, Ordering};

/// Set while a trim runs: another one queued behind it would find nothing.
static TRIMMING: AtomicBool = AtomicBool::new(false);

/// Returns the allocator's free memory to the OS on a blocking thread, and
/// logs how much the process's anonymous memory went down. Skipped while
/// another release is running, and a no-op outside Linux with glibc.
pub fn release_free_heap(reason: &'static str) {
    if TRIMMING.swap(true, Ordering::AcqRel) {
        return;
    }
    let spawned = tokio::runtime::Handle::try_current().map(|handle| {
        handle.spawn_blocking(move || {
            trim(reason);
            TRIMMING.store(false, Ordering::Release);
        })
    });
    if spawned.is_err() {
        // No runtime (a plain test or tool): trim right here.
        trim(reason);
        TRIMMING.store(false, Ordering::Release);
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn trim(reason: &'static str) {
    let before = rss_anon_kib();
    let started = std::time::Instant::now();
    // SAFETY: malloc_trim only walks glibc's own arenas; it takes their locks
    // like any malloc call and is safe to call from any thread at any time.
    let released = unsafe { libc::malloc_trim(0) } != 0;
    let after = rss_anon_kib();
    tracing::info!(
        reason,
        released,
        before_mib = before / 1024,
        after_mib = after / 1024,
        elapsed_ms = started.elapsed().as_millis() as u64,
        "returned free heap memory to the OS"
    );
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn trim(_reason: &'static str) {}

/// The process's resident anonymous memory in KiB (0 when unknown).
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn rss_anon_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find_map(|line| line.strip_prefix("RssAnon:"))
                .and_then(|rest| rest.split_whitespace().next())
                .and_then(|kib| kib.parse().ok())
        })
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_without_a_runtime_returns_and_clears_the_flag() {
        release_free_heap("test");
        assert!(!TRIMMING.load(Ordering::Acquire));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn release_on_a_runtime_clears_the_flag_when_done() {
        release_free_heap("test");
        for _ in 0..200 {
            if !TRIMMING.load(Ordering::Acquire) {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("the release never finished");
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn rss_anon_is_read() {
        assert!(rss_anon_kib() > 0);
    }
}
