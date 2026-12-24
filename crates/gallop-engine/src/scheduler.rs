//! Dedicated single-owner GPU Scheduler Thread with Chunked Prefill / Decode Interleaving (P0-4).
//!
//! Replaces whole-generation holding of `Mutex<RuntimeInner>` with a microsecond-locked
//! work queue (`Mutex<VecDeque<...>>` + `Condvar`). Long prefills yield between chunks so
//! concurrent requests (e.g., Claude Code sub-agent / title helper calls) are interleaved
//! instead of waiting for the entire previous generation to finish.

use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

/// Default prefill chunk size when running solo vs when peer requests are waiting.
pub const SOLO_PREFILL_CHUNK: usize = 2048;
pub const INTERLEAVED_PREFILL_CHUNK: usize = 512;

/// Priority class for scheduled GPU tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum JobPriority {
    /// Short auxiliary requests (e.g., title generation) or active interactive decode ticks.
    Interactive = 0,
    /// Standard chat generation or prefill chunk.
    Normal = 1,
}

/// A single unit of cooperative GPU work executed on the dedicated scheduler owner thread.
/// Long jobs return `JobStepResult::Continue(next_step)` after one prefill chunk or decode token
/// so the scheduler can interleave higher-priority or waiting peer jobs immediately.
pub enum JobStepResult {
    Continue,
    Done,
}

pub struct ScheduledJob {
    pub id: u64,
    pub priority: JobPriority,
    pub cancelled: Arc<AtomicBool>,
    /// Runs one cooperative slice (one prefill chunk or one decode token/step).
    /// Receives `has_waiting_peers` so long prefills can automatically shrink their chunk size.
    pub step_fn: Box<dyn FnMut(bool) -> JobStepResult + Send + 'static>,
}

struct QueueState {
    jobs: VecDeque<ScheduledJob>,
    shutdown: bool,
}

/// Single-owner GPU work scheduler thread supporting cooperative chunked prefill & decode interleaving.
pub struct GpuScheduler {
    state: Arc<(Mutex<QueueState>, Condvar)>,
    pending_count: Arc<AtomicUsize>,
    next_id: std::sync::atomic::AtomicU64,
    worker: Option<thread::JoinHandle<()>>,
}

impl GpuScheduler {
    pub fn spawn(name: &'static str) -> Self {
        let state = Arc::new((
            Mutex::new(QueueState {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let pending_count = Arc::new(AtomicUsize::new(0));
        let st_clone = Arc::clone(&state);
        let cnt_clone = Arc::clone(&pending_count);

        let worker = thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                let (lock, cvar) = &*st_clone;
                loop {
                    let (mut job, has_peers) = {
                        let mut g = lock.lock();
                        while g.jobs.is_empty() && !g.shutdown {
                            cvar.wait(&mut g);
                        }
                        if g.shutdown && g.jobs.is_empty() {
                            return;
                        }
                        let Some(j) = g.jobs.pop_front() else {
                            continue;
                        };
                        let peers = !g.jobs.is_empty();
                        (j, peers)
                    };

                    if job.cancelled.load(Ordering::Acquire) {
                        cnt_clone.fetch_sub(1, Ordering::AcqRel);
                        continue;
                    }

                    match (job.step_fn)(has_peers) {
                        JobStepResult::Continue => {
                            if job.cancelled.load(Ordering::Acquire) {
                                cnt_clone.fetch_sub(1, Ordering::AcqRel);
                            } else {
                                // Cooperative round-robin re-enqueue so waiting peers interleave!
                                let mut g = lock.lock();
                                g.jobs.push_back(job);
                                cvar.notify_one();
                            }
                        }
                        JobStepResult::Done => {
                            cnt_clone.fetch_sub(1, Ordering::AcqRel);
                        }
                    }
                }
            })
            .ok();

        Self {
            state,
            pending_count,
            next_id: std::sync::atomic::AtomicU64::new(1),
            worker,
        }
    }

    pub fn pending_jobs(&self) -> usize {
        self.pending_count.load(Ordering::Acquire)
    }

    /// Adaptive chunk size: shrinks to `INTERLEAVED_PREFILL_CHUNK` whenever peers are waiting.
    pub fn recommended_prefill_chunk(has_waiting_peers: bool) -> usize {
        if has_waiting_peers {
            INTERLEAVED_PREFILL_CHUNK
        } else {
            SOLO_PREFILL_CHUNK
        }
    }

    /// Enqueue a cooperative job; `Interactive` jobs jump ahead of queued `Normal` jobs.
    pub fn enqueue<F>(&self, priority: JobPriority, cancelled: Arc<AtomicBool>, step_fn: F) -> u64
    where
        F: FnMut(bool) -> JobStepResult + Send + 'static,
    {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let job = ScheduledJob {
            id,
            priority,
            cancelled,
            step_fn: Box::new(step_fn),
        };
        let (lock, cvar) = &*self.state;
        self.pending_count.fetch_add(1, Ordering::AcqRel);
        let mut g = lock.lock();
        if priority == JobPriority::Interactive {
            g.jobs.push_front(job);
        } else {
            g.jobs.push_back(job);
        }
        cvar.notify_one();
        id
    }
}

impl Drop for GpuScheduler {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.state;
        {
            let mut g = lock.lock();
            g.shutdown = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn test_scheduler_interleaves_concurrent_requests_without_head_of_line_blocking() {
        let sched = GpuScheduler::spawn("gallop-sched-test");
        let trace = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let done_cvar = Arc::new((Mutex::new(0usize), Condvar::new()));

        let c1 = Arc::new(AtomicBool::new(false));
        let mut s1 = 0usize;
        let t1 = Arc::clone(&trace);
        let d1 = Arc::clone(&done_cvar);
        sched.enqueue(JobPriority::Normal, c1, move |has_peers| {
            t1.lock().push("A");
            s1 += 1;
            if s1 == 1 && !has_peers {
                thread::sleep(Duration::from_millis(15));
            }
            if s1 >= 4 {
                let (m, cv) = &*d1;
                *m.lock() += 1;
                cv.notify_all();
                JobStepResult::Done
            } else {
                JobStepResult::Continue
            }
        });

        thread::sleep(Duration::from_millis(3));
        let c2 = Arc::new(AtomicBool::new(false));
        let mut s2 = 0usize;
        let t2 = Arc::clone(&trace);
        let d2 = Arc::clone(&done_cvar);
        sched.enqueue(JobPriority::Interactive, c2, move |_has_peers| {
            t2.lock().push("B");
            s2 += 1;
            if s2 >= 2 {
                let (m, cv) = &*d2;
                *m.lock() += 1;
                cv.notify_all();
                JobStepResult::Done
            } else {
                JobStepResult::Continue
            }
        });

        let (m, cv) = &*done_cvar;
        let mut finished = m.lock();
        while *finished < 2 {
            cv.wait(&mut finished);
        }

        let seq = trace.lock().clone();
        // B must run BEFORE A finishes all 4 steps!
        let first_b = seq.iter().position(|&x| x == "B").unwrap();
        let last_a = seq.iter().rposition(|&x| x == "A").unwrap();
        assert!(
            first_b < last_a,
            "expected interactive job B to interleave before A finished, trace={seq:?}"
        );
    }

    #[test]
    fn test_scheduler_respects_cancellation_immediately() {
        let sched = GpuScheduler::spawn("gallop-sched-cancel-test");
        let ran = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(true));
        let ran_c = Arc::clone(&ran);
        sched.enqueue(JobPriority::Normal, cancel, move |_| {
            ran_c.store(true, Ordering::Release);
            JobStepResult::Done
        });
        thread::sleep(Duration::from_millis(20));
        assert!(!ran.load(Ordering::Acquire));
        assert_eq!(sched.pending_jobs(), 0);
    }
}
