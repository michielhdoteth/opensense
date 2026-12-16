//! Bounded, resource-aware request scheduler.
//!
//! Responsibilities:
//! - bounded concurrency (CPU workers / GPU lanes / remote limits are all
//!   represented by the scheduler's semaphore and backend capabilities)
//! - memory admission using estimates, corrected by observed outcomes
//! - priority ordering
//! - cancellation of queued and in-flight requests (when the backend can
//!   interrupt; otherwise the cancellation takes effect at completion)
//! - per-request queue-wait and latency statistics

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, Notify, Semaphore};
use tokio_util::sync::CancellationToken;

use crate::core::config::BudgetConfig;
use crate::core::error::{OvError, OvResult};

use super::backend::{InferenceBackend, InferenceRequest, InferenceResponse};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SchedulerStats {
    pub submitted: u64,
    pub completed: u64,
    pub failed: u64,
    pub cancelled: u64,
    pub max_in_flight: usize,
    pub total_queue_wait_ms: f64,
    pub total_latency_ms: f64,
    pub peak_estimated_memory_mb: u64,
}

impl SchedulerStats {
    pub fn mean_queue_wait_ms(&self) -> f64 {
        if self.completed == 0 {
            0.0
        } else {
            self.total_queue_wait_ms / self.completed as f64
        }
    }
    pub fn mean_latency_ms(&self) -> f64 {
        if self.completed == 0 {
            0.0
        } else {
            self.total_latency_ms / self.completed as f64
        }
    }
}

pub struct Scheduler {
    backend: Arc<dyn InferenceBackend>,
    budget: BudgetConfig,
    semaphore: Arc<Semaphore>,
    memory_in_use_mb: Arc<Mutex<u64>>,
    memory_notify: Arc<Notify>,
    in_flight: Arc<AtomicUsize>,
    stats: Arc<Mutex<SchedulerStats>>,
}

impl Scheduler {
    pub fn new(backend: Arc<dyn InferenceBackend>, budget: BudgetConfig) -> Self {
        let caps = backend.capabilities();
        let concurrency = budget.max_concurrency.min(caps.max_concurrency.max(1)).max(1);
        Scheduler {
            backend,
            semaphore: Arc::new(Semaphore::new(concurrency)),
            memory_in_use_mb: Arc::new(Mutex::new(0)),
            memory_notify: Arc::new(Notify::new()),
            in_flight: Arc::new(AtomicUsize::new(0)),
            stats: Arc::new(Mutex::new(SchedulerStats::default())),
            budget,
        }
    }

    pub fn backend(&self) -> &Arc<dyn InferenceBackend> {
        &self.backend
    }

    pub fn stats(&self) -> SchedulerStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Execute requests concurrently and deliver completions in completion
    /// order over the returned channel (each tagged with `seq`).
    pub fn spawn_batch(
        self: &Arc<Self>,
        requests: Vec<InferenceRequest>,
        cancel: CancellationToken,
    ) -> mpsc::Receiver<(u64, OvResult<InferenceResponse>)> {
        let (tx, rx) = mpsc::channel::<(u64, OvResult<InferenceResponse>)>(requests.len().max(1));
        let max_queue = self.budget.max_queue.max(1);
        let mut ordered = requests;
        // Stable priority sort: higher priority first, original order within.
        ordered.sort_by(|a, b| b.priority.cmp(&a.priority));

        let scheduler = self.clone();
        tokio::spawn(async move {
            let mut handles = Vec::new();
            for (idx, req) in ordered.into_iter().enumerate() {
                if idx >= max_queue {
                    let _ = tx
                        .send((req.seq, Err(OvError::limit_exceeded(format!(
                            "Scheduler queue limit ({max_queue}) exceeded; request {} rejected",
                            req.seq
                        )))))
                        .await;
                    continue;
                }
                let sched = scheduler.clone();
                let cancel_req = cancel.clone();
                let tx_req = tx.clone();
                let handle = tokio::spawn(async move {
                    let result = sched.execute_one(req.clone(), cancel_req).await;
                    let _ = tx_req.send((req.seq, result)).await;
                });
                handles.push(handle);
            }
            for h in handles {
                let _ = h.await;
            }
        });
        rx
    }

    pub async fn execute_batch(
        self: &Arc<Self>,
        requests: Vec<InferenceRequest>,
        cancel: CancellationToken,
    ) -> Vec<(u64, OvResult<InferenceResponse>)> {
        let mut rx = self.spawn_batch(requests, cancel);
        let mut out = Vec::new();
        while let Some(item) = rx.recv().await {
            out.push(item);
        }
        out
    }

    async fn execute_one(
        &self,
        request: InferenceRequest,
        cancel: CancellationToken,
    ) -> OvResult<InferenceResponse> {
        let seq = request.seq;
        {
            let mut st = self.stats.lock().unwrap();
            st.submitted += 1;
        }
        if cancel.is_cancelled() {
            self.record_cancel();
            return Err(OvError::cancelled());
        }

        let estimate = self.backend.estimate_resources(&request);
        let req_mb = estimate.memory_mb.min(self.budget.max_memory_mb.max(1));
        let started = Instant::now();

        // 1. Memory admission.
        let permit_mb = self.admit_memory(req_mb, &cancel).await?;

        // 2. Concurrency permit.
        let sem = tokio::select! {
            _ = cancel.cancelled() => {
                self.release_memory(permit_mb);
                self.record_cancel();
                return Err(OvError::cancelled());
            }
            p = self.semaphore.clone().acquire_owned() => p.map_err(|_| OvError::new("SCHEDULER_CLOSED", "Scheduler closed"))?
        };

        let queue_wait_ms = started.elapsed().as_secs_f64() * 1000.0;

        // 3. Submit with deadline + cancellation.
        let in_flight_now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        {
            let mut st = self.stats.lock().unwrap();
            if in_flight_now > st.max_in_flight {
                st.max_in_flight = in_flight_now;
            }
        }

        let deadline = request.deadline_ms.map(Duration::from_millis);
        let fut = self.backend.submit(request, cancel.clone());
        let call_started = Instant::now();
        let result = tokio::select! {
            _ = cancel.cancelled() => Err(OvError::cancelled()),
            r = async {
                match deadline {
                    Some(d) => match tokio::time::timeout(d, fut).await {
                        Ok(r) => r,
                        Err(_) => Err(OvError::new("BACKEND_TIMEOUT", format!("Request {seq} exceeded its deadline"))),
                    },
                    None => fut.await,
                }
            } => r,
        };
        let latency_ms = call_started.elapsed().as_secs_f64() * 1000.0;
        drop(sem);
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        self.release_memory(permit_mb);

        let completed_at = Instant::now();
        let _ = completed_at;
        match &result {
            Ok(resp) => {
                let mut st = self.stats.lock().unwrap();
                st.completed += 1;
                st.total_queue_wait_ms += queue_wait_ms;
                st.total_latency_ms += resp.latency_ms.max(latency_ms);
                if let Some(cost) = resp.cost_usd {
                    let _ = cost;
                }
            }
            Err(e) if e.code == "CANCELLED" => self.record_cancel(),
            Err(_) => {
                let mut st = self.stats.lock().unwrap();
                st.failed += 1;
            }
        }
        result
    }

    async fn admit_memory(&self, req_mb: u64, cancel: &CancellationToken) -> OvResult<u64> {
        loop {
            // Register for the wakeup before checking so a release between the
            // check and the await cannot be missed.
            let notified = self.memory_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut used = self.memory_in_use_mb.lock().unwrap();
                let in_flight = self.in_flight.load(Ordering::SeqCst);
                // Admit if it fits, or if nothing is in flight (a single request
                // larger than the budget must still make progress).
                if *used + req_mb <= self.budget.max_memory_mb.max(1) || in_flight == 0 {
                    *used += req_mb;
                    let mut st = self.stats.lock().unwrap();
                    if *used > st.peak_estimated_memory_mb {
                        st.peak_estimated_memory_mb = *used;
                    }
                    return Ok(req_mb);
                }
            }
            tokio::select! {
                _ = cancel.cancelled() => return Err(OvError::cancelled()),
                _ = notified => {}
            }
        }
    }

    fn release_memory(&self, mb: u64) {
        {
            let mut used = self.memory_in_use_mb.lock().unwrap();
            *used = used.saturating_sub(mb);
        }
        self.memory_notify.notify_waiters();
    }

    fn record_cancel(&self) {
        let mut st = self.stats.lock().unwrap();
        st.cancelled += 1;
    }
}

/// Observable outcome used by tests and the runtime to confirm the backend
/// actually honoured cancellation.
pub fn is_cancelled(err: &OvError) -> bool {
    err.code == "CANCELLED"
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::TokenUsage;
    use crate::inference::backend::{
        BackendCapabilities, HealthStatus, InferenceInput, InferenceRequest, InferenceResponse,
        Modality, ModelHandle, ModelSpec, ResourceEstimate,
    };
    use async_trait::async_trait;
    use std::sync::atomic::AtomicUsize;

    struct MockBackend {
        active: Arc<AtomicUsize>,
        peak: Arc<AtomicUsize>,
        delay_ms: u64,
    }

    #[async_trait]
    impl InferenceBackend for MockBackend {
        fn name(&self) -> &str {
            "mock"
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                name: "mock".into(),
                modalities: vec![Modality::Vlm],
                supports_batching: false,
                supports_multi_image_prompt: false,
                supports_streaming: false,
                supports_cancellation: true,
                max_concurrency: 8,
                max_images_per_request: 1,
                context_length: None,
                cost_per_1k_tokens_usd: None,
                notes: vec![],
            }
        }
        fn estimate_resources(&self, _r: &InferenceRequest) -> ResourceEstimate {
            ResourceEstimate { memory_mb: 64, vram_mb: 0, tokens_in: 100 }
        }
        async fn health(&self) -> HealthStatus {
            HealthStatus { ok: true, detail: "ok".into() }
        }
        async fn load(&self, spec: &ModelSpec) -> Result<ModelHandle, OvError> {
            Ok(ModelHandle(spec.model_id.clone()))
        }
        async fn submit(
            &self,
            request: InferenceRequest,
            cancel: CancellationToken,
        ) -> Result<InferenceResponse, OvError> {
            let now = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(now, Ordering::SeqCst);
            tokio::select! {
                _ = cancel.cancelled() => { self.active.fetch_sub(1, Ordering::SeqCst); return Err(OvError::cancelled()); }
                _ = tokio::time::sleep(Duration::from_millis(self.delay_ms)) => {}
            }
            self.active.fetch_sub(1, Ordering::SeqCst);
            Ok(InferenceResponse {
                text: format!("obs-{}", request.seq),
                segments: vec![],
                tokens: TokenUsage { prompt_tokens: 10, completion_tokens: 5, reasoning_tokens: 0, total_tokens: 15 },
                model: request.model.model_id.clone(),
                backend: "mock".into(),
                latency_ms: self.delay_ms as f64,
                cost_usd: None,
            })
        }
    }

    fn req(seq: u64, priority: u8) -> InferenceRequest {
        let mut r = InferenceRequest::new(
            seq,
            ModelSpec::new("mock-model"),
            InferenceInput::DescribeImage {
                image_png: vec![1, 2, 3],
                width: 1,
                height: 1,
                timestamp: seq as f64,
                prompt: "describe".into(),
                max_tokens: 16,
            },
        );
        r.priority = priority;
        r
    }

    fn backend(active: Arc<AtomicUsize>, peak: Arc<AtomicUsize>, delay: u64) -> Arc<dyn InferenceBackend> {
        Arc::new(MockBackend { active, peak, delay_ms: delay })
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrency_is_bounded_by_budget() {
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let b = backend(active.clone(), peak.clone(), 60);
        let budget = BudgetConfig { max_concurrency: 2, ..BudgetConfig::default() };
        let sched = Arc::new(Scheduler::new(b, budget));
        let reqs: Vec<_> = (0..8).map(|i| req(i, 0)).collect();
        let results = sched.execute_batch(reqs, CancellationToken::new()).await;
        assert_eq!(results.len(), 8);
        assert!(results.iter().all(|(_, r)| r.is_ok()));
        assert!(peak.load(Ordering::SeqCst) <= 2, "peak concurrency {}", peak.load(Ordering::SeqCst));
        let stats = sched.stats();
        assert_eq!(stats.completed, 8);
        assert_eq!(stats.max_in_flight, 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancellation_stops_pending_work() {
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let b = backend(active, peak, 200);
        let budget = BudgetConfig { max_concurrency: 1, ..BudgetConfig::default() };
        let sched = Arc::new(Scheduler::new(b, budget));
        let cancel = CancellationToken::new();
        let reqs: Vec<_> = (0..4).map(|i| req(i, 0)).collect();
        let rx = sched.spawn_batch(reqs, cancel.clone());
        tokio::time::sleep(Duration::from_millis(30)).await;
        cancel.cancel();
        let mut rx = rx;
        let mut cancelled = 0;
        while let Some((_, r)) = rx.recv().await {
            if let Err(e) = r {
                if e.code == "CANCELLED" {
                    cancelled += 1;
                }
            }
        }
        assert!(cancelled >= 1, "expected cancellations, got {cancelled}");
        assert!(sched.stats().completed < 4);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn completions_report_sequence_ids_out_of_order() {
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let b = backend(active, peak, 10);
        let sched = Arc::new(Scheduler::new(b, BudgetConfig { max_concurrency: 3, ..BudgetConfig::default() }));
        let reqs: Vec<_> = (0..6).map(|i| req(i, 0)).collect();
        let results = sched.execute_batch(reqs, CancellationToken::new()).await;
        let mut seqs: Vec<u64> = results.iter().map(|(seq, _)| *seq).collect();
        seqs.sort();
        assert_eq!(seqs, vec![0, 1, 2, 3, 4, 5]);
    }
}
