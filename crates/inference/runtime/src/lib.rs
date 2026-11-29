// A build without any model category loads nothing: its dispatch code is dead.
#![cfg_attr(
    not(any(
        feature = "asr",
        feature = "tts",
        feature = "chat",
        feature = "embedding",
        feature = "rerank",
        feature = "detect",
        feature = "ocr",
        feature = "moderation"
    )),
    allow(unused_imports, unused_variables, unreachable_code)
)]

#[cfg(feature = "detect")]
use local_adapter_depth_anything_v2::DepthAnythingAdapter;
#[cfg(feature = "embedding")]
use local_adapter_e5_embedding::E5EmbeddingAdapter;
#[cfg(feature = "asr")]
use local_adapter_fun_asr_nano::FunAsrNanoAdapter;
#[cfg(feature = "tts")]
use local_adapter_index_tts::IndexTtsAdapter;
#[cfg(feature = "tts")]
use local_adapter_index_tts2::IndexTts2Adapter;
#[cfg(feature = "rerank")]
use local_adapter_mmarco_reranker::MmarcoRerankerAdapter;
#[cfg(feature = "moderation")]
use local_adapter_nsfw_vit::NsfwVitAdapter;
#[cfg(feature = "ocr")]
use local_adapter_ppocrv5_mobile::PpocrAdapter;
#[cfg(feature = "chat")]
use local_adapter_qwen3_chat::Qwen3ChatAdapter;
#[cfg(feature = "tts")]
use local_adapter_qwen3_tts::Qwen3TtsAdapter;
#[cfg(feature = "moderation")]
use local_adapter_qwen3guard::Qwen3GuardAdapter;
#[cfg(feature = "asr")]
use local_adapter_sensevoice_asr::SenseVoiceAsrAdapter;
#[cfg(feature = "ocr")]
use local_adapter_unlimited_ocr::UnlimitedOcrAdapter;
#[cfg(feature = "detect")]
use local_adapter_yolo::YoloAdapter;
use local_backend_ort::probe_runtime_execution_provider_availability;
use local_core::{
    AdapterKind, InferenceEvent, InferenceInput, InferenceOutput, InferenceTask, ModelSpec,
    ModelState, TaskKind, TextPiece,
};
use local_error::{InfraError, Result};
use std::{
    collections::HashMap,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex as StdMutex,
    },
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, Mutex, Semaphore};

mod heap;
pub mod recent;

pub use heap::release_free_heap;
pub use recent::InferenceRecord;

pub const DEFAULT_IDLE_UNLOAD_INTERVAL: Duration = Duration::from_secs(1);

/// Adapters this build can load: those of the model categories it was built
/// with. Realtime pipelines are served by the worker, not loaded here.
pub fn compiled_adapters() -> Vec<AdapterKind> {
    AdapterKind::ALL
        .into_iter()
        .filter(|adapter| match adapter {
            AdapterKind::Yolo | AdapterKind::DepthAnythingV2 => cfg!(feature = "detect"),
            AdapterKind::SenseVoiceAsr | AdapterKind::FunAsrNano => cfg!(feature = "asr"),
            AdapterKind::IndexTts | AdapterKind::IndexTts2 | AdapterKind::Qwen3Tts => {
                cfg!(feature = "tts")
            }
            AdapterKind::E5Embedding => cfg!(feature = "embedding"),
            AdapterKind::MmarcoReranker => cfg!(feature = "rerank"),
            AdapterKind::Qwen3Chat => cfg!(feature = "chat"),
            AdapterKind::UnlimitedOcr | AdapterKind::Ppocrv5Mobile => cfg!(feature = "ocr"),
            AdapterKind::Qwen3Guard | AdapterKind::NsfwVit => cfg!(feature = "moderation"),
            AdapterKind::VoiceCascade => false,
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RuntimeProviderAvailability {
    cuda: bool,
    directml: bool,
    tensorrt: bool,
}

impl RuntimeProviderAvailability {
    fn current() -> Self {
        let availability = probe_runtime_execution_provider_availability();
        Self {
            cuda: availability.cuda,
            directml: availability.dml,
            tensorrt: availability.trt,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RuntimeManagerConfig {
    pub cache_idle_ttl: Duration,
    pub model_idle_ttl: Duration,
    pub min_residency: Duration,
    pub memory_pressure_threshold: f32,
}

impl Default for RuntimeManagerConfig {
    fn default() -> Self {
        Self {
            cache_idle_ttl: Duration::from_secs(30),
            model_idle_ttl: Duration::from_secs(600),
            min_residency: Duration::from_secs(0),
            memory_pressure_threshold: 0.85,
        }
    }
}

#[derive(Debug)]
pub struct IdleMaintenanceLoopHandle {
    handle: tokio::task::JoinHandle<()>,
}

impl Drop for IdleMaintenanceLoopHandle {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

#[derive(Debug)]
pub struct RuntimeManager {
    specs: HashMap<String, ModelSpec>,
    loaded: Mutex<HashMap<String, Arc<ModelSlot>>>,
    config: RuntimeManagerConfig,
    queued_jobs: Arc<AtomicUsize>,
    active_jobs: Arc<AtomicUsize>,
    recent: recent::Recent,
}

/// When an inference's stages ended (set on the blocking thread).
#[derive(Default)]
struct Stages {
    load: Duration,
    execution: Duration,
    first_output: Option<Duration>,
}

impl RuntimeManager {
    pub fn new(specs: Vec<ModelSpec>, config: RuntimeManagerConfig) -> Self {
        Self {
            specs: specs
                .into_iter()
                .map(|spec| (spec.id.clone(), spec))
                .collect(),
            loaded: Mutex::new(HashMap::new()),
            config,
            queued_jobs: Arc::new(AtomicUsize::new(0)),
            active_jobs: Arc::new(AtomicUsize::new(0)),
            recent: recent::Recent::default(),
        }
    }

    /// The latest inferences (and pipeline spans), newest first.
    pub fn recent(&self) -> Vec<InferenceRecord> {
        self.recent.list()
    }

    /// Keeps a pipeline's own record (a voice turn) with the inferences.
    pub fn record(&self, record: InferenceRecord) {
        self.recent.push(record);
    }

    pub async fn infer(&self, task: InferenceTask) -> Result<InferenceOutput> {
        self.infer_with_events(task, None, None).await
    }

    /// Like [`Self::infer`], and incremental results (chat tokens) go to
    /// `events` as they are produced. When `events` is closed (the caller
    /// went away) the adapter stops early.
    pub async fn infer_streaming(
        &self,
        task: InferenceTask,
        events: mpsc::Sender<InferenceEvent>,
    ) -> Result<InferenceOutput> {
        self.infer_with_events(task, Some(events), None).await
    }

    /// Whether `model_id` speaks text as it is written
    /// ([`Self::infer_streaming_text`]) rather than once it has ended.
    pub fn streams_text(&self, model_id: &str) -> bool {
        self.adapter(model_id) == Some(AdapterKind::Qwen3Tts)
    }

    /// The adapter a configured model runs on.
    pub fn adapter(&self, model_id: &str) -> Option<AdapterKind> {
        self.specs
            .get(local_core::current_model_id(model_id))
            .map(|spec| spec.adapter)
    }

    /// Like [`Self::infer_streaming`] for a TTS task whose text is still
    /// being written: `text` brings it piece by piece (the task's own text is
    /// ignored). A model that streams text (Qwen3-TTS) speaks it as it comes;
    /// any other gets the whole text once it has ended.
    pub async fn infer_streaming_text(
        &self,
        task: InferenceTask,
        text: std::sync::mpsc::Receiver<TextPiece>,
        events: mpsc::Sender<InferenceEvent>,
    ) -> Result<InferenceOutput> {
        self.infer_with_events(task, Some(events), Some(text)).await
    }

    async fn infer_with_events(
        &self,
        task: InferenceTask,
        events: Option<mpsc::Sender<InferenceEvent>>,
        text: Option<std::sync::mpsc::Receiver<TextPiece>>,
    ) -> Result<InferenceOutput> {
        // A GPU allocation that failed (other models hold the memory) is
        // tried once more after idle models made room, unless the request
        // already produced output or reads streamed text (neither can be
        // replayed).
        let retry = text.is_none().then(|| (task.clone(), events.clone()));
        let (result, produced) = self.infer_attempt(task, events, text).await;
        let Err(err) = &result else {
            return result;
        };
        let Some((task, events)) = retry.filter(|_| !produced && is_gpu_out_of_memory(err)) else {
            return result;
        };
        let Ok(spec) = self.resolve_spec(&task) else {
            return result;
        };
        if self.make_gpu_room(&spec, 1).await == 0 {
            return result;
        }
        tracing::info!(model_id = spec.id, "retrying after GPU memory was freed");
        self.infer_attempt(task, events, None).await.0
    }

    /// One inference; also whether it produced any output event.
    async fn infer_attempt(
        &self,
        task: InferenceTask,
        events: Option<mpsc::Sender<InferenceEvent>>,
        text: Option<std::sync::mpsc::Receiver<TextPiece>>,
    ) -> (Result<InferenceOutput>, bool) {
        let total_started = Instant::now();
        let started_at_ms = recent::now_ms();
        let kind = serde_json::to_value(task.kind)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_default();
        let spec = match self.resolve_spec(&task) {
            Ok(spec) => spec,
            Err(err) => return (Err(err), false),
        };
        let model_id = spec.id.clone();
        let slot = {
            let mut loaded = self.loaded.lock().await;
            loaded
                .entry(model_id.clone())
                .or_insert_with(|| Arc::new(ModelSlot::new(spec.runtime.max_concurrency)))
                .clone()
        };

        let queued = QueuedGuard::new(self.queued_jobs.clone());
        let queue_started = Instant::now();
        let permit = match slot.admission.clone().acquire_owned().await {
            Ok(permit) => permit,
            Err(_) => {
                let err = InfraError::Runtime(format!("model `{model_id}` admission closed"));
                return (Err(err), false);
            }
        };
        let queue_wait = queue_started.elapsed();
        queued.finish();
        // About to load: make room on the GPU first (this slot is ours, so
        // its entry cannot change meanwhile).
        let needs_load = slot.entry.try_lock().is_ok_and(|entry| entry.is_none());
        if needs_load {
            self.make_gpu_room(&spec, 0).await;
        }
        let active = ActiveGuard::new(self.active_jobs.clone());
        let request_id = task.id;
        let completed_model_id = model_id.clone();
        let execution_started = Instant::now();
        let stages = Arc::new(StdMutex::new(Stages::default()));
        let stages_in = stages.clone();
        let result = tokio::task::spawn_blocking(move || {
            let _active = active;
            let _permit = permit;
            let acquire_started = Instant::now();
            let mut entry = slot
                .entry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let acquire = acquire_started.elapsed();
            let load_started = Instant::now();
            if entry.is_none() {
                *entry = Some(LoadedEntry::load(&spec)?);
            }
            let load = load_started.elapsed();
            let loaded = entry.as_mut().ok_or_else(|| {
                InfraError::Runtime(format!("model `{model_id}` failed to enter loaded cache"))
            })?;
            loaded.state = ModelState::Busy;
            let infer_started = Instant::now();
            let mut first_output = None;
            let mut sink = |event: InferenceEvent| {
                first_output.get_or_insert_with(|| infer_started.elapsed());
                events
                    .as_ref()
                    .is_none_or(|events| events.blocking_send(event).is_ok())
            };
            let (result, panicked) =
                infer_model_catching_panic(loaded, &task, &model_id, &mut sink, text);
            let execution = infer_started.elapsed();
            if let Ok(mut s) = stages_in.lock() {
                *s = Stages {
                    load,
                    execution,
                    first_output,
                };
            }
            tracing::info!(
                request_id = %request_id,
                model_id,
                acquire_ms = acquire.as_millis() as u64,
                load_ms = load.as_millis() as u64,
                execution_ms = execution.as_millis() as u64,
                success = result.is_ok(),
                panicked,
                "runtime inference stages"
            );
            if panicked {
                // Never reuse an adapter whose mutable session state may have
                // been corrupted. The canonical slot remains in the map and
                // the next admitted request will reload it.
                let suspect = entry.take();
                drop(entry);
                drop(suspect);
            }
            result
        })
        .await
        .map_err(|err| InfraError::Runtime(format!("model inference task failed: {err}")))
        .and_then(|result| result);
        tracing::info!(
            request_id = %request_id,
            model_id = completed_model_id,
            queue_wait_ms = queue_wait.as_millis() as u64,
            execution_total_ms = execution_started.elapsed().as_millis() as u64,
            total_ms = total_started.elapsed().as_millis() as u64,
            success = result.is_ok(),
            "runtime inference completed"
        );
        let s = stages
            .lock()
            .map(|s| (s.load, s.execution, s.first_output))
            .unwrap_or_default();
        let mut stages_ms = std::collections::BTreeMap::new();
        stages_ms.insert("queue".to_string(), queue_wait.as_millis() as u64);
        stages_ms.insert("load".to_string(), s.0.as_millis() as u64);
        stages_ms.insert("execution".to_string(), s.1.as_millis() as u64);
        if let Some(first) = s.2 {
            stages_ms.insert("first_output".to_string(), first.as_millis() as u64);
        }
        self.recent.push(InferenceRecord {
            id: request_id.to_string(),
            kind,
            model: completed_model_id,
            started_at_ms,
            ended_at_ms: recent::now_ms(),
            total_ms: total_started.elapsed().as_millis() as u64,
            stages_ms,
            ok: result.is_ok(),
        });
        (result, s.2.is_some())
    }

    /// Unloads idle models (least recently used first; not busy, pinned or
    /// non-evictable ones) until the GPU has the free memory `spec` needs:
    /// its `min_vram_mb`, and at least `1 - memory_pressure_threshold` of the
    /// GPU. `at_least` evictions happen even when the numbers look fine (an
    /// allocation failed anyway). Returns how many were unloaded. Nothing
    /// happens for a model without CUDA or without NVML.
    async fn make_gpu_room(&self, spec: &ModelSpec, at_least: usize) -> usize {
        let uses_cuda = effective_load_spec(spec)
            .runtime
            .provider_order
            .iter()
            .any(|provider| provider.eq_ignore_ascii_case("cuda"));
        if !uses_cuda {
            return 0;
        }
        let Some(memory) = local_hardware::gpu_memory(0) else {
            return 0;
        };
        let headroom = (memory.total_mb as f64
            * (1.0 - f64::from(self.config.memory_pressure_threshold.clamp(0.0, 1.0))))
            as u64;
        let need_mb = spec.resources.min_vram_mb.max(headroom);
        let mut evicted = 0;
        let mut free_mb = memory.free_mb;
        while free_mb < need_mb || evicted < at_least {
            let Some((id, entry)) = self.take_least_recent_idle(&spec.id).await else {
                break;
            };
            tracing::info!(
                model_id = id,
                for_model = spec.id,
                free_mb,
                need_mb,
                "unloading idle model to free GPU memory"
            );
            // ORT session destruction can be expensive: not on the runtime.
            let _ = tokio::task::spawn_blocking(move || drop(entry)).await;
            release_free_heap("model evicted");
            evicted += 1;
            free_mb = local_hardware::gpu_memory(0).map_or(free_mb, |m| m.free_mb);
        }
        if free_mb < need_mb {
            tracing::warn!(
                model_id = spec.id,
                free_mb,
                need_mb,
                "not enough free GPU memory and no idle model left to unload"
            );
        }
        evicted
    }

    /// Takes the loaded entry of the least recently used idle model other
    /// than `except` that may be evicted (none busy, queued, pinned or
    /// `evictable: false`).
    async fn take_least_recent_idle(&self, except: &str) -> Option<(String, LoadedEntry)> {
        let mut candidates = Vec::new();
        for (id, slot) in self.slot_snapshot().await {
            if id == except {
                continue;
            }
            let evictable = self
                .specs
                .get(&id)
                .is_some_and(|spec| spec.load_policy.evictable && !spec.load_policy.pin);
            if !evictable {
                continue;
            }
            let Ok(entry) = slot.entry.try_lock() else {
                continue;
            };
            if let Some(entry) = entry.as_ref().filter(|e| e.state == ModelState::Idle) {
                candidates.push((entry.last_used, id, slot.clone()));
            }
        }
        candidates.sort_by_key(|(last_used, _, _)| *last_used);
        for (_, id, slot) in candidates {
            // Holding admission keeps new requests out while it goes.
            let Ok(_permit) = slot.admission.clone().try_acquire_owned() else {
                continue;
            };
            let Ok(mut entry) = slot.entry.try_lock() else {
                continue;
            };
            if entry.as_ref().is_some_and(|e| e.state == ModelState::Idle) {
                return entry.take().map(|entry| (id, entry));
            }
        }
        None
    }

    pub fn spawn_idle_maintenance_loop(self: Arc<Self>) -> IdleMaintenanceLoopHandle {
        self.spawn_idle_maintenance_loop_with_interval(DEFAULT_IDLE_UNLOAD_INTERVAL)
    }

    pub fn spawn_idle_maintenance_loop_with_interval(
        self: Arc<Self>,
        interval: Duration,
    ) -> IdleMaintenanceLoopHandle {
        let interval = if interval.is_zero() {
            Duration::from_millis(1)
        } else {
            interval
        };
        let handle = tokio::spawn(async move {
            loop {
                tokio::time::sleep(interval).await;
                if let Err(err) = self.maintain_idle().await {
                    tracing::warn!(error = %err, "idle runtime maintenance loop failed");
                }
            }
        });
        IdleMaintenanceLoopHandle { handle }
    }

    pub async fn loaded_models(&self) -> Vec<String> {
        let slots = self.slot_snapshot().await;
        slots
            .into_iter()
            .filter_map(|(id, slot)| match slot.entry.try_lock() {
                Ok(entry) => entry.as_ref().map(|_| id),
                // A contended slot is loading or executing and therefore is
                // truthfully considered loaded/busy without blocking heartbeat.
                Err(std::sync::TryLockError::WouldBlock) => Some(id),
                Err(std::sync::TryLockError::Poisoned(err)) => {
                    err.into_inner().as_ref().map(|_| id)
                }
            })
            .collect()
    }

    pub async fn states(&self) -> HashMap<String, ModelState> {
        let slots = self.slot_snapshot().await;
        slots
            .into_iter()
            .filter_map(|(id, slot)| match slot.entry.try_lock() {
                Ok(entry) => entry.as_ref().map(|entry| (id, entry.state)),
                Err(std::sync::TryLockError::WouldBlock) => Some((id, ModelState::Busy)),
                Err(std::sync::TryLockError::Poisoned(err)) => {
                    err.into_inner().as_ref().map(|entry| (id, entry.state))
                }
            })
            .collect()
    }

    async fn slot_snapshot(&self) -> Vec<(String, Arc<ModelSlot>)> {
        self.loaded
            .lock()
            .await
            .iter()
            .map(|(id, slot)| (id.clone(), slot.clone()))
            .collect()
    }

    pub fn queued_jobs(&self) -> usize {
        self.queued_jobs.load(Ordering::Relaxed)
    }

    pub fn active_jobs(&self) -> usize {
        self.active_jobs.load(Ordering::Relaxed)
    }

    pub async fn unload_idle(&self) -> Result<()> {
        self.maintain_idle().await
    }

    pub async fn maintain_idle(&self) -> Result<()> {
        let mut loaded = self.loaded.lock().await;
        let now = Instant::now();
        let mut removed = Vec::new();
        loaded.retain(|id, slot| {
            // Reserving admission is atomic. Arc::strong_count also prevents
            // removing a slot already handed to an inference that has not yet
            // acquired admission. Together with holding the map lock, this
            // preserves exactly one canonical slot per model.
            if Arc::strong_count(slot) != 1 {
                return true;
            }
            let Ok(_maintenance_permit) = slot.admission.clone().try_acquire_owned() else {
                return true;
            };
            let Ok(mut guard) = slot.entry.try_lock() else {
                return true;
            };
            let Some(entry) = guard.as_mut() else {
                return true;
            };
            let can_unload = entry.state == ModelState::Idle
                && now.duration_since(entry.last_used) >= self.config.model_idle_ttl
                && now.duration_since(entry.loaded_at) >= self.config.min_residency;
            if can_unload {
                tracing::info!(model_id = id, "unloading idle model");
                if let Some(entry) = guard.take() {
                    removed.push(entry);
                }
                return false;
            }

            let can_release_cache = entry.state == ModelState::Idle
                && entry.last_cache_released_at.is_none()
                && now.duration_since(entry.last_used) >= self.config.cache_idle_ttl;
            if can_release_cache {
                entry.model.release_idle_cache(id);
                entry.last_cache_released_at = Some(now);
            }
            true
        });
        drop(loaded);
        // ORT session destruction can be expensive. Never perform it while the
        // global slot-map lock is held.
        let unloaded = !removed.is_empty();
        drop(removed);
        if unloaded {
            // What the unloaded sessions freed stays in malloc's arenas otherwise.
            release_free_heap("model unloaded");
        }
        Ok(())
    }

    fn resolve_spec(&self, task: &InferenceTask) -> Result<ModelSpec> {
        if let Some(model_id) = &task.model_id {
            let model_id = local_core::current_model_id(model_id);
            let spec = self.specs.get(model_id).cloned().ok_or_else(|| {
                InfraError::ModelNotConfigured {
                    model_id: model_id.to_string(),
                    reason: "model id is not present in worker registry snapshot".to_string(),
                }
            })?;
            if !spec.enabled {
                return Err(InfraError::ModelNotConfigured {
                    model_id: model_id.to_string(),
                    reason: "model is disabled".to_string(),
                });
            }
            return Ok(spec);
        }
        // The controller names the model it chose; on its own (a direct
        // call), the same choice: the first by id.
        self.specs
            .values()
            .filter(|spec| {
                spec.enabled && spec.task_kinds.contains(&task.kind) && spec.auto_selectable()
            })
            .min_by(|a, b| a.id.cmp(&b.id))
            .cloned()
            .ok_or_else(|| InfraError::ModelNotConfigured {
                model_id: "<auto>".to_string(),
                reason: format!("no enabled model supports task {:?}", task.kind),
            })
    }
}

/// Whether an error is a failed GPU allocation (ONNX Runtime's arena or a
/// CUDA call).
fn is_gpu_out_of_memory(err: &InfraError) -> bool {
    let message = err.to_string();
    [
        "Failed to allocate memory",
        "out of memory",
        "CUDA_ERROR_OUT_OF_MEMORY",
        "cudaErrorMemoryAllocation",
    ]
    .iter()
    .any(|needle| message.contains(needle))
}

fn infer_model_catching_panic(
    loaded: &mut LoadedEntry,
    task: &InferenceTask,
    model_id: &str,
    sink: &mut dyn FnMut(InferenceEvent) -> bool,
    text: Option<std::sync::mpsc::Receiver<TextPiece>>,
) -> (Result<InferenceOutput>, bool) {
    match catch_unwind(AssertUnwindSafe(|| loaded.model.infer(task, sink, text))) {
        Ok(result) => {
            loaded.last_used = Instant::now();
            loaded.last_cache_released_at = None;
            loaded.state = ModelState::Idle;
            (result, false)
        }
        Err(_) => (
            Err(InfraError::Runtime(format!(
                "model `{model_id}` panicked during inference; invalidating loaded instance"
            ))),
            true,
        ),
    }
}

#[derive(Debug)]
struct ModelSlot {
    entry: StdMutex<Option<LoadedEntry>>,
    admission: Arc<Semaphore>,
}

impl ModelSlot {
    fn new(configured_max_concurrency: usize) -> Self {
        if configured_max_concurrency == 0 {
            tracing::warn!(
                configured_max_concurrency,
                effective_max_concurrency = 1,
                "max_concurrency must be positive; using safe serial per-model admission"
            );
        } else if configured_max_concurrency != 1 {
            tracing::warn!(
                configured_max_concurrency,
                effective_max_concurrency = 1,
                "loaded adapters expose mutable sessions; using safe serial per-model admission"
            );
        }
        Self {
            entry: StdMutex::new(None),
            admission: Arc::new(Semaphore::new(1)),
        }
    }
}

struct QueuedGuard {
    counter: Arc<AtomicUsize>,
    active: bool,
}

impl QueuedGuard {
    fn new(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self {
            counter,
            active: true,
        }
    }

    fn finish(mut self) {
        self.counter.fetch_sub(1, Ordering::Relaxed);
        self.active = false;
    }
}

impl Drop for QueuedGuard {
    fn drop(&mut self) {
        if self.active {
            self.counter.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

struct ActiveGuard(Arc<AtomicUsize>);

impl ActiveGuard {
    fn new(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self(counter)
    }
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Debug)]
struct LoadedEntry {
    model: LoadedModel,
    loaded_at: Instant,
    last_used: Instant,
    last_cache_released_at: Option<Instant>,
    state: ModelState,
}

impl LoadedEntry {
    fn load(spec: &ModelSpec) -> Result<Self> {
        let spec = effective_load_spec(spec);
        tracing::info!(
            model_id = spec.id,
            adapter = ?spec.adapter,
            provider_order = ?spec.runtime.provider_order,
            "lazy loading model"
        );
        let model = match spec.adapter {
            #[cfg(feature = "detect")]
            AdapterKind::Yolo => LoadedModel::Yolo(Box::new(YoloAdapter::load(&spec)?)),
            #[cfg(feature = "detect")]
            AdapterKind::DepthAnythingV2 => {
                LoadedModel::DepthAnythingV2(Box::new(DepthAnythingAdapter::load(&spec)?))
            }
            #[cfg(feature = "asr")]
            AdapterKind::SenseVoiceAsr => {
                LoadedModel::SenseVoiceAsr(Box::new(SenseVoiceAsrAdapter::load(&spec)?))
            }
            #[cfg(feature = "asr")]
            AdapterKind::FunAsrNano => {
                LoadedModel::FunAsrNano(Box::new(FunAsrNanoAdapter::load(&spec)?))
            }
            #[cfg(feature = "tts")]
            AdapterKind::IndexTts => LoadedModel::IndexTts(Box::new(IndexTtsAdapter::load(&spec)?)),
            #[cfg(feature = "tts")]
            AdapterKind::IndexTts2 => {
                LoadedModel::IndexTts2(Box::new(IndexTts2Adapter::load(&spec)?))
            }
            #[cfg(feature = "tts")]
            AdapterKind::Qwen3Tts => LoadedModel::Qwen3Tts(Box::new(Qwen3TtsAdapter::load(&spec)?)),
            #[cfg(feature = "embedding")]
            AdapterKind::E5Embedding => {
                LoadedModel::E5Embedding(Box::new(E5EmbeddingAdapter::load(&spec)?))
            }
            #[cfg(feature = "rerank")]
            AdapterKind::MmarcoReranker => {
                LoadedModel::MmarcoReranker(Box::new(MmarcoRerankerAdapter::load(&spec)?))
            }
            #[cfg(feature = "chat")]
            AdapterKind::Qwen3Chat => {
                LoadedModel::Qwen3Chat(Box::new(Qwen3ChatAdapter::load(&spec)?))
            }
            #[cfg(feature = "ocr")]
            AdapterKind::UnlimitedOcr => {
                LoadedModel::UnlimitedOcr(Box::new(UnlimitedOcrAdapter::load(&spec)?))
            }
            #[cfg(feature = "ocr")]
            AdapterKind::Ppocrv5Mobile => {
                LoadedModel::Ppocrv5Mobile(Box::new(PpocrAdapter::load(&spec)?))
            }
            #[cfg(feature = "moderation")]
            AdapterKind::Qwen3Guard => {
                LoadedModel::Qwen3Guard(Box::new(Qwen3GuardAdapter::load(&spec)?))
            }
            #[cfg(feature = "moderation")]
            AdapterKind::NsfwVit => LoadedModel::NsfwVit(Box::new(NsfwVitAdapter::load(&spec)?)),
            AdapterKind::VoiceCascade => {
                return Err(InfraError::Unsupported(format!(
                    "model `{}` is a realtime voice pipeline, served over /v1/realtime",
                    spec.id
                )))
            }
            #[allow(unreachable_patterns)]
            other => {
                return Err(InfraError::Unsupported(format!(
                    "model `{}`: this worker was built without the `{}` models",
                    spec.id,
                    other.category().as_str()
                )))
            }
        };
        match &model {
            #[cfg(feature = "embedding")]
            LoadedModel::E5Embedding(adapter) => {
                let report = adapter.provider_report();
                tracing::info!(
                    model_id = spec.id,
                    model_path = %adapter.artifacts().model.display(),
                    provider = ?report.provider,
                    cpu_fallback_used = report.cpu_fallback_used,
                    graph_has_pooling = adapter.graph_has_pooling(),
                    pinned_cuda_io_enabled = adapter.pinned_cuda_io_enabled(),
                    "text model ORT session loaded"
                );
            }
            #[cfg(feature = "rerank")]
            LoadedModel::MmarcoReranker(adapter) => {
                let report = adapter.provider_report();
                tracing::info!(
                    model_id = spec.id,
                    model_path = %adapter.artifacts().model.display(),
                    provider = ?report.provider,
                    cpu_fallback_used = report.cpu_fallback_used,
                    "text model ORT session loaded"
                );
            }
            #[allow(unreachable_patterns)]
            _ => {}
        }
        let now = Instant::now();
        Ok(Self {
            model,
            loaded_at: now,
            last_used: now,
            last_cache_released_at: None,
            state: ModelState::Warm,
        })
    }
}

fn effective_load_spec(spec: &ModelSpec) -> ModelSpec {
    effective_load_spec_with_availability(spec, RuntimeProviderAvailability::current())
}

fn effective_load_spec_with_availability(
    spec: &ModelSpec,
    availability: RuntimeProviderAvailability,
) -> ModelSpec {
    let mut effective = spec.clone();
    if let Some(provider_order) = effective_provider_order_for_model(
        &effective.id,
        &effective.runtime.provider_order,
        availability,
    ) {
        effective.runtime.provider_order = provider_order;
    }
    effective
}

fn effective_provider_order_for_model(
    model_id: &str,
    stored_provider_order: &[String],
    availability: RuntimeProviderAvailability,
) -> Option<Vec<String>> {
    let validated = validated_runtime_providers_for_model(model_id)?;
    let mut effective = Vec::new();
    let default_order;
    let intended_order = if stored_provider_order.len() == 1
        && stored_provider_order[0].eq_ignore_ascii_case("cpu")
    {
        default_order = ["trt", "cuda", "dml", "cpu"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();
        &default_order
    } else {
        stored_provider_order
    };
    for provider in intended_order {
        let provider = provider.to_ascii_lowercase();
        let available = match provider {
            ref name if name == "trt" || name == "tensorrt" => availability.tensorrt,
            ref name if name == "cuda" => availability.cuda,
            ref name if name == "dml" || name == "directml" => availability.directml,
            ref name if name == "cpu" => true,
            _ => false,
        };
        let canonical = match provider.as_str() {
            "tensorrt" => "trt",
            "directml" => "dml",
            provider => provider,
        };
        if available && validated.contains(&canonical) {
            effective.push(canonical.to_string());
        }
    }

    (effective != stored_provider_order).then_some(effective)
}

fn validated_runtime_providers_for_model(model_id: &str) -> Option<&'static [&'static str]> {
    match model_id {
        // Single-session YOLO loading has the broadest generic ORT profile today,
        // but TRT is still withheld until a real local validation path exists.
        "yolo11n.onnx" => Some(&["cuda", "dml", "cpu"]),
        // The FunASR ASR pipeline loads FSMN-VAD, SenseVoice, and CAM++ ONNX
        // sessions with one shared provider policy.
        "sensevoice-small-onnx" | "sensevoice-small-int8-gpu-onnx" => Some(&["cuda", "cpu"]),
        // The same pipeline around Fun-ASR-Nano, whose LLM graph runs on CUDA
        // only (the adapter refuses another provider).
        "fun-asr-nano-onnx" => Some(&["cuda", "cpu"]),
        // All A-F/prefill sessions receive the same provider selection. Root
        // FP32 CUDA is policy-enabled, but still needs real NVIDIA validation.
        "indextts-1.5-onnx" => Some(&["cuda", "cpu"]),
        // IndexTTS-2.5 packages are exported FP16 for NVIDIA GPUs; CPU stays a
        // functional (slow) fallback.
        "indextts-2.5-onnx" => Some(&["cuda", "cpu"]),
        // FP16 GroupQueryAttention graphs, CUDA graph decode.
        "qwen3-tts-0.6b-onnx" => Some(&["cuda", "cpu"]),
        "multilingual-e5-small-onnx" => Some(&["cuda", "cpu"]),
        "mmarco-minilm-l12-onnx" => Some(&["cuda", "cpu"]),
        "qwen3-4b-instruct-2507-int4-onnx" => Some(&["cuda", "cpu"]),
        "hy-mt2-1.8b-int4-onnx" => Some(&["cuda", "cpu"]),
        // Two small dynamic-shape sessions (detection, recognition).
        "ppocrv5-mobile-onnx" => Some(&["cuda", "cpu"]),
        // One fixed-size ViT-S session.
        "depth-anything-v2-metric-indoor-small-onnx" => Some(&["cuda", "cpu"]),
        // Qwen3 decoder (shared KV binding) and single-session classifiers.
        "qwen3guard-gen-0.6b-onnx" => Some(&["cuda", "cpu"]),
        "freepik-nsfw-image-detector-onnx" | "falconsai-nsfw-image-detection-onnx" => {
            Some(&["cuda", "cpu"])
        }
        "voice-cascade" => Some(&["cpu"]),
        _ => None,
    }
}

#[derive(Debug)]
enum LoadedModel {
    #[cfg(feature = "detect")]
    Yolo(Box<YoloAdapter>),
    #[cfg(feature = "detect")]
    DepthAnythingV2(Box<DepthAnythingAdapter>),
    #[cfg(feature = "asr")]
    SenseVoiceAsr(Box<SenseVoiceAsrAdapter>),
    #[cfg(feature = "asr")]
    FunAsrNano(Box<FunAsrNanoAdapter>),
    #[cfg(feature = "tts")]
    IndexTts(Box<IndexTtsAdapter>),
    #[cfg(feature = "tts")]
    IndexTts2(Box<IndexTts2Adapter>),
    #[cfg(feature = "tts")]
    Qwen3Tts(Box<Qwen3TtsAdapter>),
    #[cfg(feature = "embedding")]
    E5Embedding(Box<E5EmbeddingAdapter>),
    #[cfg(feature = "rerank")]
    MmarcoReranker(Box<MmarcoRerankerAdapter>),
    #[cfg(feature = "chat")]
    Qwen3Chat(Box<Qwen3ChatAdapter>),
    #[cfg(feature = "ocr")]
    UnlimitedOcr(Box<UnlimitedOcrAdapter>),
    #[cfg(feature = "ocr")]
    Ppocrv5Mobile(Box<PpocrAdapter>),
    #[cfg(feature = "moderation")]
    Qwen3Guard(Box<Qwen3GuardAdapter>),
    #[cfg(feature = "moderation")]
    NsfwVit(Box<NsfwVitAdapter>),
    #[cfg(test)]
    Test {
        cache_releases: Arc<std::sync::atomic::AtomicUsize>,
        panic_on_infer: Arc<std::sync::atomic::AtomicBool>,
    },
}

impl LoadedModel {
    // Chat models and Qwen3-TTS stream (`sink`).
    #[cfg_attr(not(any(feature = "chat", feature = "tts")), allow(unused_variables))]
    fn infer(
        &mut self,
        task: &InferenceTask,
        sink: &mut dyn FnMut(InferenceEvent) -> bool,
        text: Option<std::sync::mpsc::Receiver<TextPiece>>,
    ) -> Result<InferenceOutput> {
        if let Some(text) = text {
            #[cfg(feature = "tts")]
            if let (
                LoadedModel::Qwen3Tts(adapter),
                TaskKind::TtsSynthesize,
                InferenceInput::TtsSynthesize {
                    reference_audio, ..
                },
            ) = (&mut *self, task.kind, &task.input)
            {
                return adapter.synthesize_text_stream_with_events(
                    task.id,
                    text,
                    reference_audio.as_ref(),
                    &task.params,
                    sink,
                );
            }
            // A model that takes whole texts: wait for the end.
            let mut whole = String::new();
            let mut ended = false;
            for piece in text {
                match piece {
                    TextPiece::Text(piece) => whole.push_str(&piece),
                    TextPiece::End => {
                        ended = true;
                        break;
                    }
                }
            }
            if !ended {
                return Err(InfraError::BadRequest(
                    "the text stream was abandoned before its end".to_string(),
                ));
            }
            let mut task = task.clone();
            if let InferenceInput::TtsSynthesize { text, .. } = &mut task.input {
                *text = whole;
            }
            return self.infer(&task, sink, None);
        }
        #[cfg(test)]
        #[allow(irrefutable_let_patterns)] // a build without model categories
        if let LoadedModel::Test { panic_on_infer, .. } = self {
            if panic_on_infer.swap(false, Ordering::SeqCst) {
                panic!("intentional test executor panic");
            }
            return Ok(InferenceOutput::Accepted {
                job_id: task.id.to_string(),
            });
        }
        match (&mut *self, task.kind, &task.input) {
            #[cfg(feature = "detect")]
            (
                LoadedModel::Yolo(adapter),
                TaskKind::ObjectDetect,
                InferenceInput::ObjectDetect { image },
            ) => adapter.object_detect(image),
            #[cfg(feature = "detect")]
            (
                LoadedModel::DepthAnythingV2(adapter),
                TaskKind::DepthEstimate,
                InferenceInput::DepthEstimate { image, grid },
            ) => adapter.depth(image, *grid),
            #[cfg(feature = "ocr")]
            (
                LoadedModel::UnlimitedOcr(adapter),
                TaskKind::OcrRecognize,
                InferenceInput::OcrRecognize {
                    image,
                    documents,
                    vision_mode,
                },
            ) => adapter.ocr_recognize(image, documents, *vision_mode),
            #[cfg(feature = "ocr")]
            (
                LoadedModel::Ppocrv5Mobile(adapter),
                TaskKind::OcrLines,
                InferenceInput::OcrLines { image, max_side },
            ) => adapter.ocr_lines(image, *max_side),
            #[cfg(feature = "moderation")]
            (
                LoadedModel::Qwen3Guard(adapter),
                TaskKind::TextModerate,
                InferenceInput::TextModerate { texts },
            ) => adapter.moderate(texts),
            #[cfg(feature = "moderation")]
            (
                LoadedModel::NsfwVit(adapter),
                TaskKind::ImageNsfw,
                InferenceInput::ImageNsfw { image },
            ) => adapter.classify_file(image),
            #[cfg(feature = "asr")]
            (
                LoadedModel::SenseVoiceAsr(adapter),
                TaskKind::AsrTranscribe,
                InferenceInput::AsrTranscribe { audio },
            ) => adapter.transcribe_with_params(audio, &task.params),
            #[cfg(feature = "asr")]
            (
                LoadedModel::FunAsrNano(adapter),
                TaskKind::AsrTranscribe,
                InferenceInput::AsrTranscribe { audio },
            ) => adapter.transcribe_with_params(audio, &task.params),
            #[cfg(feature = "tts")]
            (
                LoadedModel::IndexTts(adapter),
                TaskKind::TtsSynthesize,
                InferenceInput::TtsSynthesize {
                    text,
                    reference_audio,
                },
            ) => adapter.synthesize_with_request_id(
                task.id,
                text,
                reference_audio.as_ref(),
                &task.params,
            ),
            #[cfg(feature = "tts")]
            (
                LoadedModel::IndexTts2(adapter),
                TaskKind::TtsSynthesize,
                InferenceInput::TtsSynthesize {
                    text,
                    reference_audio,
                },
            ) => adapter.synthesize(task.id, text, reference_audio.as_ref(), &task.params),
            #[cfg(feature = "tts")]
            (
                LoadedModel::Qwen3Tts(adapter),
                TaskKind::TtsSynthesize,
                InferenceInput::TtsSynthesize {
                    text,
                    reference_audio,
                },
            ) => adapter.synthesize_with_events(
                task.id,
                text,
                reference_audio.as_ref(),
                &task.params,
                sink,
            ),
            #[cfg(feature = "embedding")]
            (
                LoadedModel::E5Embedding(adapter),
                TaskKind::TextEmbed,
                InferenceInput::TextEmbed { texts, input_type },
            ) => adapter.embed(texts, *input_type),
            #[cfg(feature = "rerank")]
            (
                LoadedModel::MmarcoReranker(adapter),
                TaskKind::TextRerank,
                InferenceInput::TextRerank {
                    query,
                    documents,
                    top_n,
                },
            ) => adapter.rerank(query, documents, *top_n),
            #[cfg(feature = "chat")]
            (
                LoadedModel::Qwen3Chat(adapter),
                TaskKind::ChatComplete,
                InferenceInput::ChatComplete {
                    messages,
                    tools,
                    options,
                },
            ) => adapter.complete(messages, tools, options, sink),
            #[allow(unreachable_patterns)]
            (_, kind, _) => Err(InfraError::Unsupported(format!(
                "loaded adapter does not support task {kind:?}"
            ))),
        }
    }

    fn release_idle_cache(&mut self, model_id: &str) {
        match self {
            #[cfg(test)]
            LoadedModel::Test { cache_releases, .. } => {
                cache_releases.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            #[cfg(feature = "ocr")]
            LoadedModel::UnlimitedOcr(adapter) => {
                tracing::debug!(model_id, "releasing the idle OCR cache");
                adapter.release_idle_cache();
            }
            #[allow(unreachable_patterns)]
            _ => {
                tracing::debug!(
                    model_id,
                    "idle cache release hook reached; adapters currently keep no reusable per-request cache separate from the loaded model/session"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use local_core::{
        ArtifactKind, BackendKind, FileRef, LoadPolicy, ModelArtifact, ResourceRequirement,
        RuntimePolicy,
    };
    use std::{
        collections::BTreeMap,
        path::PathBuf,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
    };
    use tokio::time::{sleep, timeout};

    #[test]
    fn default_runtime_config_releases_cache_after_30s_and_unloads_model_after_10m() {
        let config = RuntimeManagerConfig::default();

        assert_eq!(config.cache_idle_ttl, Duration::from_secs(30));
        assert_eq!(config.model_idle_ttl, Duration::from_secs(600));
        assert_eq!(config.min_residency, Duration::from_secs(0));
    }

    #[tokio::test]
    async fn cache_release_uses_per_model_last_used_and_does_not_unload_models() {
        let runtime = RuntimeManager::new(Vec::new(), test_runtime_config(50, 500, 0));
        let due_model = "cache-due-model".to_string();
        let fresh_model = "fresh-model".to_string();
        let now = Instant::now();
        let due_releases = Arc::new(AtomicUsize::new(0));
        let fresh_releases = Arc::new(AtomicUsize::new(0));
        {
            let mut loaded = runtime.loaded.lock().await;
            loaded.insert(
                due_model.clone(),
                test_loaded_entry_with_state_and_counter(
                    now - Duration::from_millis(100),
                    ModelState::Idle,
                    due_releases.clone(),
                ),
            );
            loaded.insert(
                fresh_model.clone(),
                test_loaded_entry_with_state_and_counter(
                    now,
                    ModelState::Idle,
                    fresh_releases.clone(),
                ),
            );
        }

        runtime.maintain_idle().await.expect("maintain idle");

        let loaded = runtime.loaded_models().await;
        assert!(
            loaded.contains(&due_model),
            "30s cache release must not unload model: {loaded:?}"
        );
        assert!(
            loaded.contains(&fresh_model),
            "fresh model should remain loaded: {loaded:?}"
        );
        assert_eq!(due_releases.load(Ordering::SeqCst), 1);
        assert_eq!(fresh_releases.load(Ordering::SeqCst), 0);

        runtime.maintain_idle().await.expect("maintain idle again");
        assert_eq!(
            due_releases.load(Ordering::SeqCst),
            1,
            "cache release should only run once until the model is used again"
        );
    }

    #[tokio::test]
    async fn model_unload_uses_per_model_last_used_and_unloads_only_due_models() {
        let runtime = RuntimeManager::new(Vec::new(), test_runtime_config(50, 100, 0));
        let old_model = "old-model".to_string();
        let fresh_model = "fresh-model".to_string();
        let now = Instant::now();
        {
            let mut loaded = runtime.loaded.lock().await;
            loaded.insert(
                old_model.clone(),
                test_loaded_entry_with_state(now - Duration::from_millis(150), ModelState::Idle),
            );
            loaded.insert(
                fresh_model.clone(),
                test_loaded_entry_with_state(now - Duration::from_millis(75), ModelState::Idle),
            );
        }

        runtime.maintain_idle().await.expect("maintain idle");

        let loaded = runtime.loaded_models().await;
        assert!(
            !loaded.contains(&old_model),
            "model past model idle ttl should be unloaded: {loaded:?}"
        );
        assert!(
            loaded.contains(&fresh_model),
            "model before model idle ttl should remain loaded: {loaded:?}"
        );
    }

    #[tokio::test]
    async fn busy_models_do_not_release_cache_or_unload() {
        let runtime = RuntimeManager::new(Vec::new(), test_runtime_config(50, 100, 0));
        let busy_model = "busy-model".to_string();
        let now = Instant::now();
        let busy_releases = Arc::new(AtomicUsize::new(0));
        {
            let mut loaded = runtime.loaded.lock().await;
            loaded.insert(
                busy_model.clone(),
                test_loaded_entry_with_state_and_counter(
                    now - Duration::from_millis(150),
                    ModelState::Busy,
                    busy_releases.clone(),
                ),
            );
        }

        runtime.maintain_idle().await.expect("maintain idle");

        let loaded = runtime.loaded_models().await;
        assert!(
            loaded.contains(&busy_model),
            "busy model must not be unloaded even after both ttls: {loaded:?}"
        );
        assert_eq!(
            busy_releases.load(Ordering::SeqCst),
            0,
            "busy model cache must not be released"
        );
    }

    #[tokio::test]
    async fn idle_maintenance_loop_releases_cache_without_followup_inference() {
        let runtime = Arc::new(RuntimeManager::new(
            Vec::new(),
            test_runtime_config(20, 200, 0),
        ));
        let cache_releases = Arc::new(AtomicUsize::new(0));
        {
            let mut loaded = runtime.loaded.lock().await;
            loaded.insert(
                "idle-model".to_string(),
                test_loaded_entry_with_state_and_counter(
                    Instant::now() - Duration::from_millis(50),
                    ModelState::Idle,
                    cache_releases.clone(),
                ),
            );
        }
        let _loop = runtime
            .clone()
            .spawn_idle_maintenance_loop_with_interval(Duration::from_millis(5));

        timeout(Duration::from_secs(1), async {
            loop {
                if cache_releases.load(Ordering::SeqCst) == 1 {
                    break;
                }
                sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("idle maintenance loop should release cache promptly");
        assert!(
            runtime
                .loaded_models()
                .await
                .contains(&"idle-model".to_string()),
            "cache release ttl should not unload model"
        );
    }

    #[tokio::test]
    async fn idle_maintenance_loop_unloads_model_without_followup_inference() {
        let runtime = Arc::new(RuntimeManager::new(
            Vec::new(),
            test_runtime_config(20, 40, 0),
        ));
        {
            let mut loaded = runtime.loaded.lock().await;
            loaded.insert(
                "idle-model".to_string(),
                test_loaded_entry_with_state(
                    Instant::now() - Duration::from_millis(50),
                    ModelState::Idle,
                ),
            );
        }
        let _loop = runtime
            .clone()
            .spawn_idle_maintenance_loop_with_interval(Duration::from_millis(5));

        timeout(Duration::from_secs(1), async {
            loop {
                if runtime.loaded_models().await.is_empty() {
                    break;
                }
                sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("idle maintenance loop should unload model promptly");
    }

    #[tokio::test]
    async fn per_model_admission_serializes_same_model_but_not_unrelated_models() {
        let first = Arc::new(ModelSlot::new(1));
        let unrelated = Arc::new(ModelSlot::new(1));
        let held = first
            .admission
            .clone()
            .acquire_owned()
            .await
            .expect("first permit");

        assert!(
            timeout(
                Duration::from_millis(20),
                first.admission.clone().acquire_owned()
            )
            .await
            .is_err(),
            "same-model request must queue"
        );
        assert!(timeout(
            Duration::from_millis(20),
            unrelated.admission.clone().acquire_owned()
        )
        .await
        .expect("unrelated model must not queue")
        .is_ok());
        drop(held);
    }

    #[tokio::test]
    async fn maintenance_cannot_remove_a_slot_already_observed_by_inference() {
        let runtime = RuntimeManager::new(Vec::new(), test_runtime_config(0, 0, 0));
        let slot =
            test_loaded_entry_with_state(Instant::now() - Duration::from_secs(1), ModelState::Idle);
        runtime
            .loaded
            .lock()
            .await
            .insert("canonical".to_string(), slot.clone());
        let observed_by_inference = slot.clone();

        runtime.maintain_idle().await.expect("maintenance");

        let canonical = runtime
            .loaded
            .lock()
            .await
            .get("canonical")
            .cloned()
            .expect("observed slot must remain canonical");
        assert!(Arc::ptr_eq(&canonical, &observed_by_inference));
    }

    // Holding the entry's lock across the await is the point of the test.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn state_queries_never_wait_for_busy_entry_mutex() {
        let runtime = RuntimeManager::new(Vec::new(), RuntimeManagerConfig::default());
        let busy = test_loaded_entry_with_state(Instant::now(), ModelState::Busy);
        let unrelated = test_loaded_entry_with_state(Instant::now(), ModelState::Idle);
        {
            let mut loaded = runtime.loaded.lock().await;
            loaded.insert("busy".to_string(), busy.clone());
            loaded.insert("unrelated".to_string(), unrelated.clone());
        }
        let _busy_guard = busy.entry.lock().expect("busy entry");

        let states = timeout(Duration::from_millis(20), runtime.states())
            .await
            .expect("state query must not block");
        assert_eq!(states.get("busy"), Some(&ModelState::Busy));
        assert_eq!(states.get("unrelated"), Some(&ModelState::Idle));
        assert!(
            unrelated.admission.clone().try_acquire_owned().is_ok(),
            "heartbeat/state query must not stop unrelated admission"
        );
    }

    #[test]
    fn panic_invalidates_test_model_without_poisoning_slot() {
        let panic_on_infer = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let mut entry = LoadedEntry {
            model: LoadedModel::Test {
                cache_releases: Arc::new(AtomicUsize::new(0)),
                panic_on_infer,
            },
            loaded_at: Instant::now(),
            last_used: Instant::now(),
            last_cache_released_at: None,
            state: ModelState::Busy,
        };
        let task = InferenceTask::new(
            TaskKind::TtsSynthesize,
            None,
            InferenceInput::TtsSynthesize {
                text: "not logged".to_string(),
                reference_audio: None,
            },
        );

        let (result, panicked) =
            infer_model_catching_panic(&mut entry, &task, "test", &mut |_| true, None);
        assert!(panicked);
        assert!(result
            .expect_err("typed panic error")
            .to_string()
            .contains("panicked"));
        // The caller invalidates this entry; proving the panic was caught also
        // proves it cannot poison the canonical slot mutex.
    }

    #[test]
    fn queue_and_active_guards_decrement_on_drop() {
        let queued = Arc::new(AtomicUsize::new(0));
        let active = Arc::new(AtomicUsize::new(0));
        {
            let _queued_guard = QueuedGuard::new(queued.clone());
            let _active_guard = ActiveGuard::new(active.clone());
            assert_eq!(queued.load(Ordering::Relaxed), 1);
            assert_eq!(active.load(Ordering::Relaxed), 1);
        }
        assert_eq!(queued.load(Ordering::Relaxed), 0);
        assert_eq!(active.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn disabled_indextts_model_is_gated_before_artifact_loading() {
        let runtime = RuntimeManager::new(
            vec![index_tts_spec(false, PathBuf::from("definitely-missing"))],
            RuntimeManagerConfig::default(),
        );
        let task = InferenceTask::new(
            TaskKind::TtsSynthesize,
            Some("indextts-test".to_string()),
            InferenceInput::TtsSynthesize {
                text: "hello".to_string(),
                reference_audio: Some(FileRef::local("ref.wav")),
            },
        );

        let err = runtime.infer(task).await.expect_err("disabled model");

        assert!(err.to_string().contains("model is disabled"), "{err}");
        assert!(runtime.loaded_models().await.is_empty());
    }

    #[cfg(feature = "tts")]
    #[tokio::test]
    async fn enabled_indextts_reports_missing_local_artifacts_clearly() {
        let runtime = RuntimeManager::new(
            vec![index_tts_spec(true, PathBuf::from("definitely-missing"))],
            RuntimeManagerConfig::default(),
        );
        let task = InferenceTask::new(
            TaskKind::TtsSynthesize,
            Some("indextts-test".to_string()),
            InferenceInput::TtsSynthesize {
                text: "hello".to_string(),
                reference_audio: Some(FileRef::local("ref.wav")),
            },
        );

        let err = runtime.infer(task).await.expect_err("missing artifacts");

        assert!(
            err.to_string()
                .contains("IndexTTS artifact root is not a directory"),
            "{err}"
        );
    }

    #[test]
    fn effective_provider_order_rewrites_only_runtime_clone_for_known_model() {
        let spec = test_spec(
            "yolo11n.onnx",
            AdapterKind::Yolo,
            true,
            PathBuf::from("missing"),
        );

        let effective = effective_load_spec_with_availability(
            &spec,
            RuntimeProviderAvailability {
                cuda: true,
                directml: true,
                tensorrt: true,
            },
        );

        assert_eq!(spec.runtime.provider_order, vec!["cpu".to_string()]);
        assert_eq!(
            effective.runtime.provider_order,
            vec!["cuda".to_string(), "dml".to_string(), "cpu".to_string()]
        );
    }

    #[test]
    fn effective_provider_order_preserves_explicit_non_default_order() {
        let mut spec = test_spec(
            "sensevoice-small-onnx",
            AdapterKind::SenseVoiceAsr,
            true,
            PathBuf::from("missing"),
        );
        spec.runtime.provider_order = vec!["cuda".to_string(), "cpu".to_string()];

        let effective = effective_load_spec_with_availability(
            &spec,
            RuntimeProviderAvailability {
                cuda: true,
                directml: true,
                tensorrt: true,
            },
        );

        assert_eq!(
            effective.runtime.provider_order,
            spec.runtime.provider_order
        );
    }

    #[test]
    fn effective_provider_order_filters_unavailable_cuda_before_loading() {
        let mut spec = test_spec(
            "indextts-1.5-onnx",
            AdapterKind::IndexTts,
            true,
            PathBuf::from("missing"),
        );
        spec.runtime.provider_order = vec!["cuda".to_string(), "cpu".to_string()];

        let effective = effective_load_spec_with_availability(
            &spec,
            RuntimeProviderAvailability {
                cuda: false,
                directml: false,
                tensorrt: false,
            },
        );

        assert_eq!(effective.runtime.provider_order, vec!["cpu".to_string()]);
        assert_eq!(
            spec.runtime.provider_order,
            vec!["cuda".to_string(), "cpu".to_string()]
        );
    }

    #[test]
    fn effective_provider_order_preserves_cuda_when_available() {
        for (model_id, adapter) in [
            ("yolo11n.onnx", AdapterKind::Yolo),
            ("sensevoice-small-onnx", AdapterKind::SenseVoiceAsr),
            ("indextts-1.5-onnx", AdapterKind::IndexTts),
        ] {
            let mut spec = test_spec(model_id, adapter, true, PathBuf::from("missing"));
            spec.runtime.provider_order = vec!["cuda".to_string(), "cpu".to_string()];

            let effective = effective_load_spec_with_availability(
                &spec,
                RuntimeProviderAvailability {
                    cuda: true,
                    directml: false,
                    tensorrt: false,
                },
            );

            assert_eq!(
                effective.runtime.provider_order,
                vec!["cuda".to_string(), "cpu".to_string()],
                "model {model_id}"
            );
        }
    }

    #[test]
    fn effective_provider_order_is_model_specific_and_conservative() {
        let mut sensevoice = test_spec(
            "sensevoice-small-onnx",
            AdapterKind::SenseVoiceAsr,
            true,
            PathBuf::from("missing"),
        );
        let mut indextts = test_spec(
            "indextts-1.5-onnx",
            AdapterKind::IndexTts,
            true,
            PathBuf::from("missing"),
        );
        let availability = RuntimeProviderAvailability {
            cuda: true,
            directml: true,
            tensorrt: true,
        };
        sensevoice.runtime.provider_order = vec!["cuda".to_string(), "cpu".to_string()];
        indextts.runtime.provider_order = vec!["cuda".to_string(), "cpu".to_string()];

        assert_eq!(
            effective_load_spec_with_availability(&sensevoice, availability)
                .runtime
                .provider_order,
            vec!["cuda".to_string(), "cpu".to_string()]
        );
        assert_eq!(
            effective_load_spec_with_availability(&indextts, availability)
                .runtime
                .provider_order,
            vec!["cuda".to_string(), "cpu".to_string()]
        );
    }

    fn index_tts_spec(enabled: bool, path: PathBuf) -> ModelSpec {
        test_spec("indextts-test", AdapterKind::IndexTts, enabled, path)
    }

    fn test_runtime_config(
        cache_idle_ttl_ms: u64,
        model_idle_ttl_ms: u64,
        min_residency_ms: u64,
    ) -> RuntimeManagerConfig {
        RuntimeManagerConfig {
            cache_idle_ttl: Duration::from_millis(cache_idle_ttl_ms),
            model_idle_ttl: Duration::from_millis(model_idle_ttl_ms),
            min_residency: Duration::from_millis(min_residency_ms),
            memory_pressure_threshold: 0.85,
        }
    }

    fn test_loaded_entry_with_state(last_used: Instant, state: ModelState) -> Arc<ModelSlot> {
        test_loaded_entry_with_state_and_counter(last_used, state, Arc::new(AtomicUsize::new(0)))
    }

    #[tokio::test]
    async fn gpu_room_takes_the_least_recent_idle_evictable_model() {
        let spec = |id: &str, evictable: bool, pin: bool| {
            let mut spec = test_spec(id, AdapterKind::Yolo, true, PathBuf::from("unused"));
            spec.load_policy.evictable = evictable;
            spec.load_policy.pin = pin;
            spec
        };
        let runtime = RuntimeManager::new(
            vec![
                spec("old", true, false),
                spec("newer", true, false),
                spec("busy", true, false),
                spec("pinned", true, true),
                spec("kept", false, false),
                spec("asking", true, false),
            ],
            test_runtime_config(50, 500, 0),
        );
        let now = Instant::now();
        let entry = |age_ms: u64, state: ModelState| {
            test_loaded_entry_with_state_and_counter(
                now - Duration::from_millis(age_ms),
                state,
                Arc::new(AtomicUsize::new(0)),
            )
        };
        {
            let mut loaded = runtime.loaded.lock().await;
            loaded.insert("old".to_string(), entry(500, ModelState::Idle));
            loaded.insert("newer".to_string(), entry(100, ModelState::Idle));
            loaded.insert("busy".to_string(), entry(900, ModelState::Busy));
            loaded.insert("pinned".to_string(), entry(950, ModelState::Idle));
            loaded.insert("kept".to_string(), entry(990, ModelState::Idle));
            loaded.insert("asking".to_string(), entry(999, ModelState::Idle));
        }
        // Oldest first, never the busy, pinned, non-evictable or asking model.
        let first = runtime
            .take_least_recent_idle("asking")
            .await
            .map(|(id, _)| id);
        assert_eq!(first.as_deref(), Some("old"));
        let second = runtime
            .take_least_recent_idle("asking")
            .await
            .map(|(id, _)| id);
        assert_eq!(second.as_deref(), Some("newer"));
        assert!(runtime.take_least_recent_idle("asking").await.is_none());
        // The evicted slots stay (empty) and reload on their next request.
        let loaded = runtime.loaded_models().await;
        assert!(!loaded.contains(&"old".to_string()) && loaded.contains(&"busy".to_string()));
    }

    #[test]
    fn a_task_without_a_model_gets_the_first_by_id() {
        let spec = |id: &str| test_spec(id, AdapterKind::Yolo, true, PathBuf::from("unused"));
        let specs = ["zeta", "alpha", "mid"].map(spec).to_vec();
        let task = InferenceTask::new(
            TaskKind::ObjectDetect,
            None,
            InferenceInput::ObjectDetect {
                image: FileRef::local("/tmp/x.jpg"),
            },
        );
        for _ in 0..20 {
            // A new map each time: HashMap order differs between instances.
            let runtime = RuntimeManager::new(specs.clone(), RuntimeManagerConfig::default());
            assert_eq!(runtime.resolve_spec(&task).unwrap().id, "alpha");
        }
    }

    #[test]
    fn gpu_out_of_memory_errors_are_recognized() {
        let arena = InfraError::Backend(
            "Non-zero status code returned while running Einsum node. Status Message: \
             BFCArena::AllocateRawInternal Failed to allocate memory for requested buffer"
                .to_string(),
        );
        assert!(is_gpu_out_of_memory(&arena));
        assert!(is_gpu_out_of_memory(&InfraError::Backend(
            "CUDA failure 2: out of memory".into()
        )));
        assert!(!is_gpu_out_of_memory(&InfraError::BadRequest(
            "no pages".into()
        )));
    }

    fn test_loaded_entry_with_state_and_counter(
        last_used: Instant,
        state: ModelState,
        cache_releases: Arc<AtomicUsize>,
    ) -> Arc<ModelSlot> {
        Arc::new(ModelSlot {
            entry: StdMutex::new(Some(LoadedEntry {
                model: LoadedModel::Test {
                    cache_releases,
                    panic_on_infer: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                },
                loaded_at: last_used,
                last_used,
                last_cache_released_at: None,
                state,
            })),
            admission: Arc::new(Semaphore::new(1)),
        })
    }

    fn test_spec(id: &str, adapter: AdapterKind, enabled: bool, path: PathBuf) -> ModelSpec {
        let task_kinds = match adapter {
            AdapterKind::Yolo => vec![TaskKind::ObjectDetect],
            AdapterKind::SenseVoiceAsr | AdapterKind::FunAsrNano => vec![TaskKind::AsrTranscribe],
            AdapterKind::IndexTts | AdapterKind::IndexTts2 | AdapterKind::Qwen3Tts => {
                vec![TaskKind::TtsSynthesize]
            }
            AdapterKind::E5Embedding => vec![TaskKind::TextEmbed],
            AdapterKind::MmarcoReranker => vec![TaskKind::TextRerank],
            AdapterKind::Qwen3Chat => vec![TaskKind::ChatComplete],
            AdapterKind::UnlimitedOcr => vec![TaskKind::OcrRecognize],
            AdapterKind::Ppocrv5Mobile => vec![TaskKind::OcrLines],
            AdapterKind::DepthAnythingV2 => vec![TaskKind::DepthEstimate],
            AdapterKind::Qwen3Guard => vec![TaskKind::TextModerate],
            AdapterKind::NsfwVit => vec![TaskKind::ImageNsfw],
            AdapterKind::VoiceCascade => vec![TaskKind::VoiceRealtime],
        };
        ModelSpec {
            id: id.to_string(),
            name: format!("{id} Test"),
            enabled,
            task_kinds,
            adapter,
            backend: BackendKind::Ort,
            artifacts: vec![ModelArtifact {
                kind: ArtifactKind::Local,
                path,
                source_path: None,
                sha256: None,
                size: None,
                url: None,
                repo_id: None,
                revision: None,
                files: Vec::new(),
                allow_patterns: Vec::new(),
                metadata: BTreeMap::new(),
            }],
            runtime: RuntimePolicy {
                provider_order: vec!["cpu".to_string()],
                max_concurrency: 1,
                idle_ttl_sec: 300,
            },
            resources: ResourceRequirement::default(),
            load_policy: LoadPolicy::default(),
            metadata: BTreeMap::new(),
        }
    }
}
