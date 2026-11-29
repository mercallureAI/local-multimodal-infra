use async_trait::async_trait;
use axum::{
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, Path as AxumPath, Query, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use chrono::Utc;
use hmac::{Hmac, Mac};
use local_api_mcp_admin::{AdminApi, AdminApiState};
use local_api_mcp_infer::{InferenceApi, InferenceApiState};
use local_api_openai::{OpenAiApi, OpenAiApiState};
use local_core::{
    AssetKind, AssetListQuery, AssetRecord, AssetSignItem, AssetSignRequest, AssetSignResponse,
    AssetSignedUrl, AssetUrlOperation, CreateTaskRequest, DownloadModelResponse, DownloadState,
    FileRef, GenericTaskResult, GenericTaskState, InferenceEvent, InferenceInput, InferenceOutput,
    InferenceTask, JobState, ModelDownloadStatus, ModelInfo, ModelSpec, NodeStatus,
    StartTaskRequest, TaskStatus, TaskUploadSlot, WaitTaskRequest, WorkerHeartbeat,
    WorkerRegistration, WorkerRegistrationResponse, CONTROLLER_INSTANCE_FILE,
};
use local_error::{InfraError, Result};
use local_files::{asset_uri, normalize_asset_path, parse_asset_uri, AssetsStore};
use local_model_store::SqliteModelStore;
use local_registry::ModelRegistry;
use local_scheduler::Scheduler;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    sync::Arc,
    time::Duration,
};
use tokio::sync::{Mutex, RwLock};
use uuid::Uuid;

mod realtime;
mod standard_mcp;

type HmacSha256 = Hmac<Sha256>;

const WORKER_TOKEN_HEADER: &str = "x-local-worker-token";
const DEFAULT_UPLOAD_URL_TTL_SECS: i64 = 900;
const DEFAULT_ASSET_URL_TTL_SECS: i64 = 600;
const DEFAULT_MATERIAL_ASSET_TTL_SECS: i64 = 10 * 60;
const DEFAULT_ARTIFACT_ASSET_TTL_SECS: i64 = 24 * 60 * 60;
const DEFAULT_ASSET_CLEANUP_INTERVAL: Duration = Duration::from_secs(5 * 60);
const MATERIAL_FAST_HASH_MAX_BYTES: u64 = 100 * 1024 * 1024;
/// Default largest upload (4 GiB): hours of compressed audio, or a long WAV.
pub const DEFAULT_MAX_UPLOAD_BYTES: u64 = 4 * 1024 * 1024 * 1024;

#[derive(Clone)]
pub struct ControllerState {
    registry: ModelRegistry,
    nodes: Arc<RwLock<BTreeMap<String, NodeStatus>>>,
    worker_session_tokens: Arc<RwLock<BTreeMap<String, String>>>,
    generic_tasks: Arc<RwLock<BTreeMap<String, TaskStatus>>>,
    scheduler: Scheduler,
    http: reqwest::Client,
    store: Option<SqliteModelStore>,
    worker_registration_token: Option<String>,
    public_base_url: String,
    data_dir: PathBuf,
    assets: AssetsStore,
    upload_secret: String,
    admin_token: Option<String>,
    mcp_infer_tokens: Vec<String>,
    model_downloads: Arc<Mutex<HashSet<String>>>,
    max_upload_bytes: u64,
    /// Written to [`CONTROLLER_INSTANCE_FILE`] in the data directory, for
    /// workers to tell whether they share it.
    instance_id: String,
}

#[derive(Debug, Clone)]
pub struct ControllerOptions {
    pub worker_registration_token: Option<String>,
    pub public_base_url: String,
    pub data_dir: PathBuf,
    pub upload_signing_secret: Option<String>,
    pub admin_token: Option<String>,
    pub mcp_infer_tokens: Vec<String>,
    pub asset_cleanup_interval: Option<Duration>,
    /// The largest file a signed upload URL accepts.
    pub max_upload_bytes: u64,
}

impl Default for ControllerOptions {
    fn default() -> Self {
        Self {
            worker_registration_token: None,
            public_base_url: "http://127.0.0.1:17890".to_string(),
            data_dir: PathBuf::from("workdir/data"),
            upload_signing_secret: None,
            admin_token: None,
            mcp_infer_tokens: Vec::new(),
            asset_cleanup_interval: Some(DEFAULT_ASSET_CLEANUP_INTERVAL),
            max_upload_bytes: DEFAULT_MAX_UPLOAD_BYTES,
        }
    }
}

fn start_asset_cleanup_loop(assets: AssetsStore, interval: Duration) {
    if interval.is_zero() {
        tracing::warn!("asset cleanup loop disabled because interval is zero");
        return;
    }
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        tracing::warn!("asset cleanup loop not started because no Tokio runtime is active");
        return;
    };
    handle.spawn(async move {
        loop {
            tokio::time::sleep(interval).await;
            if let Err(err) = assets.cleanup_expired() {
                tracing::warn!(error = %err, "background asset cleanup failed");
            }
        }
    });
}

impl ControllerState {
    pub fn new(registry: ModelRegistry) -> Self {
        Self::new_with_options(registry, None, ControllerOptions::default())
    }

    pub fn with_store(registry: ModelRegistry, store: SqliteModelStore) -> Self {
        Self::new_with_options(registry, Some(store), ControllerOptions::default())
    }

    pub fn with_store_options(
        registry: ModelRegistry,
        store: SqliteModelStore,
        options: ControllerOptions,
    ) -> Self {
        Self::new_with_options(registry, Some(store), options)
    }

    pub fn new_with_options(
        registry: ModelRegistry,
        store: Option<SqliteModelStore>,
        options: ControllerOptions,
    ) -> Self {
        let upload_secret = options.upload_signing_secret.clone().unwrap_or_else(|| {
            format!(
                "{}{}",
                Uuid::new_v4().as_simple(),
                Uuid::new_v4().as_simple()
            )
        });
        let assets = AssetsStore::new(options.data_dir.clone());
        let instance_id = Uuid::new_v4().as_simple().to_string();
        if let Err(err) = assets.cleanup_expired() {
            tracing::warn!(error = %err, "initial asset cleanup failed");
        }
        if let Some(interval) = options.asset_cleanup_interval {
            start_asset_cleanup_loop(assets.clone(), interval);
        }
        Self {
            registry,
            nodes: Arc::new(RwLock::new(BTreeMap::new())),
            worker_session_tokens: Arc::new(RwLock::new(BTreeMap::new())),
            generic_tasks: Arc::new(RwLock::new(BTreeMap::new())),
            scheduler: Scheduler,
            http: reqwest::Client::new(),
            store,
            worker_registration_token: options.worker_registration_token,
            public_base_url: options.public_base_url,
            data_dir: options.data_dir,
            assets,
            upload_secret,
            admin_token: options.admin_token,
            mcp_infer_tokens: options.mcp_infer_tokens,
            model_downloads: Arc::new(Mutex::new(HashSet::new())),
            max_upload_bytes: options.max_upload_bytes,
            instance_id,
        }
    }

    async fn model_info(&self, spec: ModelSpec) -> Result<ModelInfo> {
        let mut status = match &self.store {
            Some(store) => store.model_download_status(&spec)?,
            None => ModelDownloadStatus {
                model_id: spec.id.clone(),
                downloaded: false,
                state: DownloadState::NotStarted,
                artifacts: Vec::new(),
                updated_at: None,
            },
        };
        if self.model_downloads.lock().await.contains(&spec.id) {
            status.downloaded = false;
            status.state = DownloadState::Downloading;
        }
        Ok(ModelInfo {
            spec,
            downloaded: status.downloaded,
            download_state: status.state,
        })
    }

    pub fn app(self) -> Router {
        let admin_service: Arc<dyn AdminApi> = Arc::new(self.clone());
        let infer_service: Arc<dyn InferenceApi> = Arc::new(self.clone());
        let openai_service: Arc<dyn OpenAiApi> = Arc::new(self.clone());
        let admin_auth = standard_mcp::ApiAuth::Required {
            tokens: self.admin_token.clone().into_iter().collect(),
            header_name: "x-local-admin-token",
            missing_configuration: true,
        };
        let infer_auth = standard_mcp::ApiAuth::inference(&self.mcp_infer_tokens);
        let admin = local_api_mcp_admin::router(AdminApiState {
            service: admin_service,
        })
        .layer(axum::middleware::from_fn_with_state(
            admin_auth.clone(),
            standard_mcp::authorize_api,
        ));
        // Listing every asset is admin work; signing one is what the
        // inference catalog's sign_assets does. Neither is open: any asset
        // a listing names could be signed and downloaded.
        let asset_admin = Router::new()
            .route("/assets", get(list_assets))
            .route_layer(axum::middleware::from_fn_with_state(
                admin_auth,
                standard_mcp::authorize_api,
            ))
            .with_state(self.clone());
        let asset_sign = Router::new()
            .route("/assets/sign", post(sign_assets))
            .route_layer(axum::middleware::from_fn_with_state(
                infer_auth.clone(),
                standard_mcp::authorize_api,
            ))
            .with_state(self.clone());
        let infer = local_api_mcp_infer::router(InferenceApiState {
            service: infer_service,
        })
        .layer(axum::middleware::from_fn_with_state(
            infer_auth.clone(),
            standard_mcp::authorize_api,
        ));
        let openai_models = local_api_openai::models_router(OpenAiApiState {
            service: openai_service.clone(),
        });
        let openai_inference = local_api_openai::inference_router(OpenAiApiState {
            service: openai_service,
        })
        .route_layer(axum::middleware::from_fn_with_state(
            infer_auth.clone(),
            standard_mcp::authorize_api,
        ));
        let realtime = Router::new()
            .route("/v1/realtime", get(realtime::realtime))
            .route("/v1/inferences", get(recent_inferences))
            .route(
                "/v1/ocr/lines",
                post(ocr_lines).layer(DefaultBodyLimit::max(DIRECT_IMAGE_MAX_BYTES)),
            )
            .route(
                "/v1/detect/objects",
                post(detect_objects).layer(DefaultBodyLimit::max(DIRECT_IMAGE_MAX_BYTES)),
            )
            .route(
                "/v1/depth",
                post(depth_map).layer(DefaultBodyLimit::max(DIRECT_IMAGE_MAX_BYTES)),
            )
            .route_layer(axum::middleware::from_fn_with_state(
                infer_auth,
                standard_mcp::authorize_api,
            ))
            .with_state(self.clone());
        Router::new()
            .route("/health", get(health))
            .route("/internal/workers/register", post(register_worker))
            .route("/internal/workers/heartbeat", post(worker_heartbeat))
            .route(
                "/internal/files",
                get(worker_file_download).post(worker_file_upload),
            )
            .route("/files/upload/:task_id/:slot", post(upload_task_file))
            .route(
                "/assets/:kind/*path",
                post(upload_asset).get(download_asset).delete(delete_asset),
            )
            .with_state(self)
            .merge(admin)
            .merge(asset_admin)
            .merge(asset_sign)
            .merge(infer)
            .merge(openai_models)
            .merge(openai_inference)
            .merge(realtime)
    }

    pub async fn register_worker(
        &self,
        mut registration: WorkerRegistration,
    ) -> Result<WorkerRegistrationResponse> {
        if let Some(expected) = &self.worker_registration_token {
            if registration.registration_token.as_deref() != Some(expected.as_str()) {
                return Err(InfraError::BadRequest(
                    "invalid worker registration token".to_string(),
                ));
            }
        }
        registration.registration_token = None;
        // For the worker to tell whether it shares this data directory (one
        // that does not exist yet holds no task files to share).
        if self.data_dir.is_dir() {
            if let Err(err) = fs::write(
                self.data_dir.join(CONTROLLER_INSTANCE_FILE),
                &self.instance_id,
            ) {
                tracing::warn!(error = %err, "could not write the controller instance file; workers will fetch task files over HTTP");
            }
        }
        let session_token = Uuid::new_v4().to_string();
        let status = NodeStatus {
            registration: registration.clone(),
            last_heartbeat_at: Utc::now(),
            loaded_models: Vec::new(),
            queued_jobs: 0,
        };
        self.nodes
            .write()
            .await
            .insert(registration.node_id.clone(), status.clone());
        self.worker_session_tokens
            .write()
            .await
            .insert(registration.node_id.clone(), session_token.clone());
        if let Some(store) = &self.store {
            store.record_worker_auth(&status, Some(&sha256_hex(session_token.as_bytes())))?;
        }
        Ok(WorkerRegistrationResponse {
            status,
            session_token,
            controller_data_dir: Some(absolute_path(&self.data_dir)),
            controller_instance: Some(self.instance_id.clone()),
        })
    }

    pub async fn heartbeat(
        &self,
        token: Option<&str>,
        heartbeat: WorkerHeartbeat,
    ) -> Result<NodeStatus> {
        self.validate_worker_session(&heartbeat.node_id, token)
            .await?;
        let mut nodes = self.nodes.write().await;
        let status = nodes.get_mut(&heartbeat.node_id).ok_or_else(|| {
            InfraError::NotFound(format!("worker `{}` is not registered", heartbeat.node_id))
        })?;
        status.last_heartbeat_at = Utc::now();
        status.registration.resources = heartbeat.resources;
        status.loaded_models = heartbeat.loaded_models;
        status.queued_jobs = heartbeat.queued_jobs;
        let status = status.clone();
        if let Some(store) = &self.store {
            store.record_worker(&status)?;
        }
        Ok(status)
    }

    /// Whether `headers` carry a registered worker's session token.
    async fn is_worker(&self, headers: &HeaderMap) -> bool {
        let Some(token) = headers
            .get(WORKER_TOKEN_HEADER)
            .and_then(|value| value.to_str().ok())
        else {
            return false;
        };
        self.worker_session_tokens
            .read()
            .await
            .values()
            .any(|expected| expected == token)
    }

    async fn validate_worker_session(&self, node_id: &str, token: Option<&str>) -> Result<()> {
        let expected = self
            .worker_session_tokens
            .read()
            .await
            .get(node_id)
            .cloned()
            .ok_or_else(|| {
                InfraError::BadRequest(format!("worker `{node_id}` is not registered"))
            })?;
        if token != Some(expected.as_str()) {
            return Err(InfraError::BadRequest(
                "invalid worker session token".to_string(),
            ));
        }
        Ok(())
    }

    /// The worker that serves `task`'s model: its base URL and session token,
    /// and the model (chosen here when the task names none).
    async fn select_worker(
        &self,
        model_id: Option<&str>,
        kind: local_core::TaskKind,
    ) -> Result<(String, String, String)> {
        let models = if let Some(model_id) = model_id {
            let model = self.registry.get(model_id).await.ok_or_else(|| {
                InfraError::ModelNotConfigured {
                    model_id: model_id.to_string(),
                    reason: "model is not registered".to_string(),
                }
            })?;
            if !model.task_kinds.contains(&kind) {
                return Err(InfraError::BadRequest(format!(
                    "model `{model_id}` does not do {kind:?}"
                )));
            }
            vec![model]
        } else {
            self.registry
                .enabled_for_task(kind)
                .await
                .into_iter()
                .filter(local_core::ModelSpec::auto_selectable)
                .collect()
        };
        let model = models.into_iter().find(|m| m.enabled).ok_or_else(|| {
            InfraError::ModelNotConfigured {
                model_id: model_id.unwrap_or("<auto>").to_string(),
                reason: "no enabled model available for task".to_string(),
            }
        })?;
        let nodes = self
            .nodes
            .read()
            .await
            .values()
            .cloned()
            .collect::<Vec<_>>();
        let worker = self.scheduler.select_worker(&model, &nodes).ok_or_else(|| InfraError::Unsupported("no registered worker can serve the requested model; controller does not load models".to_string()))?;
        let worker_token = self
            .worker_session_tokens
            .read()
            .await
            .get(&worker.registration.node_id)
            .cloned()
            .ok_or_else(|| {
                InfraError::Backend("selected worker has no session token".to_string())
            })?;
        Ok((
            worker
                .registration
                .base_url
                .trim_end_matches('/')
                .to_string(),
            worker_token,
            model.id,
        ))
    }

    /// Forwards `task` to its worker's streaming endpoint; events arrive on
    /// the returned receiver, the last being `output` or `error`. Dropping
    /// the receiver closes the worker connection, which stops the inference.
    async fn forward_to_worker_stream(
        &self,
        mut task: InferenceTask,
    ) -> Result<tokio::sync::mpsc::Receiver<InferenceEvent>> {
        absolute_input_paths(&mut task);
        if let Some(store) = &self.store {
            store.record_job_state(&task, JobState::Queued, None, None)?;
        }
        let (worker_base_url, worker_token, model_id) = self
            .select_worker(task.model_id.as_deref(), task.kind)
            .await?;
        // The worker runs the model chosen here, not one of its own choosing.
        task.model_id.get_or_insert(model_id);
        if let Some(store) = &self.store {
            store.record_job_state(&task, JobState::Running, None, None)?;
        }
        let mut response = self
            .http
            .post(format!("{worker_base_url}/internal/infer_stream"))
            .header(WORKER_TOKEN_HEADER, worker_token)
            .json(&task)
            .send()
            .await
            .map_err(forward_error)?;
        if !response.status().is_success() {
            let text = response
                .text()
                .await
                .unwrap_or_else(|_| "<empty worker error>".to_string());
            let err = InfraError::Backend(format!("worker returned non-success response: {text}"));
            if let Some(store) = &self.store {
                store.record_job_state(&task, JobState::Failed, None, Some(&err.to_string()))?;
            }
            return Err(err);
        }
        let (events, receiver) = tokio::sync::mpsc::channel(64);
        let store = self.store.clone();
        tokio::spawn(async move {
            let mut buffer = Vec::new();
            let mut outcome: Option<std::result::Result<InferenceOutput, String>> = None;
            'read: loop {
                match response.chunk().await {
                    Ok(Some(bytes)) => {
                        buffer.extend_from_slice(&bytes);
                        while let Some(end) = buffer.iter().position(|b| *b == b'\n') {
                            let line = buffer.drain(..=end).collect::<Vec<_>>();
                            if line.iter().all(u8::is_ascii_whitespace) {
                                continue;
                            }
                            let event = serde_json::from_slice::<InferenceEvent>(&line)
                                .unwrap_or_else(|err| InferenceEvent::Error {
                                    message: format!("decode worker event: {err}"),
                                });
                            match &event {
                                InferenceEvent::Output { output } => {
                                    outcome = Some(Ok(output.clone()))
                                }
                                InferenceEvent::Error { message } => {
                                    outcome = Some(Err(message.clone()))
                                }
                                _ => {}
                            }
                            if events.send(event).await.is_err() {
                                outcome.get_or_insert(Err("client went away".to_string()));
                                break 'read;
                            }
                        }
                    }
                    Ok(None) => break,
                    Err(err) => {
                        let message = format!("read worker event stream: {err}");
                        let _ = events
                            .send(InferenceEvent::Error {
                                message: message.clone(),
                            })
                            .await;
                        outcome = Some(Err(message));
                        break;
                    }
                }
            }
            if let Some(store) = store {
                let recorded = match outcome {
                    Some(Ok(output)) => {
                        store.record_job_state(&task, JobState::Succeeded, Some(&output), None)
                    }
                    Some(Err(message)) => {
                        store.record_job_state(&task, JobState::Failed, None, Some(&message))
                    }
                    None => store.record_job_state(
                        &task,
                        JobState::Failed,
                        None,
                        Some("worker stream ended without a result"),
                    ),
                };
                if let Err(err) = recorded {
                    tracing::warn!(error = %err, "record streaming job state failed");
                }
            }
        });
        Ok(receiver)
    }

    async fn forward_to_worker(&self, task: InferenceTask) -> Result<InferenceOutput> {
        self.forward_to_worker_as(task, false).await
    }

    /// As [`Self::forward_to_worker`]; `direct` for the direct frame
    /// endpoints: no job rows (frame after frame, they would pile up), and
    /// the worker's verdict on a bad frame answered as a bad request (their
    /// adapters raise it for the input only).
    async fn forward_to_worker_as(
        &self,
        mut task: InferenceTask,
        direct: bool,
    ) -> Result<InferenceOutput> {
        absolute_input_paths(&mut task);
        let total_started = std::time::Instant::now();
        let request_id = task.id;
        let store = self.store.as_ref().filter(|_| !direct);
        if let Some(store) = store {
            store.record_job_state(&task, JobState::Queued, None, None)?;
        }
        let (worker_base_url, worker_token, model_id) = self
            .select_worker(task.model_id.as_deref(), task.kind)
            .await?;
        // The worker runs the model chosen here, not one of its own choosing.
        task.model_id.get_or_insert(model_id);
        let schedule_ms = total_started.elapsed().as_millis() as u64;
        if let Some(store) = store {
            store.record_job_state(&task, JobState::Running, None, None)?;
        }
        let url = format!("{worker_base_url}/internal/infer");
        let http_started = std::time::Instant::now();
        let response = self
            .http
            .post(url)
            .header(WORKER_TOKEN_HEADER, worker_token)
            .json(&task)
            .send()
            .await
            .map_err(forward_error)?;
        let worker_response_headers_ms = http_started.elapsed().as_millis() as u64;
        if !response.status().is_success() {
            let status = response.status();
            let text = response
                .text()
                .await
                .unwrap_or_else(|_| "<empty worker error>".to_string());
            let err = if direct && status == reqwest::StatusCode::BAD_REQUEST {
                // The frame is at fault (the worker says why).
                let message = serde_json::from_str::<Value>(&text)
                    .ok()
                    .and_then(|body| body["error"].as_str().map(str::to_string))
                    .unwrap_or(text);
                InfraError::BadRequest(
                    message
                        .strip_prefix("bad request: ")
                        .map(str::to_string)
                        .unwrap_or(message),
                )
            } else {
                InfraError::Backend(format!("worker returned non-success response: {text}"))
            };
            if let Some(store) = store {
                store.record_job_state(&task, JobState::Failed, None, Some(&err.to_string()))?;
            }
            return Err(err);
        }
        let body_started = std::time::Instant::now();
        let output = response
            .json::<InferenceOutput>()
            .await
            .map_err(|e| InfraError::Backend(format!("decode worker inference response: {e}")))?;
        let response_body_decode_ms = body_started.elapsed().as_millis() as u64;
        if let Some(store) = store {
            store.record_job_state(&task, JobState::Succeeded, Some(&output), None)?;
        }
        tracing::info!(
            request_id = %request_id,
            schedule_ms,
            worker_response_headers_ms,
            response_body_decode_ms,
            total_ms = total_started.elapsed().as_millis() as u64,
            "controller worker dispatch completed"
        );
        Ok(output)
    }

    async fn create_generic_task(&self, request: CreateTaskRequest) -> Result<TaskStatus> {
        if request.task_kind == local_core::TaskKind::OcrRecognize {
            // Fail now rather than after the uploads.
            local_core::OcrMode::parse(request.params.get("mode"))
                .map_err(InfraError::BadRequest)?;
            local_core::OcrVisionMode::parse(request.params.get("vision_mode"))
                .map_err(InfraError::BadRequest)?;
        }
        let task_id = Uuid::new_v4().to_string();
        let expires_at = Utc::now() + chrono::Duration::seconds(DEFAULT_UPLOAD_URL_TTL_SECS);
        // Two files of one task never share a stored name: sanitizing makes
        // names equal (non-ASCII becomes `_`, folders are dropped), and equal
        // names would be one asset, the later upload replacing the earlier.
        let mut used_names = HashSet::new();
        let uploads = request
            .files
            .iter()
            .enumerate()
            .map(|(idx, file)| {
                let slot = safe_slot(file.role.as_deref().unwrap_or(&file.name), idx);
                let mut file_name = safe_filename(&file.name);
                while !used_names.insert(file_name.clone()) {
                    file_name = format!("{idx}-{file_name}");
                }
                let asset_path = format!("tasks/{task_id}/inputs/{file_name}");
                let asset_uri = file
                    .asset_uri
                    .clone()
                    .unwrap_or_else(|| asset_uri(AssetKind::Material, &asset_path));
                let upload_url = if file.asset_uri.is_some() {
                    String::new()
                } else {
                    self.asset_upload_url(AssetKind::Material, &asset_path, file.mime.as_deref())
                };
                TaskUploadSlot {
                    slot,
                    file_name,
                    mime: file.mime.clone(),
                    role: file.role.clone(),
                    required: file.required,
                    upload_url,
                    asset_uri: Some(asset_uri),
                    expires_at,
                    uploaded: file.asset_uri.is_some(),
                    path: None,
                    uploaded_at: None,
                }
            })
            .collect::<Vec<_>>();
        let state = if uploads.iter().any(|slot| slot.required && !slot.uploaded) {
            GenericTaskState::WaitingForUploads
        } else {
            GenericTaskState::Ready
        };
        let now = Utc::now();
        let status = TaskStatus {
            task_id: task_id.clone(),
            task_kind: request.task_kind,
            model_id: request.effective_model_id(),
            state,
            uploads,
            params: request.params,
            output: None,
            files: Vec::new(),
            error: None,
            created_at: now,
            updated_at: now,
        };
        self.save_task(status.clone()).await?;
        Ok(status)
    }

    fn asset_upload_url(&self, kind: AssetKind, path: &str, content_type: Option<&str>) -> String {
        self.sign_asset_url_internal(AssetSignItem {
            operation: AssetUrlOperation::Upload,
            kind: Some(kind),
            path: Some(path.to_string()),
            uri: None,
            content_type: content_type.map(str::to_string),
            ttl_sec: None,
            expires: None,
            url_ttl_sec: Some(DEFAULT_UPLOAD_URL_TTL_SECS),
        })
        .map(|signed| signed.signed_url)
        .unwrap_or_default()
    }

    fn sign_assets_batch(&self, request: AssetSignRequest) -> Result<AssetSignResponse> {
        let items = request
            .items
            .into_iter()
            .map(|item| self.sign_asset_url_public(item))
            .collect::<Result<Vec<_>>>()?;
        Ok(AssetSignResponse { items })
    }

    fn sign_asset_url_public(&self, item: AssetSignItem) -> Result<AssetSignedUrl> {
        self.sign_asset_url(item, false)
    }

    fn sign_asset_url_internal(&self, item: AssetSignItem) -> Result<AssetSignedUrl> {
        self.sign_asset_url(item, true)
    }

    fn sign_asset_url(
        &self,
        item: AssetSignItem,
        allow_reserved_upload: bool,
    ) -> Result<AssetSignedUrl> {
        let (kind, path) = resolve_asset_ref(item.kind, item.path.as_deref(), item.uri.as_deref())?;
        if item.operation == AssetUrlOperation::Upload
            && !allow_reserved_upload
            && is_reserved_asset_upload_path(&path)
        {
            return Err(InfraError::BadRequest(
                "public asset signing cannot create upload URLs for reserved asset paths"
                    .to_string(),
            ));
        }
        let url_ttl = item.url_ttl_sec.unwrap_or(DEFAULT_ASSET_URL_TTL_SECS);
        if url_ttl <= 0 {
            return Err(InfraError::BadRequest(
                "url_ttl_sec must be positive".to_string(),
            ));
        }
        let capability = if item.operation == AssetUrlOperation::Upload
            && allow_reserved_upload
            && is_reserved_asset_upload_path(&path)
        {
            Some("task_upload")
        } else {
            None
        };
        let expires_at = Utc::now() + chrono::Duration::seconds(url_ttl);
        let (asset_expires_at, asset_expiry_query) = asset_expiry_for_signing(kind, &item)?;
        let signed_url = self.signed_asset_url(
            item.operation,
            kind,
            &path,
            expires_at.timestamp(),
            asset_expiry_query.as_deref(),
            capability,
            item.content_type.as_deref(),
        );
        Ok(AssetSignedUrl {
            operation: item.operation,
            uri: asset_uri(kind, &path),
            signed_url,
            method: item.operation.method().to_string(),
            expires_at,
            asset_expires_at,
            content_type: item.content_type,
        })
    }

    async fn upload_asset_body(
        &self,
        kind: AssetKind,
        path: String,
        query: BTreeMap<String, String>,
        headers: HeaderMap,
        body: Body,
    ) -> std::result::Result<AssetRecord, UploadError> {
        let expires_at = asset_expires_at(kind, &query)?;
        let content_type = query
            .get("content_type")
            .cloned()
            .or_else(|| query.get("content-type").cloned())
            .or_else(|| {
                headers
                    .get(header::CONTENT_TYPE)
                    .and_then(|value| value.to_str().ok())
                    .map(str::to_string)
            });
        let requested_uri = asset_uri(kind, &path);
        let received =
            receive_upload(body, &headers, &self.partial_dir(), self.max_upload_bytes).await?;
        let reuse_by_hash = is_fast_hash_material_input(kind, &path, received.size);
        let stored = if reuse_by_hash {
            self.assets.put_or_reuse_by_sha256_file(
                kind,
                &path,
                content_type,
                expires_at,
                &received.path,
                received.size,
                received.sha256,
            )
        } else {
            self.assets
                .put_file(
                    kind,
                    &path,
                    content_type,
                    expires_at,
                    &received.path,
                    received.size,
                    received.sha256,
                )
                .map(|record| (record, false))
        };
        let (mut record, reused) = stored.inspect_err(|_| {
            let _ = fs::remove_file(&received.path);
        })?;
        tracing::info!(
            kind = kind.as_str(),
            requested_uri = %requested_uri,
            resolved_uri = %record.uri,
            upload_bytes = received.size,
            reuse_by_hash,
            reused,
            "controller material upload stored or reused"
        );
        self.decorate_asset(&mut record);
        self.mark_uploaded_asset(&requested_uri, &record).await?;
        Ok(record)
    }

    async fn mark_uploaded_asset(&self, requested_uri: &str, record: &AssetRecord) -> Result<()> {
        let (_, requested_path) = parse_asset_uri(requested_uri)?;
        let Some(task_id) = task_id_from_material_input_path(&requested_path).map(str::to_string)
        else {
            return Ok(());
        };
        let Ok(mut status) = self.load_task(&task_id).await else {
            return Ok(());
        };
        let mut changed = false;
        for upload in &mut status.uploads {
            if upload.asset_uri.as_deref() == Some(requested_uri) {
                upload.asset_uri = Some(record.uri.clone());
                upload.uploaded = true;
                upload.uploaded_at = Some(Utc::now());
                upload.mime = upload.mime.clone().or_else(|| record.content_type.clone());
                changed = true;
            }
        }
        if changed {
            status.updated_at = Utc::now();
            status.state = if missing_required_uploads(&status).is_empty() {
                GenericTaskState::Ready
            } else {
                GenericTaskState::WaitingForUploads
            };
            self.save_task(status).await?;
        }
        Ok(())
    }

    fn decorate_asset(&self, record: &mut AssetRecord) {
        record.download_url = self
            .sign_asset_url_public(AssetSignItem {
                operation: AssetUrlOperation::Download,
                kind: Some(record.kind),
                path: Some(record.path.clone()),
                uri: None,
                content_type: record.content_type.clone(),
                ttl_sec: None,
                expires: None,
                url_ttl_sec: None,
            })
            .ok()
            .map(|signed| signed.signed_url);
    }

    async fn upload_file(
        &self,
        task_id: String,
        slot: String,
        query: BTreeMap<String, String>,
        headers: HeaderMap,
        body: Body,
    ) -> std::result::Result<UploadResponse, UploadError> {
        let expires = query
            .get("expires")
            .ok_or_else(|| InfraError::BadRequest("upload URL is missing expires".to_string()))?
            .parse::<i64>()
            .map_err(|e| InfraError::BadRequest(format!("invalid upload expires: {e}")))?;
        let sig = query
            .get("sig")
            .ok_or_else(|| InfraError::BadRequest("upload URL is missing sig".to_string()))?;
        if Utc::now().timestamp() > expires {
            return Err(InfraError::BadRequest("upload URL has expired".to_string()).into());
        }
        self.verify_upload_signature(&task_id, &slot, expires, sig)?;
        let mut status = self.load_task(&task_id).await?;
        let upload = status
            .uploads
            .iter_mut()
            .find(|upload| upload.slot == slot)
            .ok_or_else(|| InfraError::NotFound(format!("upload slot `{slot}`")))?;
        let dir = self.data_dir.join("uploads").join(&task_id);
        fs::create_dir_all(&dir).map_err(|e| InfraError::io(Some(dir.clone()), e))?;
        let target = dir.join(&upload.file_name);
        let received =
            receive_upload(body, &headers, &self.partial_dir(), self.max_upload_bytes).await?;
        local_files::move_file(&received.path, &target).inspect_err(|_| {
            let _ = fs::remove_file(&received.path);
        })?;
        if upload.mime.is_none() {
            upload.mime = headers
                .get("content-type")
                .and_then(|value| value.to_str().ok())
                .map(str::to_string);
        }
        upload.path = Some(target);
        upload.uploaded = true;
        upload.uploaded_at = Some(Utc::now());
        status.updated_at = Utc::now();
        status.state = if missing_required_uploads(&status).is_empty() {
            GenericTaskState::Ready
        } else {
            GenericTaskState::WaitingForUploads
        };
        self.save_task(status.clone()).await?;
        if query
            .get("with_start_task")
            .is_some_and(|value| value.eq_ignore_ascii_case("true"))
        {
            let timeout_sec = query
                .get("timeout_sec")
                .and_then(|value| value.parse().ok());
            let result = self
                .start_generic_task(StartTaskRequest {
                    task_id,
                    wait: true,
                    timeout_sec,
                })
                .await?;
            Ok(UploadResponse::Result(result))
        } else {
            Ok(UploadResponse::Status(status))
        }
    }

    async fn start_generic_task(&self, request: StartTaskRequest) -> Result<GenericTaskResult> {
        let mut status = self.load_task(&request.task_id).await?;
        let missing = missing_required_uploads(&status);
        if !missing.is_empty() {
            let err = InfraError::BadRequest(format!(
                "task {} is missing required uploads: {}",
                status.task_id,
                missing.join(", ")
            ));
            self.fail_task_status(&mut status, &err).await?;
            return Err(err);
        }
        let task = match self.inference_task_from_status(&status).await {
            Ok(task) => task,
            Err(err) => {
                self.fail_task_status(&mut status, &err).await?;
                return Err(err);
            }
        };
        if matches!(status.state, GenericTaskState::Succeeded) {
            return Ok(result_from_status(&status));
        }
        status.state = GenericTaskState::Running;
        status.updated_at = Utc::now();
        self.save_task(status.clone()).await?;
        let request_id = task.id;
        let dispatch_started = std::time::Instant::now();
        let result: Result<GenericTaskResult> = async {
            let output = self.forward_to_worker(task).await?;
            let output = self.register_output_assets(request_id, &status.task_id, output)?;
            status.files = output_files(&output);
            status.output = Some(output);
            status.error = None;
            status.state = GenericTaskState::Succeeded;
            status.updated_at = Utc::now();
            self.save_task(status.clone()).await?;
            Ok(result_from_status(&status))
        }
        .await;
        if let Err(err) = &result {
            status.error = Some(err.to_string());
            status.state = GenericTaskState::Failed;
            status.updated_at = Utc::now();
            self.save_task(status.clone()).await?;
        }
        tracing::info!(
            request_id = %request_id,
            controller_dispatch_total_ms = dispatch_started.elapsed().as_millis() as u64,
            success = result.is_ok(),
            "controller generic task dispatch finished"
        );
        result
    }

    async fn fail_task_status(&self, status: &mut TaskStatus, err: &InfraError) -> Result<()> {
        status.error = Some(err.to_string());
        status.state = GenericTaskState::Failed;
        status.updated_at = Utc::now();
        self.save_task(status.clone()).await
    }

    async fn wait_generic_task(&self, request: WaitTaskRequest) -> Result<TaskStatus> {
        let timeout = Duration::from_secs(request.timeout_sec.unwrap_or(30));
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let status = self.load_task(&request.task_id).await?;
            if matches!(
                status.state,
                GenericTaskState::Succeeded
                    | GenericTaskState::Failed
                    | GenericTaskState::Cancelled
            ) || std::time::Instant::now() >= deadline
            {
                return Ok(status);
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    async fn load_task(&self, task_id: &str) -> Result<TaskStatus> {
        if let Some(status) = self.generic_tasks.read().await.get(task_id).cloned() {
            return Ok(status);
        }
        if let Some(store) = &self.store {
            if let Some(status) = store.get_generic_task(task_id)? {
                self.generic_tasks
                    .write()
                    .await
                    .insert(task_id.to_string(), status.clone());
                return Ok(status);
            }
        }
        Err(InfraError::NotFound(format!("task `{task_id}`")))
    }

    async fn save_task(&self, status: TaskStatus) -> Result<()> {
        if let Some(store) = &self.store {
            store.record_generic_task(&status)?;
        }
        self.generic_tasks
            .write()
            .await
            .insert(status.task_id.clone(), status);
        Ok(())
    }

    fn upload_signature(&self, task_id: &str, slot: &str, expires: i64) -> String {
        let mut mac = HmacSha256::new_from_slice(self.upload_secret.as_bytes())
            .expect("HMAC accepts keys of any length");
        mac.update(format!("{task_id}:{slot}:{expires}").as_bytes());
        hex(mac.finalize().into_bytes().as_slice())
    }

    /// Where uploads are written until complete (on the data volume, so the
    /// finished file is renamed into place).
    fn partial_dir(&self) -> PathBuf {
        self.data_dir.join("uploads").join(".partial")
    }

    fn verify_upload_signature(
        &self,
        task_id: &str,
        slot: &str,
        expires: i64,
        sig: &str,
    ) -> Result<()> {
        let expected = self.upload_signature(task_id, slot, expires);
        if expected.eq_ignore_ascii_case(sig) {
            Ok(())
        } else {
            Err(InfraError::BadRequest(
                "invalid upload URL signature".to_string(),
            ))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn signed_asset_url(
        &self,
        operation: AssetUrlOperation,
        kind: AssetKind,
        path: &str,
        url_expires: i64,
        asset_expiry_query: Option<&str>,
        capability: Option<&str>,
        content_type: Option<&str>,
    ) -> String {
        let path = path.trim_start_matches('/');
        let mut params = vec![
            ("action".to_string(), operation.as_str().to_string()),
            ("url_expires".to_string(), url_expires.to_string()),
        ];
        if let Some(value) = asset_expiry_query {
            if let Some((key, value)) = value.split_once('=') {
                params.push((key.to_string(), value.to_string()));
            }
        }
        if let Some(capability) = capability {
            params.push(("capability".to_string(), capability.to_string()));
        }
        if let Some(content_type) = content_type {
            params.push(("content_type".to_string(), content_type.to_string()));
        }
        let sig = self.asset_signature(
            operation,
            kind,
            path,
            url_expires,
            asset_expiry_query,
            capability,
            content_type,
        );
        params.push(("sig".to_string(), sig));
        let query = params
            .into_iter()
            .map(|(key, value)| format!("{}={}", key, percent_encode(&value)))
            .collect::<Vec<_>>()
            .join("&");
        format!(
            "{}/assets/{}/{}?{}",
            self.public_base_url.trim_end_matches('/'),
            kind.as_str(),
            percent_encode_path(path),
            query
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn asset_signature(
        &self,
        operation: AssetUrlOperation,
        kind: AssetKind,
        path: &str,
        url_expires: i64,
        asset_expiry_query: Option<&str>,
        capability: Option<&str>,
        content_type: Option<&str>,
    ) -> String {
        let mut mac = HmacSha256::new_from_slice(self.upload_secret.as_bytes())
            .expect("HMAC accepts keys of any length");
        mac.update(
            format!(
                "asset:{}:{}:{}:{}:{}:{}:{}",
                operation.as_str(),
                kind.as_str(),
                path,
                url_expires,
                asset_expiry_query.unwrap_or(""),
                capability.unwrap_or(""),
                content_type.unwrap_or("")
            )
            .as_bytes(),
        );
        hex(mac.finalize().into_bytes().as_slice())
    }

    fn verify_asset_signature(
        &self,
        expected_operation: AssetUrlOperation,
        kind: AssetKind,
        path: &str,
        query: &BTreeMap<String, String>,
    ) -> Result<()> {
        let action = query.get("action").ok_or_else(|| {
            InfraError::BadRequest("signed asset URL is missing action".to_string())
        })?;
        if action != expected_operation.as_str() {
            return Err(InfraError::BadRequest(
                "signed asset URL action does not match request method".to_string(),
            ));
        }
        let url_expires = query
            .get("url_expires")
            .ok_or_else(|| {
                InfraError::BadRequest("signed asset URL is missing url_expires".to_string())
            })?
            .parse::<i64>()
            .map_err(|e| InfraError::BadRequest(format!("invalid url_expires: {e}")))?;
        if Utc::now().timestamp() > url_expires {
            return Err(InfraError::BadRequest(
                "signed asset URL has expired".to_string(),
            ));
        }
        let capability = query.get("capability").map(String::as_str);
        if capability.is_some_and(|value| value != "task_upload") {
            return Err(InfraError::BadRequest(
                "invalid signed asset URL capability".to_string(),
            ));
        }
        if expected_operation == AssetUrlOperation::Upload
            && is_reserved_asset_upload_path(path)
            && capability != Some("task_upload")
        {
            return Err(InfraError::BadRequest(
                "reserved asset uploads require an internal task upload capability".to_string(),
            ));
        }
        let sig = query
            .get("sig")
            .ok_or_else(|| InfraError::BadRequest("signed asset URL is missing sig".to_string()))?;
        let asset_expiry_query = canonical_asset_expiry_query(query)?;
        let expected = self.asset_signature(
            expected_operation,
            kind,
            path,
            url_expires,
            asset_expiry_query.as_deref(),
            capability,
            query.get("content_type").map(String::as_str),
        );
        if expected.eq_ignore_ascii_case(sig) {
            Ok(())
        } else {
            Err(InfraError::BadRequest(
                "invalid signed asset URL signature".to_string(),
            ))
        }
    }

    async fn inference_task_from_status(&self, status: &TaskStatus) -> Result<InferenceTask> {
        let uploaded = |role: &str| -> Option<&TaskUploadSlot> {
            status.uploads.iter().find(|upload| {
                upload.uploaded && (upload.role.as_deref() == Some(role) || upload.slot == role)
            })
        };
        let first_file = || status.uploads.iter().find(|upload| upload.uploaded);
        // The one file of a one-file task kind: more is an error (it used to
        // read the first and drop the rest without a word).
        let one_file = |what: &str| -> Result<&TaskUploadSlot> {
            // Its wire name (ocr.lines).
            let kind = serde_json::to_value(status.task_kind)
                .ok()
                .and_then(|value| value.as_str().map(str::to_string))
                .unwrap_or_default();
            let files = status
                .uploads
                .iter()
                .filter(|upload| upload.uploaded)
                .collect::<Vec<_>>();
            if files.len() > 1 {
                let names = files
                    .iter()
                    .map(|file| file.file_name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                let hint = if status.task_kind == local_core::TaskKind::OcrLines {
                    "; the pages of a document go to ocr.recognize"
                } else {
                    ""
                };
                return Err(InfraError::BadRequest(format!(
                    "{kind} takes one {what} file, got {} ({names}): run one task per file{hint}",
                    files.len()
                )));
            }
            uploaded(what)
                .or_else(first_file)
                .ok_or_else(|| InfraError::BadRequest(format!("{kind} requires an {what} upload")))
        };
        let to_ref = |upload: &TaskUploadSlot| self.file_ref_from_upload(upload);
        let input = match status.task_kind {
            local_core::TaskKind::ObjectDetect => InferenceInput::ObjectDetect {
                image: one_file("image").and_then(to_ref)?,
            },
            local_core::TaskKind::OcrRecognize => {
                if !status.uploads.iter().any(|upload| upload.uploaded) {
                    return Err(InfraError::BadRequest(
                        "ocr.recognize requires an image upload".to_string(),
                    ));
                }
                let documents = ocr_task_documents(&status.uploads, &status.params)?
                    .into_iter()
                    .map(|group| {
                        group
                            .into_iter()
                            .map(&to_ref)
                            .collect::<Result<Vec<_>>>()
                            .map(|pages| local_core::OcrDocument { pages })
                    })
                    .collect::<Result<Vec<_>>>()?;
                InferenceInput::OcrRecognize {
                    image: None,
                    documents,
                    vision_mode: local_core::OcrVisionMode::parse(status.params.get("vision_mode"))
                        .map_err(InfraError::BadRequest)?,
                }
            }
            local_core::TaskKind::OcrLines => InferenceInput::OcrLines {
                image: one_file("image").and_then(to_ref)?,
                max_side: ocr_max_side(status.params.get("max_side"))?,
            },
            local_core::TaskKind::DepthEstimate => InferenceInput::DepthEstimate {
                image: one_file("image").and_then(to_ref)?,
                grid: depth_grid(|key| {
                    status.params.get(key).map(|value| {
                        value
                            .as_u64()
                            .or_else(|| value.as_str().and_then(|text| text.parse().ok()))
                    })
                })?,
            },
            local_core::TaskKind::ImageNsfw => InferenceInput::ImageNsfw {
                image: one_file("image").and_then(to_ref)?,
            },
            local_core::TaskKind::TextModerate => InferenceInput::TextModerate {
                texts: text_list_param(&status.params, &["input", "texts", "text"])?,
            },
            local_core::TaskKind::AsrTranscribe => InferenceInput::AsrTranscribe {
                audio: one_file("audio").and_then(to_ref)?,
            },
            local_core::TaskKind::TtsSynthesize => {
                let text = status
                    .params
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        InfraError::BadRequest("tts.synthesize params.text is required".to_string())
                    })?
                    .to_string();
                let reference_audio = uploaded("reference_audio")
                    .or_else(|| uploaded("audio"))
                    .map(to_ref)
                    .transpose()?;
                InferenceInput::TtsSynthesize {
                    text,
                    reference_audio,
                }
            }
            local_core::TaskKind::TextEmbed => {
                let texts = text_list_param(&status.params, &["input", "texts", "text"])?;
                let input_type = status
                    .params
                    .get("input_type")
                    .cloned()
                    .map(serde_json::from_value)
                    .transpose()?
                    .unwrap_or_default();
                InferenceInput::TextEmbed { texts, input_type }
            }
            local_core::TaskKind::TextRerank => {
                let query = status
                    .params
                    .get("query")
                    .and_then(Value::as_str)
                    .filter(|value| !value.trim().is_empty())
                    .ok_or_else(|| {
                        InfraError::BadRequest("text.rerank params.query is required".to_string())
                    })?
                    .to_string();
                let documents = text_list_param(&status.params, &["documents"])?;
                let top_n = status
                    .params
                    .get("top_n")
                    .and_then(Value::as_u64)
                    .map(|value| value as usize);
                InferenceInput::TextRerank {
                    query,
                    documents,
                    top_n,
                }
            }
            local_core::TaskKind::ChatComplete => {
                let field = |name: &str| status.params.get(name).cloned();
                let messages = field("messages")
                    .map(serde_json::from_value)
                    .transpose()?
                    .filter(|messages: &Vec<local_core::ChatMessage>| !messages.is_empty())
                    .ok_or_else(|| {
                        InfraError::BadRequest(
                            "chat.complete params.messages is required".to_string(),
                        )
                    })?;
                let tools = field("tools")
                    .map(serde_json::from_value)
                    .transpose()?
                    .unwrap_or_default();
                let options = field("options")
                    .map(serde_json::from_value)
                    .transpose()?
                    .unwrap_or_default();
                InferenceInput::ChatComplete {
                    messages,
                    tools,
                    options,
                }
            }
            local_core::TaskKind::VoiceRealtime => {
                return Err(InfraError::BadRequest(
                    "voice.realtime is served over the /v1/realtime WebSocket, not as a task"
                        .to_string(),
                ))
            }
        };
        let mut task = InferenceTask::new(status.task_kind, status.model_id.clone(), input);
        task.params = status.params.clone();
        Ok(task)
    }

    fn file_ref_from_upload(&self, upload: &TaskUploadSlot) -> Result<FileRef> {
        if let Some(uri) = &upload.asset_uri {
            let path = self.assets.local_path(uri)?;
            Ok(FileRef {
                path: Some(path),
                uri: Some(uri.clone()),
                mime: upload.mime.clone(),
                ..FileRef::default()
            })
        } else if let Some(path) = &upload.path {
            Ok(FileRef {
                path: Some(path.clone()),
                mime: upload.mime.clone(),
                ..FileRef::default()
            })
        } else {
            Err(InfraError::BadRequest(format!(
                "upload slot `{}` has no asset",
                upload.slot
            )))
        }
    }

    fn register_output_assets(
        &self,
        request_id: Uuid,
        task_id: &str,
        output: InferenceOutput,
    ) -> Result<InferenceOutput> {
        let started = std::time::Instant::now();
        let mut source_read_ms = None;
        let mut asset_write_hash_metadata_ms = None;
        let mut error_stage = "none";
        let result = match output {
            InferenceOutput::TtsAudio { mut audio } => {
                if let Some(path) = audio.path.clone() {
                    let file_name = path
                        .file_name()
                        .and_then(|value| value.to_str())
                        .map(safe_filename)
                        .unwrap_or_else(|| "audio.wav".to_string());
                    let asset_path = format!("tasks/{task_id}/outputs/{file_name}");
                    let source_read_started = std::time::Instant::now();
                    let bytes = match std::fs::read(&path) {
                        Ok(bytes) => bytes,
                        Err(err) => {
                            source_read_ms = Some(source_read_started.elapsed().as_millis() as u64);
                            error_stage = "source_read";
                            let result = Err(InfraError::io(Some(path), err));
                            log_output_asset_completion(
                                request_id,
                                started,
                                source_read_ms,
                                asset_write_hash_metadata_ms,
                                error_stage,
                                false,
                            );
                            return result;
                        }
                    };
                    source_read_ms = Some(source_read_started.elapsed().as_millis() as u64);
                    let asset_write_started = std::time::Instant::now();
                    let mut record = match self.assets.put(
                        AssetKind::Artifact,
                        &asset_path,
                        audio.mime.clone().or_else(|| Some("audio/wav".to_string())),
                        Some(Utc::now() + chrono::Duration::hours(24)),
                        &bytes,
                    ) {
                        Ok(record) => record,
                        Err(err) => {
                            asset_write_hash_metadata_ms =
                                Some(asset_write_started.elapsed().as_millis() as u64);
                            error_stage = "asset_write_hash_metadata";
                            log_output_asset_completion(
                                request_id,
                                started,
                                source_read_ms,
                                asset_write_hash_metadata_ms,
                                error_stage,
                                false,
                            );
                            return Err(err);
                        }
                    };
                    asset_write_hash_metadata_ms =
                        Some(asset_write_started.elapsed().as_millis() as u64);
                    self.decorate_asset(&mut record);
                    audio.uri = Some(record.uri);
                    audio.url = record.download_url;
                    audio.sha256 = record.sha256;
                }
                Ok(InferenceOutput::TtsAudio { audio })
            }
            other => Ok(other),
        };
        log_output_asset_completion(
            request_id,
            started,
            source_read_ms,
            asset_write_hash_metadata_ms,
            error_stage,
            result.is_ok(),
        );
        result
    }
}

fn log_output_asset_completion(
    request_id: Uuid,
    started: std::time::Instant,
    source_read_ms: Option<u64>,
    asset_write_hash_metadata_ms: Option<u64>,
    error_stage: &'static str,
    success: bool,
) {
    tracing::info!(
        request_id = %request_id,
        source_read_ms,
        asset_write_hash_metadata_ms,
        error_stage,
        success,
        output_asset_total_ms = started.elapsed().as_millis() as u64,
        "controller output asset registration completed"
    );
}

enum UploadResponse {
    Status(TaskStatus),
    Result(GenericTaskResult),
}

impl IntoResponse for UploadResponse {
    fn into_response(self) -> axum::response::Response {
        match self {
            Self::Status(status) => (StatusCode::OK, Json(json!(status))).into_response(),
            Self::Result(result) => (StatusCode::OK, Json(json!(result))).into_response(),
        }
    }
}

/// The latest inferences of every worker (and pipeline spans such as a
/// voice turn's stages), newest first: `limit` (default 100, at most 1000),
/// `kind` (only these kinds, comma separated: `asr.transcribe,voice.turn`),
/// `exclude` (not these kinds or models: `ocr.lines` keeps the frequent
/// out).
async fn recent_inferences(
    State(state): State<ControllerState>,
    Query(query): Query<BTreeMap<String, String>>,
) -> impl IntoResponse {
    let list = |key: &str| -> Vec<String> {
        query
            .get(key)
            .map(|v| {
                v.split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    };
    let (only, exclude) = (list("kind"), list("exclude"));
    let limit = query
        .get("limit")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(100)
        .min(1000);
    let workers: Vec<(String, Option<String>)> = {
        let nodes = state.nodes.read().await;
        let tokens = state.worker_session_tokens.read().await;
        nodes
            .iter()
            .map(|(id, node)| {
                (
                    node.registration.base_url.trim_end_matches('/').to_string(),
                    tokens.get(id).cloned(),
                )
            })
            .collect()
    };
    let mut records: Vec<serde_json::Value> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    for (base, token) in &workers {
        let Some(token) = token else { continue };
        let got = state
            .http
            .get(format!("{base}/internal/inferences"))
            .header(WORKER_TOKEN_HEADER, token)
            .timeout(std::time::Duration::from_secs(5))
            .send()
            .await;
        match got {
            Ok(response) if response.status().is_success() => {
                match response.json::<Vec<serde_json::Value>>().await {
                    Ok(list) => records.extend(list),
                    Err(err) => errors.push(format!("{base}: {err}")),
                }
            }
            Ok(response) => errors.push(format!("{base}: HTTP {}", response.status())),
            Err(err) => errors.push(format!("{base}: {err}")),
        }
    }
    let field = |r: &serde_json::Value, k: &str| {
        r.get(k)
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string()
    };
    records.retain(|r| {
        let (kind, model) = (field(r, "kind"), field(r, "model"));
        (only.is_empty() || only.contains(&kind))
            && !exclude.contains(&kind)
            && !exclude.contains(&model)
    });
    records.sort_by_key(|r| {
        std::cmp::Reverse(r.get("started_at_ms").and_then(|v| v.as_u64()).unwrap_or(0))
    });
    records.truncate(limit);
    Json(serde_json::json!({ "inferences": records, "workers": workers.len(), "errors": errors }))
}

async fn health() -> impl IntoResponse {
    (
        StatusCode::OK,
        Json(json!({ "status": "ok", "role": "controller" })),
    )
}

async fn register_worker(
    State(state): State<ControllerState>,
    Json(reg): Json<WorkerRegistration>,
) -> impl IntoResponse {
    match state.register_worker(reg).await {
        Ok(response) => (StatusCode::OK, Json(json!(response))).into_response(),
        Err(err) => (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

async fn worker_heartbeat(
    State(state): State<ControllerState>,
    headers: HeaderMap,
    Json(hb): Json<WorkerHeartbeat>,
) -> impl IntoResponse {
    let token = headers
        .get(WORKER_TOKEN_HEADER)
        .and_then(|value| value.to_str().ok());
    match state.heartbeat(token, hb).await {
        Ok(status) => (StatusCode::OK, Json(json!(status))).into_response(),
        Err(err) => (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

async fn upload_task_file(
    State(state): State<ControllerState>,
    AxumPath((task_id, slot)): AxumPath<(String, String)>,
    Query(query): Query<BTreeMap<String, String>>,
    headers: HeaderMap,
    body: Body,
) -> impl IntoResponse {
    match state.upload_file(task_id, slot, query, headers, body).await {
        Ok(response) => response.into_response(),
        Err(UploadError::Infra(err)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response(),
        Err(err) => err.into_response(),
    }
}

async fn upload_asset(
    State(state): State<ControllerState>,
    AxumPath((kind, path)): AxumPath<(String, String)>,
    Query(query): Query<BTreeMap<String, String>>,
    headers: HeaderMap,
    body: Body,
) -> impl IntoResponse {
    let kind = match kind.parse::<AssetKind>() {
        Ok(kind) => kind,
        Err(err) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "error": err }))).into_response();
        }
    };
    let relative = match normalize_asset_path(&path) {
        Ok(path) => path,
        Err(err) => return error_response(err),
    };
    if let Err(err) =
        state.verify_asset_signature(AssetUrlOperation::Upload, kind, &relative, &query)
    {
        return error_response(err);
    }
    match state
        .upload_asset_body(kind, relative, query, headers, body)
        .await
    {
        Ok(record) => (StatusCode::OK, Json(json!(record))).into_response(),
        Err(err) => err.into_response(),
    }
}

/// An upload failure: too large (413) or any other error.
#[derive(Debug)]
enum UploadError {
    TooLarge { limit: u64 },
    Infra(InfraError),
}

impl From<InfraError> for UploadError {
    fn from(err: InfraError) -> Self {
        Self::Infra(err)
    }
}

impl IntoResponse for UploadError {
    fn into_response(self) -> axum::response::Response {
        match self {
            Self::TooLarge { limit } => (
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(json!({
                    "error": format!(
                        "upload exceeds the {limit}-byte limit (controller max_upload_mb); \
                         compressed audio (m4a/aac/mp3/flac/ogg) or 16 kHz mono WAV is much smaller"
                    )
                })),
            )
                .into_response(),
            Self::Infra(err) => error_response(err),
        }
    }
}

/// A request body written to disk.
struct ReceivedUpload {
    path: PathBuf,
    size: u64,
    sha256: String,
}

/// Streams `body` into a new file in `dir`, hashing it on the way, never
/// holding more than one chunk in memory; refuses bodies over `limit`
/// (by `Content-Length` up front, else as the bytes arrive).
async fn receive_upload(
    body: Body,
    headers: &HeaderMap,
    dir: &Path,
    limit: u64,
) -> std::result::Result<ReceivedUpload, UploadError> {
    use futures_util::StreamExt;
    use tokio::io::AsyncWriteExt;

    let declared = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok());
    if declared.is_some_and(|length| length > limit) {
        return Err(UploadError::TooLarge { limit });
    }
    tokio::fs::create_dir_all(dir)
        .await
        .map_err(|e| InfraError::io(Some(dir.to_path_buf()), e))?;
    let path = dir.join(format!("{}.part", Uuid::new_v4().as_simple()));
    let result = async {
        let mut file = tokio::fs::File::create(&path)
            .await
            .map_err(|e| InfraError::io(Some(path.clone()), e))?;
        let mut hasher = Sha256::new();
        let mut size = 0u64;
        let mut stream = body.into_data_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk
                .map_err(|e| InfraError::BadRequest(format!("upload body interrupted: {e}")))?;
            size += chunk.len() as u64;
            if size > limit {
                return Err(UploadError::TooLarge { limit });
            }
            hasher.update(&chunk);
            file.write_all(&chunk)
                .await
                .map_err(|e| InfraError::io(Some(path.clone()), e))?;
        }
        file.flush()
            .await
            .map_err(|e| InfraError::io(Some(path.clone()), e))?;
        Ok(ReceivedUpload {
            path: path.clone(),
            size,
            sha256: format!("{:x}", hasher.finalize()),
        })
    }
    .await;
    if result.is_err() {
        let _ = tokio::fs::remove_file(&path).await;
    }
    result
}

async fn download_asset(
    State(state): State<ControllerState>,
    AxumPath((kind, path)): AxumPath<(String, String)>,
    Query(query): Query<BTreeMap<String, String>>,
) -> impl IntoResponse {
    let kind = match kind.parse::<AssetKind>() {
        Ok(kind) => kind,
        Err(err) => return (StatusCode::BAD_REQUEST, err).into_response(),
    };
    let relative = match normalize_asset_path(&path) {
        Ok(path) => path,
        Err(err) => return error_response(err),
    };
    if let Err(err) =
        state.verify_asset_signature(AssetUrlOperation::Download, kind, &relative, &query)
    {
        return error_response(err);
    }
    match state.assets.read_bytes(&asset_uri(kind, &relative)) {
        Ok((record, bytes)) => {
            let mut response = bytes.into_response();
            if let Some(content_type) = record
                .content_type
                .and_then(|value| HeaderValue::from_str(&value).ok())
            {
                response
                    .headers_mut()
                    .insert(header::CONTENT_TYPE, content_type);
            }
            response
        }
        Err(err) => error_response(err),
    }
}

async fn sign_assets(
    State(state): State<ControllerState>,
    Json(request): Json<AssetSignRequest>,
) -> impl IntoResponse {
    match state.sign_assets_batch(request) {
        Ok(response) => (StatusCode::OK, Json(json!(response))).into_response(),
        Err(err) => error_response(err),
    }
}

async fn list_assets(
    State(state): State<ControllerState>,
    Query(query): Query<AssetListHttpQuery>,
) -> impl IntoResponse {
    let kind = match query.kind.as_deref() {
        Some(value) => match value.parse::<AssetKind>() {
            Ok(kind) => Some(kind),
            Err(err) => {
                return (StatusCode::BAD_REQUEST, Json(json!({ "error": err }))).into_response()
            }
        },
        None => None,
    };
    let query = AssetListQuery {
        kind,
        prefix: query.prefix,
        contains: query.contains,
        include_expired: query.include_expired.unwrap_or(false),
    };
    match state.assets.list(&query) {
        Ok(mut response) => {
            for record in &mut response.assets {
                state.decorate_asset(record);
            }
            (StatusCode::OK, Json(json!(response))).into_response()
        }
        Err(err) => error_response(err),
    }
}

async fn delete_asset(
    State(state): State<ControllerState>,
    headers: HeaderMap,
    AxumPath((kind, path)): AxumPath<(String, String)>,
) -> impl IntoResponse {
    if let Err(err) = state.validate_admin(&headers) {
        return error_response(err);
    }
    let kind = match kind.parse::<AssetKind>() {
        Ok(kind) => kind,
        Err(err) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "error": err }))).into_response()
        }
    };
    let relative = match normalize_asset_path(&path) {
        Ok(path) => path,
        Err(err) => return error_response(err),
    };
    match state.assets.delete(&asset_uri(kind, &relative)) {
        Ok(()) => (StatusCode::OK, Json(json!({ "deleted": true }))).into_response(),
        Err(err) => error_response(err),
    }
}

#[derive(Debug, serde::Deserialize)]
struct AssetListHttpQuery {
    kind: Option<String>,
    prefix: Option<String>,
    contains: Option<String>,
    include_expired: Option<bool>,
}

fn asset_expires_at(
    kind: AssetKind,
    query: &BTreeMap<String, String>,
) -> Result<Option<chrono::DateTime<Utc>>> {
    if query.contains_key("expires") || query.contains_key("ttl_sec") {
        return Err(InfraError::BadRequest(
            "signed asset URLs must use asset_expires, not expires or ttl_sec".to_string(),
        ));
    }
    match query.get("asset_expires") {
        Some(value) if value == "never" => Ok(None),
        Some(value) => {
            let timestamp = value
                .parse::<i64>()
                .map_err(|e| InfraError::BadRequest(format!("invalid asset_expires: {e}")))?;
            chrono::DateTime::from_timestamp(timestamp, 0)
                .ok_or_else(|| {
                    InfraError::BadRequest("invalid asset_expires timestamp".to_string())
                })
                .map(Some)
        }
        None => {
            let ttl = default_asset_ttl(kind);
            Ok(Some(Utc::now() + chrono::Duration::seconds(ttl)))
        }
    }
}

fn resolve_asset_ref(
    kind: Option<AssetKind>,
    path: Option<&str>,
    uri: Option<&str>,
) -> Result<(AssetKind, String)> {
    if let Some(uri) = uri {
        let (uri_kind, uri_path) = parse_asset_uri(uri)?;
        if let Some(kind) = kind {
            if kind != uri_kind {
                return Err(InfraError::BadRequest(
                    "kind does not match assets:// URI".to_string(),
                ));
            }
        }
        if let Some(path) = path {
            let path = normalize_asset_path(path)?;
            if path != uri_path {
                return Err(InfraError::BadRequest(
                    "path does not match assets:// URI".to_string(),
                ));
            }
        }
        return Ok((uri_kind, uri_path));
    }
    let kind = kind.ok_or_else(|| InfraError::BadRequest("kind is required".to_string()))?;
    let path = path.ok_or_else(|| InfraError::BadRequest("path or uri is required".to_string()))?;
    Ok((kind, normalize_asset_path(path)?))
}

fn asset_expiry_for_signing(
    kind: AssetKind,
    item: &AssetSignItem,
) -> Result<(Option<chrono::DateTime<Utc>>, Option<String>)> {
    if item.operation != AssetUrlOperation::Upload {
        return Ok((None, None));
    }
    if let Some(expires) = &item.expires {
        if expires
            .as_str()
            .is_some_and(|value| matches!(value, "never" | "no-expiry"))
        {
            return Ok((None, Some("asset_expires=never".to_string())));
        }
        if let Some(ttl) = expires.as_i64() {
            return ttl_expiry(ttl)
                .map(|at| (Some(at), Some(format!("asset_expires={}", at.timestamp()))));
        }
        return Err(InfraError::BadRequest(
            "expires must be `never` or a TTL seconds number".to_string(),
        ));
    }
    let ttl = item.ttl_sec.unwrap_or_else(|| default_asset_ttl(kind));
    ttl_expiry(ttl).map(|at| (Some(at), Some(format!("asset_expires={}", at.timestamp()))))
}

fn default_asset_ttl(kind: AssetKind) -> i64 {
    match kind {
        AssetKind::Material => DEFAULT_MATERIAL_ASSET_TTL_SECS,
        AssetKind::Artifact => DEFAULT_ARTIFACT_ASSET_TTL_SECS,
    }
}

fn ttl_expiry(ttl: i64) -> Result<chrono::DateTime<Utc>> {
    if ttl <= 0 {
        return Err(InfraError::BadRequest(
            "ttl_sec must be positive".to_string(),
        ));
    }
    let timestamp = (Utc::now() + chrono::Duration::seconds(ttl)).timestamp();
    chrono::DateTime::from_timestamp(timestamp, 0)
        .ok_or_else(|| InfraError::BadRequest("invalid asset expiration timestamp".to_string()))
}

fn canonical_asset_expiry_query(query: &BTreeMap<String, String>) -> Result<Option<String>> {
    if query.contains_key("expires") || query.contains_key("ttl_sec") {
        return Err(InfraError::BadRequest(
            "signed asset URLs must use asset_expires, not expires or ttl_sec".to_string(),
        ));
    }
    if let Some(value) = query.get("asset_expires") {
        if value == "never" {
            return Ok(Some("asset_expires=never".to_string()));
        }
        let timestamp = value
            .parse::<i64>()
            .map_err(|e| InfraError::BadRequest(format!("invalid asset_expires: {e}")))?;
        if timestamp <= 0 {
            return Err(InfraError::BadRequest(
                "asset_expires must be a positive unix timestamp".to_string(),
            ));
        }
        return Ok(Some(format!("asset_expires={timestamp}")));
    }
    Ok(None)
}

fn is_reserved_asset_upload_path(path: &str) -> bool {
    matches!(
        path.split('/').next().unwrap_or_default(),
        "tasks" | "system" | "mcp" | ".metadata"
    )
}

fn task_id_from_material_input_path(path: &str) -> Option<&str> {
    let mut parts = path.split('/');
    if parts.next() != Some("tasks") {
        return None;
    }
    let task_id = parts.next().filter(|value| !value.is_empty())?;
    if parts.next() != Some("inputs") || parts.next().is_none() {
        return None;
    }
    Some(task_id)
}

/// A failed request to a worker as clients see it: the reason, without the
/// worker's address (inference callers, sandboxes too, read the message).
fn forward_error(err: reqwest::Error) -> InfraError {
    tracing::warn!(error = %err, "forward inference task to worker failed");
    let mut source = std::error::Error::source(&err);
    let mut text = match err.url() {
        Some(url) => err.to_string().replace(&format!(" ({url})"), ""),
        None => err.to_string(),
    };
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }
    InfraError::Backend(format!("forward inference task to worker: {text}"))
}

fn is_fast_hash_material_input(kind: AssetKind, path: &str, size: u64) -> bool {
    kind == AssetKind::Material
        && size <= MATERIAL_FAST_HASH_MAX_BYTES
        && task_id_from_material_input_path(path).is_some()
}

impl ControllerState {
    fn validate_admin(&self, headers: &HeaderMap) -> Result<()> {
        let Some(expected) = &self.admin_token else {
            return Err(InfraError::BadRequest(
                "admin token is not configured".to_string(),
            ));
        };
        let provided = headers
            .get("x-local-admin-token")
            .and_then(|value| value.to_str().ok())
            .or_else(|| {
                headers
                    .get(header::AUTHORIZATION)
                    .and_then(|value| value.to_str().ok())
                    .and_then(|value| value.strip_prefix("Bearer "))
            });
        if provided == Some(expected.as_str()) {
            Ok(())
        } else {
            Err(InfraError::BadRequest(
                "missing or invalid admin token".to_string(),
            ))
        }
    }
}

/// Largest image `/v1/ocr/lines` and `/v1/detect/objects` take.
const DIRECT_IMAGE_MAX_BYTES: usize = 32 * 1024 * 1024;

/// `POST /v1/ocr/lines[?model=<id>]` with an image (PNG, JPEG or BMP) as the
/// body: its text lines (`ocr.lines`), answered at once as
/// `{"lines": [{"text", "confidence", "bbox": {"x", "y", "width", "height"}}]}`.
/// For callers sending frame after frame: no task, upload or asset (see
/// `direct_image_task`).
async fn ocr_lines(
    State(state): State<ControllerState>,
    Query(query): Query<BTreeMap<String, String>>,
    body: Bytes,
) -> axum::response::Response {
    let max_side = match ocr_max_side(query.get("max_side").map(|side| json!(side)).as_ref()) {
        Ok(max_side) => max_side,
        Err(err) => return error_response(err),
    };
    let task = |image| InferenceInput::OcrLines { image, max_side };
    match direct_image_task(&state, local_core::TaskKind::OcrLines, &query, &body, task).await {
        Ok(InferenceOutput::OcrLines { lines }) => Json(json!({ "lines": lines })).into_response(),
        Ok(other) => error_response(InfraError::Backend(format!(
            "the worker answered ocr.lines with {other:?}"
        ))),
        Err(err) => error_response(err),
    }
}

/// `POST /v1/detect/objects[?model=<id>]` with an image (PNG, JPEG or BMP) as
/// the body: the objects in it (`object.detect`), answered at once as
/// `{"objects": [{"label", "confidence", "bbox": {"x", "y", "width",
/// "height"}}]}`. Like `/v1/ocr/lines`, for frame after frame.
async fn detect_objects(
    State(state): State<ControllerState>,
    Query(query): Query<BTreeMap<String, String>>,
    body: Bytes,
) -> axum::response::Response {
    let task = |image| InferenceInput::ObjectDetect { image };
    match direct_image_task(
        &state,
        local_core::TaskKind::ObjectDetect,
        &query,
        &body,
        task,
    )
    .await
    {
        Ok(InferenceOutput::ObjectDetections { objects }) => {
            Json(json!({ "objects": objects })).into_response()
        }
        Ok(other) => error_response(InfraError::Backend(format!(
            "the worker answered object.detect with {other:?}"
        ))),
        Err(err) => error_response(err),
    }
}

/// `POST /v1/depth[?model=<id>&cols=<n>&rows=<n>]` with an image (PNG, JPEG
/// or BMP) as the body: its metric depth (`depth.estimate`) pooled to a grid,
/// answered at once as `{"cols", "rows", "max_depth", "depth": [metres, row
/// by row from the top]}`. Like `/v1/ocr/lines`, for frame after frame.
async fn depth_map(
    State(state): State<ControllerState>,
    Query(query): Query<BTreeMap<String, String>>,
    body: Bytes,
) -> axum::response::Response {
    let grid = match depth_grid(|key| query.get(key).map(|v| v.parse().ok())) {
        Ok(grid) => grid,
        Err(err) => return error_response(err),
    };
    let task = |image| InferenceInput::DepthEstimate { image, grid };
    match direct_image_task(
        &state,
        local_core::TaskKind::DepthEstimate,
        &query,
        &body,
        task,
    )
    .await
    {
        Ok(InferenceOutput::DepthMap {
            cols,
            rows,
            max_depth,
            depth,
        }) => Json(json!({ "cols": cols, "rows": rows, "max_depth": max_depth, "depth": depth }))
            .into_response(),
        Ok(other) => error_response(InfraError::Backend(format!(
            "the worker answered depth.estimate with {other:?}"
        ))),
        Err(err) => error_response(err),
    }
}

/// A depth grid from `cols` and `rows` (both or neither); `get` is `None`
/// for a missing key, `Some(None)` for one that is not a whole number.
/// `max_side` of `ocr.lines` (a number or a numeric string), 320 to 4096.
fn ocr_max_side(value: Option<&Value>) -> Result<Option<u32>> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    value
        .as_u64()
        .or_else(|| value.as_str().and_then(|text| text.trim().parse().ok()))
        .filter(|side| (320..=4096).contains(side))
        .map(|side| Some(side as u32))
        .ok_or_else(|| {
            InfraError::BadRequest(format!(
                "ocr.lines max_side must be a whole number from 320 to 4096, got {value}"
            ))
        })
}

fn depth_grid(get: impl Fn(&str) -> Option<Option<u64>>) -> Result<Option<local_core::DepthGrid>> {
    match (get("cols"), get("rows")) {
        (None, None) => Ok(None),
        (Some(Some(cols)), Some(Some(rows)))
            if (1..=4096).contains(&cols) && (1..=4096).contains(&rows) =>
        {
            Ok(Some(local_core::DepthGrid {
                cols: cols as u32,
                rows: rows as u32,
            }))
        }
        _ => Err(InfraError::BadRequest(
            "cols and rows go together, each a whole number from 1 to 4096".to_string(),
        )),
    }
}

/// Runs a one-image task on the worker right away: the request body goes to a
/// temporary file in the data directory (which the worker sees too), removed
/// once answered.
async fn direct_image_task(
    state: &ControllerState,
    kind: local_core::TaskKind,
    query: &BTreeMap<String, String>,
    body: &Bytes,
    input: impl FnOnce(FileRef) -> InferenceInput,
) -> Result<InferenceOutput> {
    if body.is_empty() {
        return Err(InfraError::BadRequest(
            "the request body must be an image".to_string(),
        ));
    }
    let extension = image_extension(body, false).ok_or_else(|| {
        InfraError::BadRequest("the request body must be a PNG, JPEG or BMP image".to_string())
    })?;
    let file = write_temp_image(state, body.clone(), extension).await?;
    let task = InferenceTask::new(
        kind,
        query.get("model").cloned(),
        input(FileRef::local(&file.0)),
    );
    state.forward_to_worker_as(task, true).await
}

/// The extension of an encoded image by its signature (WebP and GIF only
/// when `more`): some adapters pick the decoder by extension.
fn image_extension(bytes: &[u8], more: bool) -> Option<&'static str> {
    match bytes {
        [0x89, b'P', b'N', b'G', ..] => Some("png"),
        [0xff, 0xd8, 0xff, ..] => Some("jpg"),
        [b'B', b'M', ..] => Some("bmp"),
        [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'E', b'B', b'P', ..] if more => Some("webp"),
        [b'G', b'I', b'F', b'8', ..] if more => Some("gif"),
        _ => None,
    }
}

/// Writes `bytes` to a temporary file in the data directory (which the
/// worker sees too); the file goes when the returned guard is dropped,
/// however the request ends (an answer, an error, the client gone, even
/// mid-write).
async fn write_temp_image(
    state: &ControllerState,
    bytes: Bytes,
    extension: &str,
) -> Result<RemoveOnDrop> {
    let dir = state.data_dir.join("tmp").join("direct-images");
    let path = dir.join(format!("{}.{extension}", Uuid::new_v4()));
    let write_path = path.clone();
    tokio::task::spawn_blocking(move || {
        fs::create_dir_all(&dir)?;
        let file = RemoveOnDrop(write_path);
        fs::write(&file.0, &bytes)?;
        Ok::<_, std::io::Error>(file)
    })
    .await
    .map_err(|err| InfraError::Runtime(format!("write the image: {err}")))?
    .map_err(|source| InfraError::Io {
        path: Some(path),
        source,
    })
}

/// The uploads of an `ocr.recognize` task grouped into documents: by
/// `params.documents` (lists of upload indices, slot names or file names),
/// else by `params.mode` (`document`: one document, `pages`: one per page),
/// uploads in their order.
fn ocr_task_documents<'a>(
    slots: &'a [TaskUploadSlot],
    params: &BTreeMap<String, serde_json::Value>,
) -> Result<Vec<Vec<&'a TaskUploadSlot>>> {
    let pages = slots
        .iter()
        .filter(|slot| slot.uploaded)
        .collect::<Vec<_>>();
    let Some(groups) = params.get("documents").filter(|value| !value.is_null()) else {
        let mode =
            local_core::OcrMode::parse(params.get("mode")).map_err(InfraError::BadRequest)?;
        return Ok(match mode {
            local_core::OcrMode::Document => vec![pages.to_vec()],
            local_core::OcrMode::Pages => pages.iter().map(|page| vec![*page]).collect(),
        });
    };
    let bad =
        |message: String| InfraError::BadRequest(format!("ocr.recognize documents: {message}"));
    let groups = groups
        .as_array()
        .ok_or_else(|| bad("must be an array of page lists".to_string()))?;
    let find = |item: &serde_json::Value| -> Result<&'a TaskUploadSlot> {
        match item {
            // The index of the file in create_task's list.
            serde_json::Value::Number(index) => index
                .as_u64()
                .and_then(|index| slots.get(index as usize))
                .filter(|slot| slot.uploaded)
                .ok_or_else(|| bad(format!("no uploaded file {index}"))),
            serde_json::Value::String(name) => pages
                .iter()
                .copied()
                .find(|page| page.slot == *name || page.file_name == *name)
                .ok_or_else(|| bad(format!("no uploaded file `{name}`"))),
            other => Err(bad(format!("{other} is not a file index or name"))),
        }
    };
    let documents = groups
        .iter()
        .map(|group| {
            let items = group
                .as_array()
                .ok_or_else(|| bad("each document must be an array".to_string()))?;
            if items.is_empty() {
                return Err(bad("a document has no pages".to_string()));
            }
            items.iter().map(find).collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    if documents.is_empty() {
        return Err(bad("is empty".to_string()));
    }
    if let Some(page) = pages.iter().find(|page| {
        !documents
            .iter()
            .flatten()
            .any(|used| std::ptr::eq(*used, **page))
    }) {
        return Err(bad(format!(
            "the uploaded file `{}` is in no document",
            page.file_name
        )));
    }
    Ok(documents)
}

/// The input of a one-image task kind.
fn image_task_input(kind: local_core::TaskKind, image: FileRef) -> Result<InferenceInput> {
    use local_core::TaskKind;
    Ok(match kind {
        TaskKind::ObjectDetect => InferenceInput::ObjectDetect { image },
        TaskKind::OcrRecognize => InferenceInput::OcrRecognize {
            image: Some(image),
            documents: Vec::new(),
            vision_mode: Default::default(),
        },
        TaskKind::OcrLines => InferenceInput::OcrLines {
            image,
            max_side: None,
        },
        TaskKind::ImageNsfw => InferenceInput::ImageNsfw { image },
        TaskKind::DepthEstimate => InferenceInput::DepthEstimate { image, grid: None },
        other => {
            return Err(InfraError::BadRequest(format!(
                "{other:?} does not take an image alone"
            )))
        }
    })
}

/// Removes its file when dropped.
/// `path` made absolute against the working directory (not resolving
/// links), so a worker elsewhere on the machine reads the same file.
fn absolute_path(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

/// The task's input files with absolute paths, and its model's current id
/// (a renamed model's old id replaced).
fn absolute_input_paths(task: &mut InferenceTask) {
    if let Some(model_id) = &task.model_id {
        task.model_id = Some(local_core::current_model_id(model_id).to_string());
    }
    for file in task.input.files_mut() {
        if let Some(path) = &file.path {
            file.path = Some(absolute_path(path));
        }
    }
}

/// How long files workers upload (their outputs) are kept.
const WORKER_OUTPUT_TTL: Duration = Duration::from_secs(24 * 60 * 60);

#[derive(Debug, serde::Deserialize)]
struct WorkerFileQuery {
    #[serde(default)]
    path: Option<PathBuf>,
    #[serde(default)]
    name: Option<String>,
}

/// A task file for a worker that does not share the controller's files:
/// any file under the data directory (uploads, assets, temporary images),
/// to registered workers only.
async fn worker_file_download(
    State(state): State<ControllerState>,
    headers: HeaderMap,
    Query(query): Query<WorkerFileQuery>,
) -> axum::response::Response {
    use futures_util::StreamExt;

    if !state.is_worker(&headers).await {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid worker session token" })),
        )
            .into_response();
    }
    let Some(path) = query.path else {
        return error_response(InfraError::BadRequest("path is required".to_string()));
    };
    let (Ok(file_path), Ok(data_dir)) =
        (fs::canonicalize(&path), fs::canonicalize(&state.data_dir))
    else {
        return error_response(InfraError::NotFound(format!("file {}", path.display())));
    };
    if !file_path.starts_with(&data_dir) || !file_path.is_file() {
        // Outside the data directory: the controller does not serve it.
        return error_response(InfraError::NotFound(format!("file {}", path.display())));
    }
    let file = match tokio::fs::File::open(&file_path).await {
        Ok(file) => file,
        Err(err) => return error_response(InfraError::io(Some(file_path), err)),
    };
    let length = file.metadata().await.map(|metadata| metadata.len()).ok();
    let chunks = futures_util::stream::unfold(file, |mut file| async move {
        use tokio::io::AsyncReadExt;
        let mut buffer = vec![0u8; 256 * 1024];
        match file.read(&mut buffer).await {
            Ok(0) => None,
            Ok(read) => {
                buffer.truncate(read);
                Some((Ok::<_, std::io::Error>(Bytes::from(buffer)), file))
            }
            Err(err) => Some((Err(err), file)),
        }
    })
    .boxed();
    let mut response = Body::from_stream(chunks).into_response();
    if let Some(length) = length.and_then(|length| HeaderValue::from_str(&length.to_string()).ok())
    {
        response
            .headers_mut()
            .insert(header::CONTENT_LENGTH, length);
    }
    response
}

/// An output file of a worker that does not share the controller's files
/// (synthesized audio): stored under the data directory, its path returned
/// for the worker to put in the output it answers with.
async fn worker_file_upload(
    State(state): State<ControllerState>,
    headers: HeaderMap,
    Query(query): Query<WorkerFileQuery>,
    body: Body,
) -> axum::response::Response {
    if !state.is_worker(&headers).await {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid worker session token" })),
        )
            .into_response();
    }
    let root = state.data_dir.join("tmp").join("worker-outputs");
    remove_older_than(&root, WORKER_OUTPUT_TTL);
    let received =
        match receive_upload(body, &headers, &state.partial_dir(), state.max_upload_bytes).await {
            Ok(received) => received,
            Err(err) => return err.into_response(),
        };
    let dir = root.join(Uuid::new_v4().as_simple().to_string());
    let target = dir.join(safe_filename(query.name.as_deref().unwrap_or("output.bin")));
    let stored = fs::create_dir_all(&dir)
        .map_err(|e| InfraError::io(Some(dir.clone()), e))
        .and_then(|_| local_files::move_file(&received.path, &target));
    if let Err(err) = stored {
        let _ = fs::remove_file(&received.path);
        return error_response(err);
    }
    (
        StatusCode::OK,
        Json(json!({
            "path": absolute_path(&target),
            "size": received.size,
            "sha256": received.sha256,
        })),
    )
        .into_response()
}

/// Removes the entries of `dir` last modified more than `age` ago.
fn remove_older_than(dir: &Path, age: Duration) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let now = std::time::SystemTime::now();
    for entry in entries.flatten() {
        let old = entry
            .metadata()
            .and_then(|metadata| metadata.modified())
            .is_ok_and(|modified| {
                now.duration_since(modified)
                    .is_ok_and(|elapsed| elapsed > age)
            });
        if old {
            let path = entry.path();
            let _ = if path.is_dir() {
                fs::remove_dir_all(&path)
            } else {
                fs::remove_file(&path)
            };
        }
    }
}

struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn error_response(err: InfraError) -> axum::response::Response {
    let status = match &err {
        InfraError::NotFound(_) => StatusCode::NOT_FOUND,
        InfraError::BadRequest(_) => StatusCode::BAD_REQUEST,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (status, Json(json!({ "error": err.to_string() }))).into_response()
}

fn missing_required_uploads(status: &TaskStatus) -> Vec<String> {
    status
        .uploads
        .iter()
        .filter(|upload| upload.required && !upload.uploaded)
        .map(|upload| upload.slot.clone())
        .collect()
}

fn output_files(output: &InferenceOutput) -> Vec<FileRef> {
    match output {
        InferenceOutput::TtsAudio { audio } => vec![audio.clone()],
        _ => Vec::new(),
    }
}

fn text_list_param(params: &BTreeMap<String, Value>, keys: &[&str]) -> Result<Vec<String>> {
    let value = keys
        .iter()
        .find_map(|key| params.get(*key))
        .ok_or_else(|| InfraError::BadRequest(format!("params.{} is required", keys[0])))?;
    let texts = match value {
        Value::String(text) => vec![text.clone()],
        Value::Array(values) => values
            .iter()
            .map(|value| {
                value.as_str().map(str::to_string).ok_or_else(|| {
                    InfraError::BadRequest(format!("params.{} must contain strings", keys[0]))
                })
            })
            .collect::<Result<Vec<_>>>()?,
        _ => {
            return Err(InfraError::BadRequest(format!(
                "params.{} must be a string or array of strings",
                keys[0]
            )))
        }
    };
    if texts.is_empty() || texts.iter().any(|text| text.trim().is_empty()) {
        return Err(InfraError::BadRequest(format!(
            "params.{} must contain non-empty strings",
            keys[0]
        )));
    }
    Ok(texts)
}

fn result_from_status(status: &TaskStatus) -> GenericTaskResult {
    GenericTaskResult {
        task_id: status.task_id.clone(),
        state: status.state,
        output: status.output.clone(),
        files: status.files.clone(),
        error: status.error.clone(),
    }
}

fn safe_slot(input: &str, index: usize) -> String {
    let candidate = sanitize_token(input);
    if candidate.is_empty() {
        format!("file{index}")
    } else {
        candidate
    }
}

fn safe_filename(input: &str) -> String {
    let name = Path::new(input)
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("upload.bin");
    let sanitized = sanitize_token(name);
    if sanitized.is_empty() {
        "upload.bin".to_string()
    } else {
        sanitized
    }
}

fn sanitize_token(input: &str) -> String {
    input
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-' | '_') {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex(&digest)
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn percent_encode(value: &str) -> String {
    let mut out = String::new();
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "%{byte:02X}");
        }
    }
    out
}

fn percent_encode_path(value: &str) -> String {
    value
        .split('/')
        .map(percent_encode)
        .collect::<Vec<_>>()
        .join("/")
}

#[async_trait]
impl AdminApi for ControllerState {
    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let mut models = Vec::new();
        for spec in self.registry.list().await {
            models.push(self.model_info(spec).await?);
        }
        Ok(models)
    }
    async fn get_model(&self, id: &str) -> Result<ModelInfo> {
        let spec = self
            .registry
            .get(id)
            .await
            .ok_or_else(|| InfraError::NotFound(format!("model `{id}`")))?;
        self.model_info(spec).await
    }
    async fn enable_model(&self, id: &str) -> Result<ModelSpec> {
        let spec = if let Some(store) = &self.store {
            store.set_enabled(id, true)?
        } else {
            self.registry.set_enabled(id, true).await?
        };
        self.registry.upsert(spec.clone()).await;
        Ok(spec)
    }
    async fn disable_model(&self, id: &str) -> Result<ModelSpec> {
        let spec = if let Some(store) = &self.store {
            store.set_enabled(id, false)?
        } else {
            self.registry.set_enabled(id, false).await?
        };
        self.registry.upsert(spec.clone()).await;
        Ok(spec)
    }
    async fn upsert_model(&self, spec: ModelSpec) -> Result<ModelSpec> {
        let active = self.model_downloads.lock().await;
        if active.contains(&spec.id) {
            return Err(InfraError::BadRequest(format!(
                "model `{}` cannot be updated while its artifacts are downloading",
                spec.id
            )));
        }
        let spec = if let Some(store) = &self.store {
            store.upsert_model(spec)?
        } else {
            spec
        };
        self.registry.upsert(spec.clone()).await;
        drop(active);
        Ok(spec)
    }
    async fn download_model(&self, id: &str) -> Result<DownloadModelResponse> {
        let mut active = self.model_downloads.lock().await;
        let spec = self
            .registry
            .get(id)
            .await
            .ok_or_else(|| InfraError::NotFound(format!("model `{id}`")))?;
        if spec.artifacts.is_empty() {
            return Err(InfraError::Config(format!(
                "model `{id}` has no artifacts to download"
            )));
        }
        let store = self
            .store
            .as_ref()
            .ok_or_else(|| InfraError::Config("model store is not configured".to_string()))?;
        if active.contains(id) {
            let mut status = store.model_download_status(&spec)?;
            status.downloaded = false;
            status.state = DownloadState::Downloading;
            return Ok(DownloadModelResponse {
                accepted: false,
                deduplicated: true,
                status,
            });
        }
        let current = store.model_download_status(&spec)?;
        if current.downloaded {
            return Ok(DownloadModelResponse {
                accepted: false,
                deduplicated: true,
                status: current,
            });
        }
        active.insert(id.to_string());
        let mut status = match store.prepare_model_download(&spec) {
            Ok(status) => status,
            Err(error) => {
                active.remove(id);
                return Err(error);
            }
        };
        status.downloaded = false;
        status.state = DownloadState::Downloading;
        drop(active);

        let store = store.clone();
        let active = self.model_downloads.clone();
        let model_id = id.to_string();
        tokio::spawn(async move {
            if let Err(error) = store.download_model_artifacts(&spec).await {
                let message = format!("download failed: {error}");
                if let Err(record_error) = store.fail_active_model_download(&model_id, &message) {
                    tracing::error!(
                        model_id = %model_id,
                        error = %record_error,
                        "failed to persist model download failure"
                    );
                }
                tracing::error!(model_id = %model_id, error = %error, "model download failed");
            }
            active.lock().await.remove(&model_id);
        });

        Ok(DownloadModelResponse {
            accepted: true,
            deduplicated: false,
            status,
        })
    }
    async fn get_model_download_status(&self, id: &str) -> Result<ModelDownloadStatus> {
        let spec = self
            .registry
            .get(id)
            .await
            .ok_or_else(|| InfraError::NotFound(format!("model `{id}`")))?;
        let store = self
            .store
            .as_ref()
            .ok_or_else(|| InfraError::Config("model store is not configured".to_string()))?;
        let mut status = store.model_download_status(&spec)?;
        if self.model_downloads.lock().await.contains(id) {
            status.downloaded = false;
            status.state = DownloadState::Downloading;
        }
        Ok(status)
    }
    async fn list_nodes(&self) -> Result<Vec<NodeStatus>> {
        Ok(self.nodes.read().await.values().cloned().collect())
    }
    async fn get_cluster_status(&self) -> Result<Value> {
        let models = self.registry.list().await;
        let nodes = self.nodes.read().await;
        Ok(
            json!({ "models_total": models.len(), "models_enabled": models.iter().filter(|m| m.enabled).count(), "nodes_total": nodes.len(), "nodes": nodes.values().collect::<Vec<_>>() }),
        )
    }
    async fn list_assets(&self, query: AssetListQuery) -> Result<local_core::AssetListResponse> {
        let mut response = self.assets.list(&query)?;
        for record in &mut response.assets {
            self.decorate_asset(record);
        }
        Ok(response)
    }
}

#[async_trait]
impl InferenceApi for ControllerState {
    async fn dispatch(&self, task: InferenceTask) -> Result<InferenceOutput> {
        let started = std::time::Instant::now();
        let request_id = task.id;
        let output_asset_task_id = task.id.to_string();
        let result = self
            .forward_to_worker(task.clone())
            .await
            .and_then(|output| {
                self.register_output_assets(request_id, &output_asset_task_id, output)
            });
        if let Err(err) = &result {
            if let Some(store) = &self.store {
                store.record_job_state(&task, JobState::Failed, None, Some(&err.to_string()))?;
            }
        }
        tracing::info!(
            request_id = %request_id,
            controller_dispatch_total_ms = started.elapsed().as_millis() as u64,
            success = result.is_ok(),
            "controller inference dispatch finished"
        );
        result
    }

    async fn create_task(&self, request: CreateTaskRequest) -> Result<TaskStatus> {
        self.create_generic_task(request).await
    }

    async fn start_task(&self, request: StartTaskRequest) -> Result<GenericTaskResult> {
        self.start_generic_task(request).await
    }

    async fn get_task(&self, task_id: String) -> Result<TaskStatus> {
        self.load_task(&task_id).await
    }

    async fn wait_task(&self, request: WaitTaskRequest) -> Result<TaskStatus> {
        self.wait_generic_task(request).await
    }

    async fn sign_assets(&self, request: AssetSignRequest) -> Result<AssetSignResponse> {
        self.sign_assets_batch(request)
    }
    async fn list_models(&self) -> Result<Value> {
        self.installed_models().await
    }
}

#[async_trait]
impl OpenAiApi for ControllerState {
    async fn list_models(&self) -> Result<Vec<ModelSpec>> {
        Ok(self.registry.list().await)
    }
    async fn downloaded_model_ids(&self) -> Option<std::collections::HashSet<String>> {
        let models = AdminApi::list_models(self).await.ok()?;
        Some(
            models
                .into_iter()
                .filter(|info| info.downloaded)
                .map(|info| info.spec.id)
                .collect(),
        )
    }
    async fn dispatch(&self, task: InferenceTask) -> Result<InferenceOutput> {
        let started = std::time::Instant::now();
        let request_id = task.id;
        let output_asset_task_id = task.id.to_string();
        let result = self
            .forward_to_worker(task.clone())
            .await
            .and_then(|output| {
                self.register_output_assets(request_id, &output_asset_task_id, output)
            });
        if let Err(err) = &result {
            if let Some(store) = &self.store {
                store.record_job_state(&task, JobState::Failed, None, Some(&err.to_string()))?;
            }
        }
        tracing::info!(
            request_id = %request_id,
            controller_dispatch_total_ms = started.elapsed().as_millis() as u64,
            success = result.is_ok(),
            "controller OpenAI dispatch finished"
        );
        result
    }

    async fn dispatch_stream(
        &self,
        task: InferenceTask,
    ) -> Result<tokio::sync::mpsc::Receiver<InferenceEvent>> {
        self.forward_to_worker_stream(task).await
    }

    async fn dispatch_direct(&self, task: InferenceTask) -> Result<InferenceOutput> {
        self.forward_to_worker_as(task, true).await
    }

    async fn dispatch_image_tasks(
        &self,
        image: Vec<u8>,
        tasks: Vec<(local_core::TaskKind, Option<String>)>,
    ) -> Result<Vec<Result<InferenceOutput>>> {
        let extension = image_extension(&image, true).ok_or_else(|| {
            InfraError::BadRequest("an image must be PNG, JPEG, BMP, WebP or GIF".to_string())
        })?;
        let file = write_temp_image(self, Bytes::from(image), extension).await?;
        let runs = tasks.into_iter().map(|(kind, model)| {
            let path = file.0.clone();
            async move {
                let input = image_task_input(kind, FileRef::local(path))?;
                self.forward_to_worker_as(InferenceTask::new(kind, model, input), true)
                    .await
            }
        });
        let outputs = futures_util::future::join_all(runs).await;
        drop(file);
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests;
