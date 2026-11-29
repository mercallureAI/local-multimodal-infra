use async_trait::async_trait;
use axum::{
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use local_core::{
    EmbeddingInputType, FileRef, InferenceEvent, InferenceInput, InferenceOutput, InferenceTask,
    ModelSpec, TaskKind,
};
use local_error::{InfraError, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::sync::Arc;

mod chat;
mod moderation;

pub use chat::ChatCompletionRequest;
pub use moderation::{ModerationRequest, ModerationResponse};

/// Largest `/v1/moderations` body (base64 images included).
const MODERATION_MAX_BYTES: usize = 64 * 1024 * 1024;

// async_trait marks the generated methods #[must_use] on a must_use future.
#[allow(clippy::double_must_use)]
#[async_trait]
pub trait OpenAiApi: Send + Sync + 'static {
    async fn list_models(&self) -> Result<Vec<ModelSpec>>;

    /// Ids of the listed models whose files are present; `None` when the
    /// service cannot tell (`GET /v1/models` then leaves `downloaded` out).
    async fn downloaded_model_ids(&self) -> Option<std::collections::HashSet<String>> {
        None
    }
    async fn dispatch(&self, task: InferenceTask) -> Result<InferenceOutput>;

    /// Runs `task` and returns its events as they happen; the last one is
    /// `output` or `error`. Dropping the receiver cancels the inference.
    async fn dispatch_stream(
        &self,
        task: InferenceTask,
    ) -> Result<tokio::sync::mpsc::Receiver<InferenceEvent>> {
        let _ = task;
        Err(InfraError::Unsupported(
            "streaming inference is not available".to_string(),
        ))
    }

    /// As `dispatch`, for checks run per request (moderation): no job record
    /// (a few database writes each, which would cost more than the check).
    async fn dispatch_direct(&self, task: InferenceTask) -> Result<InferenceOutput> {
        self.dispatch(task).await
    }

    /// Runs one-image tasks (`ocr.lines`, `image.nsfw`, ...; with their
    /// model, or any) on `image` (encoded PNG, JPEG, BMP, WebP or GIF bytes),
    /// all at once; one result per task, in order.
    async fn dispatch_image_tasks(
        &self,
        image: Vec<u8>,
        tasks: Vec<(TaskKind, Option<String>)>,
    ) -> Result<Vec<Result<InferenceOutput>>> {
        let _ = (image, tasks);
        Err(InfraError::Unsupported(
            "image tasks are not available".to_string(),
        ))
    }
}

#[derive(Clone)]
pub struct OpenAiApiState {
    pub service: Arc<dyn OpenAiApi>,
}

pub fn router(state: OpenAiApiState) -> Router {
    models_router(state.clone()).merge(inference_router(state))
}

pub fn models_router(state: OpenAiApiState) -> Router {
    Router::new()
        .route("/v1/models", get(list_models))
        .with_state(state)
}

pub fn inference_router(state: OpenAiApiState) -> Router {
    Router::new()
        .route("/v1/audio/transcriptions", post(transcriptions))
        .route("/v1/audio/speech", post(speech))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/chat/completions", post(chat::chat_completions))
        .route(
            "/v1/moderations",
            post(moderation::moderations).layer(DefaultBodyLimit::max(MODERATION_MAX_BYTES)),
        )
        .route("/rerank", post(rerank))
        .route("/v1/rerank", post(rerank))
        .route("/v2/rerank", post(rerank))
        .with_state(state)
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Batch(Vec<String>),
}

impl EmbeddingInput {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(text) => vec![text],
            Self::Batch(texts) => texts,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingsRequest {
    pub model: String,
    pub input: EmbeddingInput,
    #[serde(default)]
    pub encoding_format: Option<String>,
    #[serde(default)]
    pub dimensions: Option<usize>,
    #[serde(default)]
    pub input_type: EmbeddingInputType,
}

#[derive(Debug, Serialize)]
struct EmbeddingObject {
    object: &'static str,
    /// Numbers, or with `encoding_format: base64` their little-endian f32
    /// bytes in base64 (what the OpenAI clients ask for by default).
    embedding: serde_json::Value,
    index: usize,
}

async fn embeddings(
    State(state): State<OpenAiApiState>,
    Json(req): Json<EmbeddingsRequest>,
) -> impl IntoResponse {
    let base64 = match req.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(other) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                format!("encoding_format must be float or base64, got {other:?}"),
            )
        }
    };
    if req.dimensions.is_some_and(|dimensions| dimensions != 384) {
        return error_response(
            StatusCode::BAD_REQUEST,
            "multilingual-e5-small has a fixed 384-dimensional output".to_string(),
        );
    }
    let texts = req.input.into_vec();
    if texts.is_empty() || texts.iter().any(|text| text.trim().is_empty()) {
        return error_response(
            StatusCode::BAD_REQUEST,
            "input must contain one or more non-empty strings".to_string(),
        );
    }
    let model = req.model;
    let task = InferenceTask::new(
        TaskKind::TextEmbed,
        Some(model.clone()),
        InferenceInput::TextEmbed {
            texts,
            input_type: req.input_type,
        },
    );
    match state.service.dispatch(task).await {
        Ok(InferenceOutput::TextEmbeddings {
            embeddings,
            prompt_tokens,
        }) => {
            let data = embeddings
                .into_iter()
                .enumerate()
                .map(|(index, embedding)| EmbeddingObject {
                    object: "embedding",
                    embedding: if base64 {
                        use base64::Engine;
                        let bytes: Vec<u8> = embedding
                            .iter()
                            .flat_map(|value| value.to_le_bytes())
                            .collect();
                        base64::engine::general_purpose::STANDARD
                            .encode(bytes)
                            .into()
                    } else {
                        embedding.into()
                    },
                    index,
                })
                .collect::<Vec<_>>();
            (
                StatusCode::OK,
                Json(json!({
                    "object": "list",
                    "data": data,
                    "model": model,
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "total_tokens": prompt_tokens
                    }
                })),
            )
                .into_response()
        }
        Ok(other) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("unexpected inference output: {other:?}"),
        ),
        Err(err) => error_response(StatusCode::NOT_IMPLEMENTED, err.to_string()),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct RerankRequest {
    pub model: String,
    pub query: String,
    pub documents: Vec<String>,
    #[serde(default)]
    pub top_n: Option<usize>,
}

async fn rerank(
    State(state): State<OpenAiApiState>,
    Json(req): Json<RerankRequest>,
) -> impl IntoResponse {
    if req.query.trim().is_empty()
        || req.documents.is_empty()
        || req
            .documents
            .iter()
            .any(|document| document.trim().is_empty())
    {
        return error_response(
            StatusCode::BAD_REQUEST,
            "query and documents must contain non-empty strings".to_string(),
        );
    }
    let model = req.model;
    let task = InferenceTask::new(
        TaskKind::TextRerank,
        Some(model.clone()),
        InferenceInput::TextRerank {
            query: req.query,
            documents: req.documents,
            top_n: req.top_n,
        },
    );
    let response_id = format!("rerank-{}", task.id);
    match state.service.dispatch(task).await {
        Ok(InferenceOutput::TextRerank {
            results,
            total_tokens,
        }) => (
            StatusCode::OK,
            Json(json!({
                "id": response_id,
                "model": model,
                "usage": { "total_tokens": total_tokens },
                "results": results.into_iter().map(|result| json!({
                    "index": result.index,
                    "document": { "text": result.document },
                    "relevance_score": result.relevance_score
                })).collect::<Vec<_>>()
            })),
        )
            .into_response(),
        Ok(other) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("unexpected inference output: {other:?}"),
        ),
        Err(err) => error_response(StatusCode::NOT_IMPLEMENTED, err.to_string()),
    }
}

#[derive(Debug, Serialize)]
struct ModelListResponse {
    object: &'static str,
    data: Vec<ModelObject>,
}

#[derive(Debug, Serialize)]
struct ModelObject {
    id: String,
    object: &'static str,
    owned_by: &'static str,
    // Not in the OpenAI schema; clients that only read `id` ignore them.
    name: String,
    task_kinds: Vec<TaskKind>,
    enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    downloaded: Option<bool>,
}

async fn list_models(State(state): State<OpenAiApiState>) -> impl IntoResponse {
    match state.service.list_models().await {
        Ok(mut models) => {
            let downloaded = state.service.downloaded_model_ids().await;
            models.sort_by(|a, b| a.id.cmp(&b.id));
            (
                StatusCode::OK,
                Json(json!(ModelListResponse {
                    object: "list",
                    data: models
                        .into_iter()
                        .map(|m| ModelObject {
                            downloaded: downloaded.as_ref().map(|ids| ids.contains(&m.id)),
                            id: m.id,
                            object: "model",
                            owned_by: "local",
                            name: m.name,
                            task_kinds: m.task_kinds,
                            enabled: m.enabled,
                        })
                        .collect()
                })),
            )
                .into_response()
        }
        Err(err) => error_response(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TranscriptionRequest {
    pub model: String,
    #[serde(default)]
    pub file: Option<FileRef>,
    #[serde(default)]
    pub path: Option<std::path::PathBuf>,
}

#[derive(Debug, Serialize)]
struct TranscriptionResponse {
    text: String,
}

async fn transcriptions(
    State(state): State<OpenAiApiState>,
    Json(req): Json<TranscriptionRequest>,
) -> impl IntoResponse {
    let audio = req.file.unwrap_or_else(|| FileRef {
        path: req.path,
        ..FileRef::default()
    });
    let task = InferenceTask::new(
        TaskKind::AsrTranscribe,
        Some(req.model),
        InferenceInput::AsrTranscribe { audio },
    );
    match state.service.dispatch(task).await {
        Ok(InferenceOutput::AsrTranscription { text, .. }) => {
            (StatusCode::OK, Json(json!(TranscriptionResponse { text }))).into_response()
        }
        Ok(other) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("unexpected inference output: {other:?}"),
        ),
        Err(err) => error_response(StatusCode::NOT_IMPLEMENTED, err.to_string()),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpeechRequest {
    pub model: String,
    #[serde(default, alias = "input")]
    pub text: Option<String>,
    #[serde(default)]
    pub reference_audio: Option<FileRef>,
    #[serde(default)]
    pub reference_path: Option<std::path::PathBuf>,
    /// Remaining fields (for example `language`, `emotion_vector`, `speed`,
    /// `seed`) are forwarded to the adapter as task params.
    #[serde(flatten)]
    pub params: std::collections::BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Serialize)]
struct SpeechResponse {
    audio: FileRef,
}

async fn speech(
    State(state): State<OpenAiApiState>,
    Json(req): Json<SpeechRequest>,
) -> impl IntoResponse {
    let text = match req.text {
        Some(text) if !text.trim().is_empty() => text,
        _ => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "speech input/text is required".to_string(),
            )
        }
    };
    let reference_audio = req.reference_audio.or_else(|| {
        req.reference_path.map(|path| FileRef {
            path: Some(path),
            ..FileRef::default()
        })
    });
    let mut task = InferenceTask::new(
        TaskKind::TtsSynthesize,
        Some(req.model),
        InferenceInput::TtsSynthesize {
            text,
            reference_audio,
        },
    );
    task.params = req.params;
    match state.service.dispatch(task).await {
        Ok(InferenceOutput::TtsAudio { audio }) => {
            (StatusCode::OK, Json(json!(SpeechResponse { audio }))).into_response()
        }
        Ok(other) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("unexpected inference output: {other:?}"),
        ),
        Err(err) => error_response(StatusCode::NOT_IMPLEMENTED, err.to_string()),
    }
}

fn error_response(status: StatusCode, message: String) -> axum::response::Response {
    (
        status,
        Json(json!({ "error": { "message": message, "type": "local_inference_error" } })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::{to_bytes, Body},
        http::{Request, StatusCode},
    };
    use local_core::{
        AdapterKind, BackendKind, LoadPolicy, ResourceRequirement, RuntimePolicy, TaskKind,
    };
    use std::{collections::BTreeMap, sync::Mutex};
    use tower::ServiceExt;

    #[derive(Default)]
    struct RecordingOpenAiApi {
        tasks: Mutex<Vec<InferenceTask>>,
    }

    #[async_trait::async_trait]
    impl OpenAiApi for RecordingOpenAiApi {
        async fn list_models(&self) -> Result<Vec<ModelSpec>> {
            Ok(vec![ModelSpec {
                id: "sensevoice-small-onnx".to_string(),
                name: "FunASR SenseVoiceSmall ONNX".to_string(),
                enabled: true,
                task_kinds: vec![TaskKind::AsrTranscribe],
                adapter: AdapterKind::SenseVoiceAsr,
                backend: BackendKind::Ort,
                artifacts: Vec::new(),
                runtime: RuntimePolicy {
                    provider_order: vec!["cpu".to_string()],
                    max_concurrency: 1,
                    idle_ttl_sec: 300,
                },
                resources: ResourceRequirement::default(),
                load_policy: LoadPolicy::default(),
                metadata: BTreeMap::new(),
            }])
        }

        async fn dispatch(&self, task: InferenceTask) -> Result<InferenceOutput> {
            let kind = task.kind;
            self.tasks.lock().expect("tasks lock").push(task);
            Ok(match kind {
                TaskKind::AsrTranscribe => InferenceOutput::AsrTranscription {
                    text: "ok".to_string(),
                    timestamped_text: None,
                    segments: Vec::new(),
                    speakers: Vec::new(),
                    speaker_embedding: None,
                },
                TaskKind::TtsSynthesize => InferenceOutput::TtsAudio {
                    audio: FileRef {
                        path: Some(std::path::PathBuf::from("workdir/data/speech.wav")),
                        mime: Some("audio/wav".to_string()),
                        ..FileRef::default()
                    },
                },
                TaskKind::ObjectDetect => InferenceOutput::ObjectDetections {
                    objects: Vec::new(),
                },
                TaskKind::TextEmbed => InferenceOutput::TextEmbeddings {
                    embeddings: vec![vec![0.25; 384]],
                    prompt_tokens: 3,
                },
                TaskKind::TextRerank => InferenceOutput::TextRerank {
                    results: vec![local_core::RerankResult {
                        index: 0,
                        relevance_score: 0.9,
                        document: "doc".to_string(),
                    }],
                    total_tokens: 5,
                },
                TaskKind::ChatComplete => chat_output(),
                TaskKind::OcrRecognize => InferenceOutput::OcrText {
                    text: "ok".to_string(),
                    documents: Vec::new(),
                },
                TaskKind::OcrLines => InferenceOutput::OcrLines { lines: Vec::new() },
                TaskKind::TextModerate => InferenceOutput::TextModerations {
                    results: Vec::new(),
                },
                TaskKind::ImageNsfw => InferenceOutput::ImageNsfw {
                    nsfw: 0.0,
                    scores: Vec::new(),
                },
                TaskKind::DepthEstimate => InferenceOutput::DepthMap {
                    cols: 1,
                    rows: 1,
                    max_depth: 20.0,
                    depth: vec![1.0],
                },
                TaskKind::VoiceRealtime => InferenceOutput::Accepted {
                    job_id: "unsupported-test".to_string(),
                },
            })
        }

        async fn dispatch_stream(
            &self,
            task: InferenceTask,
        ) -> Result<tokio::sync::mpsc::Receiver<InferenceEvent>> {
            self.tasks.lock().expect("tasks lock").push(task);
            let (sender, receiver) = tokio::sync::mpsc::channel(8);
            for event in [
                InferenceEvent::ChatDelta {
                    content: "你好".to_string(),
                },
                InferenceEvent::ChatToolCall {
                    index: 0,
                    call: local_core::ChatToolCall {
                        id: "call_1".to_string(),
                        name: "silence".to_string(),
                        arguments: "{}".to_string(),
                    },
                },
                InferenceEvent::Output {
                    output: chat_output(),
                },
            ] {
                sender.send(event).await.expect("send");
            }
            Ok(receiver)
        }
    }

    fn chat_output() -> InferenceOutput {
        InferenceOutput::ChatCompletion {
            content: "你好".to_string(),
            tool_calls: vec![local_core::ChatToolCall {
                id: "call_1".to_string(),
                name: "silence".to_string(),
                arguments: "{}".to_string(),
            }],
            finish_reason: local_core::ChatFinishReason::ToolCalls,
            usage: local_core::ChatUsage {
                prompt_tokens: 10,
                cached_prompt_tokens: 4,
                completion_tokens: 3,
            },
            timings: local_core::ChatTimings::default(),
        }
    }

    const CHAT_BODY: &str = r#"{"model":"qwen3","messages":[{"role":"system","content":"s"},{"role":"user","content":[{"type":"text","text":"hi"}]},{"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function","function":{"name":"backend_task","arguments":"{\"task\":\"x\"}"}}]},{"role":"tool","tool_call_id":"c","content":"done"}],"tools":[{"type":"function","function":{"name":"silence","parameters":{}}}],"max_tokens":32,"stop":"END","logit_bias":{"151657":2.5},"tool_bias":{"silence":4}STREAM}"#;

    async fn chat_request(app: axum::Router, stream: bool) -> (StatusCode, String) {
        let body = CHAT_BODY.replace(
            "STREAM",
            if stream {
                r#","stream":true,"stream_options":{"include_usage":true}"#
            } else {
                ""
            },
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .expect("request"),
            )
            .await
            .expect("response");
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        (status, String::from_utf8(body.to_vec()).expect("utf8"))
    }

    #[tokio::test]
    async fn models_list_their_task_kinds_and_state() {
        let app = router(OpenAiApiState {
            service: std::sync::Arc::new(RecordingOpenAiApi::default()),
        });
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let payload: serde_json::Value = serde_json::from_slice(&body).expect("json");
        let model = &payload["data"][0];
        assert_eq!(model["id"], "sensevoice-small-onnx");
        assert_eq!(model["object"], "model");
        assert_eq!(model["name"], "FunASR SenseVoiceSmall ONNX");
        assert_eq!(model["task_kinds"], serde_json::json!(["asr.transcribe"]));
        assert_eq!(model["enabled"], true);
        // The test service cannot tell whether files are present.
        assert!(model.get("downloaded").is_none());
    }

    #[tokio::test]
    async fn chat_completions_maps_openai_messages_and_result() {
        let service = std::sync::Arc::new(RecordingOpenAiApi::default());
        let app = router(OpenAiApiState {
            service: service.clone(),
        });
        let (status, body) = chat_request(app, false).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let payload: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(payload["object"], "chat.completion");
        assert_eq!(payload["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(payload["choices"][0]["message"]["content"], "你好");
        assert_eq!(
            payload["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "silence"
        );
        assert_eq!(payload["usage"]["total_tokens"], 13);
        assert_eq!(
            payload["usage"]["prompt_tokens_details"]["cached_tokens"],
            4
        );

        let tasks = service.tasks.lock().expect("tasks");
        let InferenceInput::ChatComplete {
            messages,
            tools,
            options,
        } = &tasks[0].input
        else {
            panic!("not a chat task");
        };
        assert_eq!(tasks[0].kind, TaskKind::ChatComplete);
        assert_eq!(messages[1].content.as_deref(), Some("hi"));
        assert_eq!(messages[2].content, None);
        assert_eq!(messages[2].tool_calls[0].arguments, r#"{"task":"x"}"#);
        assert_eq!(messages[3].tool_call_id.as_deref(), Some("c"));
        assert_eq!(tools.len(), 1);
        assert_eq!(options.max_tokens, Some(32));
        assert_eq!(options.stop, vec!["END".to_string()]);
        assert_eq!(options.logit_bias.get(&151657), Some(&2.5));
        assert_eq!(options.tool_bias.get("silence"), Some(&4.0));
    }

    #[tokio::test]
    async fn chat_completions_stream_as_server_sent_events() {
        let service = std::sync::Arc::new(RecordingOpenAiApi::default());
        let app = router(OpenAiApiState { service });
        let (status, body) = chat_request(app, true).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let data = body
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .collect::<Vec<_>>();
        assert_eq!(data.last(), Some(&"[DONE]"));
        let chunks = data[..data.len() - 1]
            .iter()
            .map(|chunk| serde_json::from_str::<serde_json::Value>(chunk).expect("chunk"))
            .collect::<Vec<_>>();
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(chunks[1]["choices"][0]["delta"]["content"], "你好");
        assert_eq!(
            chunks[2]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            "silence"
        );
        assert_eq!(chunks[3]["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(chunks[4]["usage"]["completion_tokens"], 3);
    }

    #[tokio::test]
    async fn audio_transcriptions_route_dispatches_asr_task() {
        let service = std::sync::Arc::new(RecordingOpenAiApi::default());
        let app = router(OpenAiApiState {
            service: service.clone(),
        });

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/audio/transcriptions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model":"sensevoice-small-onnx","path":"./audio.wav"}"#,
                    ))
                    .expect("request"),
            )
            .await
            .expect("response");

        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        assert!(
            std::str::from_utf8(&body).expect("utf8").contains("ok"),
            "{}",
            std::str::from_utf8(&body).unwrap_or("<non-utf8>")
        );

        let tasks = service.tasks.lock().expect("tasks lock");
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].kind, TaskKind::AsrTranscribe);
        assert_eq!(tasks[0].model_id.as_deref(), Some("sensevoice-small-onnx"));
        match &tasks[0].input {
            InferenceInput::AsrTranscribe { audio } => {
                assert_eq!(
                    audio.path.as_deref(),
                    Some(std::path::Path::new("./audio.wav"))
                );
            }
            other => panic!("unexpected input: {other:?}"),
        }
    }

    #[tokio::test]
    async fn audio_speech_route_dispatches_tts_task_and_returns_file_ref() {
        let service = std::sync::Arc::new(RecordingOpenAiApi::default());
        let app = router(OpenAiApiState {
            service: service.clone(),
        });

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/audio/speech")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model":"indextts-1.5-onnx","input":"hello","reference_path":"./ref.wav"}"#,
                    ))
                    .expect("request"),
            )
            .await
            .expect("response");

        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let payload: serde_json::Value = serde_json::from_slice(&body).expect("json response");
        assert_eq!(
            payload
                .get("audio")
                .and_then(|audio| audio.get("path"))
                .and_then(serde_json::Value::as_str),
            Some("workdir/data/speech.wav")
        );

        let tasks = service.tasks.lock().expect("tasks lock");
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].kind, TaskKind::TtsSynthesize);
        assert_eq!(tasks[0].model_id.as_deref(), Some("indextts-1.5-onnx"));
        match &tasks[0].input {
            InferenceInput::TtsSynthesize {
                text,
                reference_audio,
            } => {
                assert_eq!(text, "hello");
                assert_eq!(
                    reference_audio
                        .as_ref()
                        .and_then(|file| file.path.as_deref()),
                    Some(std::path::Path::new("./ref.wav"))
                );
            }
            other => panic!("unexpected input: {other:?}"),
        }
    }

    #[tokio::test]
    async fn audio_speech_route_forwards_extra_fields_as_params() {
        let service = std::sync::Arc::new(RecordingOpenAiApi::default());
        let app = router(OpenAiApiState {
            service: service.clone(),
        });
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/audio/speech")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model":"indextts-2.5-onnx","input":"你好","reference_path":"./ref.wav","language":"zh","speed":1.25,"emotion_vector":{"happy":0.6}}"#,
                    ))
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let tasks = service.tasks.lock().expect("tasks lock");
        let params = &tasks[0].params;
        assert_eq!(params.get("language"), Some(&serde_json::json!("zh")));
        assert_eq!(params.get("speed"), Some(&serde_json::json!(1.25)));
        assert_eq!(
            params.get("emotion_vector"),
            Some(&serde_json::json!({"happy": 0.6}))
        );
        assert!(!params.contains_key("model") && !params.contains_key("input"));
    }

    #[tokio::test]
    async fn embeddings_route_is_openai_compatible() {
        let service = std::sync::Arc::new(RecordingOpenAiApi::default());
        let app = router(OpenAiApiState {
            service: service.clone(),
        });
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model":"multilingual-e5-small-onnx","input":["hello"],"input_type":"query"}"#,
                    ))
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let payload: serde_json::Value = serde_json::from_slice(&body).expect("json");
        assert_eq!(payload["object"], "list");
        assert_eq!(payload["data"][0]["object"], "embedding");
        assert_eq!(
            payload["data"][0]["embedding"].as_array().unwrap().len(),
            384
        );
        assert_eq!(payload["usage"]["prompt_tokens"], 3);
        let tasks = service.tasks.lock().expect("tasks");
        assert_eq!(tasks[0].kind, TaskKind::TextEmbed);
    }

    #[tokio::test]
    async fn embeddings_come_as_base64_when_asked() {
        use base64::Engine;
        let service = std::sync::Arc::new(RecordingOpenAiApi::default());
        let app = router(OpenAiApiState { service });
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model":"multilingual-e5-small-onnx","input":"hello","encoding_format":"base64"}"#,
                    ))
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let payload: serde_json::Value = serde_json::from_slice(&body).expect("json");
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(
                payload["data"][0]["embedding"]
                    .as_str()
                    .expect("a base64 string"),
            )
            .expect("base64");
        assert_eq!(bytes.len(), 384 * 4);
    }

    #[tokio::test]
    async fn rerank_route_matches_vllm_shape() {
        let service = std::sync::Arc::new(RecordingOpenAiApi::default());
        let app = router(OpenAiApiState {
            service: service.clone(),
        });
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/rerank")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model":"mmarco-minilm-l12-onnx","query":"q","documents":["doc"],"top_n":1}"#,
                    ))
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let payload: serde_json::Value = serde_json::from_slice(&body).expect("json");
        assert!(payload["id"].as_str().unwrap().starts_with("rerank-"));
        assert_eq!(payload["results"][0]["document"]["text"], "doc");
        assert_eq!(payload["usage"]["total_tokens"], 5);
    }
}
