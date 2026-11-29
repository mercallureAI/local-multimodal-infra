use super::*;
use rmcp::{
    model::*,
    service::RequestContext,
    transport::streamable_http_server::{
        session::local::LocalSessionManager, StreamableHttpServerConfig, StreamableHttpService,
    },
    ErrorData, RoleServer, ServerHandler,
};
use serde_json::{Map, Value};

const INFER_INSTRUCTIONS: &str = "Local multimodal inference as tasks. \
1. list_models: the installed models, their task kinds, and what each task kind takes (files, params) and returns. \
2. Without files: run_task {task_kind, model, params} returns the result. \
3. With files: create_task {task_kind, model, files, params}, POST each file's raw bytes to its uploads[].upload_url, then start_task {task_id} (it waits and returns the result). \
Alternatively upload through sign_assets and pass the returned uri as files[].asset_uri to run_task. \
Results are in output (output.type names its shape); generated files (speech audio) carry a download URL. \
Results come back whole, however long: save a large one to a file rather than reading it all.";

impl ControllerState {
    /// The models a task can use now (enabled, downloaded) with their task
    /// kinds, and what each of those kinds takes and returns.
    pub(super) async fn installed_models(&self) -> Result<Value> {
        let mut models = Vec::new();
        let mut task_kinds = Map::new();
        for info in AdminApi::list_models(self).await? {
            // Downloaded: every artifact recorded, or present with its
            // pinned size (the store's status, which does not hash).
            if !info.spec.enabled || !info.downloaded {
                continue;
            }
            let kinds = info
                .spec
                .task_kinds
                .iter()
                .copied()
                // Served over the /v1/realtime WebSocket, not as a task.
                .filter(|kind| *kind != local_core::TaskKind::VoiceRealtime)
                .collect::<Vec<_>>();
            if kinds.is_empty() {
                continue;
            }
            for kind in &kinds {
                if let Value::String(name) = json!(kind) {
                    task_kinds
                        .entry(name)
                        .or_insert_with(|| task_kind_guide(*kind));
                }
            }
            models.push(json!({
                "id": info.spec.id,
                "name": info.spec.name,
                "task_kinds": kinds,
                "auto_select": info.spec.auto_selectable(),
            }));
        }
        Ok(json!({ "models": models, "task_kinds": task_kinds }))
    }

    pub fn standard_mcp_app(self) -> Router {
        let admin = standard_mcp_router(
            "/mcp/admin",
            self.clone(),
            McpAccess::Admin,
            ApiAuth::Required {
                tokens: self.admin_token.clone().into_iter().collect(),
                header_name: "x-local-admin-token",
                missing_configuration: true,
            },
        );
        let infer_auth = ApiAuth::inference(&self.mcp_infer_tokens);
        let infer = standard_mcp_router("/mcp/infer", self, McpAccess::Infer, infer_auth);
        Router::new().merge(admin).merge(infer)
    }
}

fn standard_mcp_router(
    path: &'static str,
    state: ControllerState,
    access: McpAccess,
    auth: ApiAuth,
) -> Router {
    let server = StandardMcpServer { state, access };
    let config = StreamableHttpServerConfig {
        stateful_mode: false,
        ..Default::default()
    };
    let service = StreamableHttpService::new(
        move || Ok(server.clone()),
        LocalSessionManager::default().into(),
        config,
    );
    Router::new()
        .nest_service(path, service)
        .layer(axum::middleware::from_fn_with_state(auth, authorize_api))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum McpAccess {
    Admin,
    Infer,
}

#[derive(Clone)]
pub(super) enum ApiAuth {
    Open,
    Required {
        tokens: Vec<String>,
        header_name: &'static str,
        missing_configuration: bool,
    },
}

impl ApiAuth {
    pub(super) fn inference(tokens: &[String]) -> Self {
        if tokens.is_empty() {
            Self::Open
        } else {
            Self::Required {
                tokens: tokens.to_vec(),
                header_name: "x-local-infer-token",
                missing_configuration: false,
            }
        }
    }
}

pub(super) async fn authorize_api(
    State(auth): State<ApiAuth>,
    headers: HeaderMap,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let ApiAuth::Required {
        tokens,
        header_name,
        missing_configuration,
    } = auth
    else {
        return next.run(request).await;
    };
    if missing_configuration && tokens.is_empty() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "admin token is not configured" })),
        )
            .into_response();
    }
    let provided = headers
        .get(header_name)
        .and_then(|value| value.to_str().ok())
        .or_else(|| bearer_token(&headers));
    if provided.is_some_and(|provided| tokens.iter().any(|token| token == provided)) {
        next.run(request).await
    } else {
        (
            StatusCode::UNAUTHORIZED,
            [(header::WWW_AUTHENTICATE, "Bearer")],
            Json(json!({ "error": "missing or invalid API token" })),
        )
            .into_response()
    }
}

fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
}

#[derive(Clone)]
struct StandardMcpServer {
    state: ControllerState,
    access: McpAccess,
}

impl ServerHandler for StandardMcpServer {
    fn get_info(&self) -> ServerInfo {
        ServerInfo {
            protocol_version: ProtocolVersion::default(),
            capabilities: ServerCapabilities::builder().enable_tools().build(),
            server_info: Implementation {
                name: format!("local-controller-{}-mcp", self.access.label()),
                title: Some(format!("local Controller {} MCP", self.access.label())),
                version: env!("CARGO_PKG_VERSION").to_string(),
                description: Some("Standard MCP adapter for the local controller".to_string()),
                icons: None,
                website_url: None,
            },
            instructions: Some(match self.access {
                McpAccess::Infer => INFER_INSTRUCTIONS.to_string(),
                McpAccess::Admin => {
                    "Standard MCP admin tools for the local controller: models, downloads, nodes and assets."
                        .to_string()
                }
            }),
        }
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> std::result::Result<ListToolsResult, ErrorData> {
        Ok(ListToolsResult {
            tools: tool_definitions(self.access),
            next_cursor: None,
            meta: None,
        })
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> std::result::Result<CallToolResult, ErrorData> {
        let arguments = Value::Object(request.arguments.unwrap_or_default());
        match self.call_tool_json(request.name.as_ref(), arguments).await {
            Ok(value) => Ok(success_json(value)?),
            Err(err) if is_unknown_tool_error(&err) => Err(ErrorData::new(
                ErrorCode::METHOD_NOT_FOUND,
                err.to_string(),
                None,
            )),
            Err(err) => Ok(CallToolResult::error(vec![Content::text(err.to_string())])),
        }
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        tool_definitions(self.access)
            .into_iter()
            .find(|tool| tool.name.as_ref() == name)
    }
}

impl StandardMcpServer {
    async fn call_tool_json(&self, name: &str, arguments: Value) -> Result<Value> {
        if !self.access.allows(name) {
            return Err(InfraError::BadRequest(format!("unknown MCP tool `{name}`")));
        }
        let arguments = without_retired_arguments(name, arguments);
        let value = match name {
            "create_task" => {
                let request = serde_json::from_value::<CreateTaskRequest>(arguments)?;
                Ok(json!(
                    InferenceApi::create_task(&self.state, request).await?
                ))
            }
            "start_task" => {
                let request = serde_json::from_value::<StartTaskRequest>(arguments)?;
                Ok(json!(InferenceApi::start_task(&self.state, request).await?))
            }
            "get_task" => {
                let task_id = task_id_param(&arguments)?;
                Ok(json!(InferenceApi::get_task(&self.state, task_id).await?))
            }
            "wait_task" => {
                let request = serde_json::from_value::<WaitTaskRequest>(arguments)?;
                Ok(json!(InferenceApi::wait_task(&self.state, request).await?))
            }
            "run_task" => {
                let request = serde_json::from_value::<CreateTaskRequest>(arguments)?;
                Ok(json!(InferenceApi::run_task(&self.state, request).await?))
            }
            "sign_assets" => {
                let request = serde_json::from_value::<AssetSignRequest>(arguments)?;
                Ok(json!(
                    InferenceApi::sign_assets(&self.state, request).await?
                ))
            }
            "list_models" if self.access == McpAccess::Infer => self.state.installed_models().await,
            "list_models" => Ok(json!(AdminApi::list_models(&self.state).await?)),
            "get_model" => Ok(json!(
                AdminApi::get_model(&self.state, required_id_value(&arguments)).await?
            )),
            "add_model" | "upsert_model" => {
                let spec = parse_model_spec_value(&arguments)?;
                Ok(json!(AdminApi::upsert_model(&self.state, spec).await?))
            }
            "download_model" => Ok(json!(
                AdminApi::download_model(&self.state, required_id_value(&arguments)).await?
            )),
            "get_model_download_status" => Ok(json!(
                AdminApi::get_model_download_status(&self.state, required_id_value(&arguments))
                    .await?
            )),
            "enable_model" => Ok(json!(
                AdminApi::enable_model(&self.state, required_id_value(&arguments)).await?
            )),
            "disable_model" => Ok(json!(
                AdminApi::disable_model(&self.state, required_id_value(&arguments)).await?
            )),
            "list_nodes" => Ok(json!(AdminApi::list_nodes(&self.state).await?)),
            "get_cluster_status" => AdminApi::get_cluster_status(&self.state).await,
            "list_assets" | "search_assets" => {
                let query = serde_json::from_value::<AssetListQuery>(arguments)?;
                Ok(json!(AdminApi::list_assets(&self.state, query).await?))
            }
            other => Err(InfraError::BadRequest(format!(
                "unknown MCP tool `{other}`"
            ))),
        }?;
        Ok(self.present_inference_result(name, value))
    }

    /// A task result as the tools return it: whole (a client that wants it in
    /// a file writes one), with fresh signed URLs for the files it links.
    fn present_inference_result(&self, name: &str, mut value: Value) -> Value {
        if is_inference_result_tool(name) {
            self.refresh_asset_urls(&mut value);
        }
        value
    }

    /// Gives every stored asset in a task result (an `assets://` uri, such as
    /// speech a task generated) a fresh signed download URL: the URL saved
    /// with the task stops working DEFAULT_ASSET_URL_TTL_SECS after the task
    /// ends, and a result is often read later.
    fn refresh_asset_urls(&self, value: &mut Value) {
        match value {
            Value::Object(object) => {
                let uri = object
                    .get("uri")
                    .and_then(Value::as_str)
                    .filter(|uri| uri.starts_with("assets://"))
                    .map(str::to_string);
                if let Some(uri) = uri {
                    let signed = self.state.sign_asset_url_public(AssetSignItem {
                        operation: AssetUrlOperation::Download,
                        kind: None,
                        path: None,
                        uri: Some(uri),
                        content_type: None,
                        ttl_sec: None,
                        expires: None,
                        url_ttl_sec: None,
                    });
                    if let Ok(signed) = signed {
                        object.insert("url".to_string(), json!(signed.signed_url));
                    }
                }
                for child in object.values_mut() {
                    self.refresh_asset_urls(child);
                }
            }
            Value::Array(items) => {
                for item in items {
                    self.refresh_asset_urls(item);
                }
            }
            _ => {}
        }
    }
}

/// Drops `with_url_result`, which the task tools took before they returned
/// every result whole, so clients still sending it keep working.
fn without_retired_arguments(name: &str, mut arguments: Value) -> Value {
    if is_inference_result_tool(name) {
        if let Some(object) = arguments.as_object_mut() {
            object.remove("with_url_result");
        }
    }
    arguments
}

fn is_inference_result_tool(name: &str) -> bool {
    matches!(
        name,
        "create_task" | "start_task" | "get_task" | "wait_task" | "run_task"
    )
}

impl McpAccess {
    fn label(self) -> &'static str {
        match self {
            Self::Admin => "admin",
            Self::Infer => "inference",
        }
    }

    fn allows(self, name: &str) -> bool {
        match self {
            Self::Admin => matches!(
                name,
                "list_models"
                    | "get_model"
                    | "add_model"
                    | "upsert_model"
                    | "download_model"
                    | "get_model_download_status"
                    | "enable_model"
                    | "disable_model"
                    | "list_nodes"
                    | "get_cluster_status"
                    | "list_assets"
                    | "search_assets"
            ),
            Self::Infer => matches!(
                name,
                "list_models"
                    | "create_task"
                    | "start_task"
                    | "get_task"
                    | "wait_task"
                    | "run_task"
                    | "sign_assets"
            ),
        }
    }
}

fn is_unknown_tool_error(err: &InfraError) -> bool {
    matches!(err, InfraError::BadRequest(message) if message.starts_with("unknown MCP tool `"))
}

fn success_json(value: Value) -> std::result::Result<CallToolResult, ErrorData> {
    Ok(CallToolResult::success(vec![Content::json(value)?]))
}

fn task_id_param(params: &Value) -> Result<String> {
    params
        .get("task_id")
        .and_then(Value::as_str)
        .or_else(|| params.as_str())
        .map(str::to_string)
        .ok_or_else(|| InfraError::BadRequest("params.task_id is required".to_string()))
}

fn parse_model_spec_value(params: &Value) -> Result<ModelSpec> {
    if let Some(spec) = params.get("spec") {
        Ok(serde_json::from_value(spec.clone())?)
    } else {
        Ok(serde_json::from_value(params.clone())?)
    }
}

fn required_id_value(params: &Value) -> &str {
    params
        .get("id")
        .and_then(Value::as_str)
        .or_else(|| params.get("model_id").and_then(Value::as_str))
        .unwrap_or("")
}

fn tool_definitions(access: McpAccess) -> Vec<Tool> {
    let task_request = || {
        object_schema(&[
            ("task_kind", task_kind_schema()),
            (
                "model",
                described(
                    string_schema(),
                    "Model id from list_models; omit for the default model of task_kind.",
                ),
            ),
            (
                "files",
                described(
                    array_of(task_file_schema()),
                    "Input files, e.g. [{\"name\": \"photo.jpg\", \"role\": \"image\", \"mime\": \"image/jpeg\", \"required\": true}]; give an \"asset_uri\" from sign_assets instead of uploading to the task.",
                ),
            ),
            (
                "params",
                described(
                    object_schema(&[]),
                    "Task inputs and options of task_kind, as list_models describes.",
                ),
            ),
            ("wait_timeout_sec", number_schema()),
        ])
    };
    let list_models = match access {
        McpAccess::Infer => tool(
            "list_models",
            "List the installed models (enabled, files present) with the task kinds each runs, and for every task kind the files and params it takes and the output it returns. Call this first.",
            object_schema(&[]),
        ),
        McpAccess::Admin => tool("list_models", "List configured models.", object_schema(&[])),
    };
    vec![
        list_models,
        tool(
            "run_task",
            "Run a task in one call: create it, start it and wait for its result. For tasks without files (texts, chat, speech without a reference voice) or with files given as asset_uri from sign_assets.",
            task_request(),
        ),
        tool(
            "create_task",
            "Create a task that takes files. Returns uploads[]: POST each file's raw bytes to its upload_url, then call start_task.",
            task_request(),
        ),
        tool(
            "start_task",
            "Start a created task once its files are uploaded; wait=true (the default) returns the result.",
            object_schema(&[
                ("task_id", string_schema()),
                ("wait", bool_schema()),
                ("timeout_sec", number_schema()),
            ]),
        ),
        tool(
            "wait_task",
            "Wait until a started task finishes; returns its state, output and files.",
            object_schema(&[
                ("task_id", string_schema()),
                ("timeout_sec", number_schema()),
            ]),
        ),
        tool(
            "get_task",
            "Return a task's current state, upload slots, output and files without waiting.",
            object_schema(&[
                ("task_id", string_schema()),
            ]),
        ),
        tool(
            "sign_assets",
            "Create signed URLs: operation \"upload\" (POST the bytes to the URL, then pass the returned uri as a task file's asset_uri) or \"download\" (GET an asset by its uri).",
            asset_sign_schema(),
        ),
        tool(
            "get_model",
            "Get a configured model by id/model_id.",
            id_schema(),
        ),
        tool(
            "add_model",
            "Alias for upsert_model.",
            object_schema(&[("spec", object_schema(&[]))]),
        ),
        tool(
            "upsert_model",
            "Insert or update a ModelSpec.",
            object_schema(&[("spec", object_schema(&[]))]),
        ),
        tool(
            "download_model",
            "Queue an asynchronous artifact download for a model. Concurrent and already-complete requests are deduplicated.",
            id_schema(),
        ),
        tool(
            "get_model_download_status",
            "Return aggregate and per-artifact local download status for a model id/model_id.",
            id_schema(),
        ),
        tool(
            "enable_model",
            "Enable a model by id/model_id.",
            id_schema(),
        ),
        tool(
            "disable_model",
            "Disable a model by id/model_id.",
            id_schema(),
        ),
        tool(
            "list_nodes",
            "List registered worker nodes.",
            object_schema(&[]),
        ),
        tool(
            "get_cluster_status",
            "Return controller cluster status.",
            object_schema(&[]),
        ),
        tool(
            "list_assets",
            "List known material/artifact assets.",
            asset_list_schema(),
        ),
        tool(
            "search_assets",
            "Alias for list_assets.",
            asset_list_schema(),
        ),
    ]
    .into_iter()
    .filter(|tool| access.allows(tool.name.as_ref()))
    .collect()
}

fn tool(name: &'static str, description: &'static str, schema: JsonObject) -> Tool {
    Tool::new(name, description, schema)
}

fn object_schema(properties: &[(&str, JsonObject)]) -> JsonObject {
    let mut schema = Map::new();
    schema.insert("type".to_string(), json!("object"));
    let props = properties
        .iter()
        .map(|(key, value)| ((*key).to_string(), Value::Object(value.clone())))
        .collect();
    schema.insert("properties".to_string(), Value::Object(props));
    schema.insert("additionalProperties".to_string(), json!(true));
    schema
}

fn asset_sign_schema() -> JsonObject {
    object_schema(&[(
        "items",
        described(
            array_of(asset_sign_item_schema()),
            "e.g. [{\"operation\": \"upload\", \"kind\": \"material\", \"path\": \"photo.jpg\", \"content_type\": \"image/jpeg\"}]",
        ),
    )])
}

/// One `sign_assets` item, as `AssetSignItem` reads it.
fn asset_sign_item_schema() -> JsonObject {
    required(
        object_schema(&[
            (
                "operation",
                described(
                    enum_of(&["upload", "download"]),
                    "upload: POST the bytes to signed_url; download: GET the asset.",
                ),
            ),
            (
                "kind",
                described(
                    enum_of(&["material", "artifact"]),
                    "With path: material for inputs you upload, artifact for task outputs.",
                ),
            ),
            (
                "path",
                described(string_schema(), "Asset path within kind, e.g. photo.jpg."),
            ),
            (
                "uri",
                described(
                    string_schema(),
                    "An assets:// uri, instead of kind and path.",
                ),
            ),
            (
                "content_type",
                described(string_schema(), "MIME type of an upload, e.g. image/jpeg."),
            ),
            (
                "ttl_sec",
                described(
                    integer_schema(),
                    "Upload: seconds the asset is kept (default by kind).",
                ),
            ),
            (
                "expires",
                described(
                    json_object(json!({"type": ["string", "integer"]})),
                    "Upload: \"never\", or seconds the asset is kept; overrides ttl_sec.",
                ),
            ),
            (
                "url_ttl_sec",
                described(
                    integer_schema(),
                    "Seconds the signed URL stays valid (default 600).",
                ),
            ),
        ]),
        &["operation"],
    )
}

/// One `files` entry of a task, as `TaskFileRequirement` reads it.
fn task_file_schema() -> JsonObject {
    required(
        object_schema(&[
            (
                "name",
                described(string_schema(), "File name, e.g. photo.jpg."),
            ),
            (
                "role",
                described(
                    string_schema(),
                    "What the file is for (list_models names the roles), e.g. image, audio.",
                ),
            ),
            ("mime", described(string_schema(), "e.g. image/jpeg.")),
            (
                "asset_uri",
                described(
                    string_schema(),
                    "An uploaded asset's uri from sign_assets, instead of uploading to the task.",
                ),
            ),
            ("required", bool_schema()),
        ]),
        &["name"],
    )
}

/// Task kinds a task can run (`voice.realtime` is a WebSocket).
const TASK_KINDS: [local_core::TaskKind; 11] = {
    use local_core::TaskKind::*;
    [
        AsrTranscribe,
        TtsSynthesize,
        ChatComplete,
        TextEmbed,
        TextRerank,
        ObjectDetect,
        DepthEstimate,
        OcrRecognize,
        OcrLines,
        TextModerate,
        ImageNsfw,
    ]
};

fn task_kind_schema() -> JsonObject {
    let mut schema = described(
        string_schema(),
        "What to run; list_models says which task kinds the installed models serve.",
    );
    schema.insert("enum".to_string(), json!(TASK_KINDS));
    schema
}

/// What a task kind takes and returns, for agents choosing how to call it.
fn task_kind_guide(kind: local_core::TaskKind) -> Value {
    use local_core::TaskKind::*;
    let image = |what: &str| json!([{ "role": "image", "required": true, "what": what }]);
    match kind {
        AsrTranscribe => json!({
            "does": "Speech to text with timeline, language, emotion and speakers.",
            "files": [{ "role": "audio", "required": true, "what": "WAV, FLAC, MP3, AAC/M4A or Ogg audio" }],
            "params": {
                "timestamps": "bool, default true: timestamped_text and timed segments",
                "timestamp_granularity_sec": "number, default 10: length of the timeline's segments",
                "token_timestamps": "bool, default false: per-token times (SenseVoice)",
                "speaker_diarization": "bool, default true: segments[].speaker and speakers[]",
                "hotwords": "list of strings or a comma-separated string (Fun-ASR-Nano): names and terms to favour",
                "language": "string (Fun-ASR-Nano): 中文, 英文, 日文 (or zh, en, ja); any when absent",
                "itn": "bool, default true (Fun-ASR-Nano): false for text without inverse normalization",
            },
            "output": "asr_transcription: text, timestamped_text, segments[{start_ms, end_ms, text, speaker, language, emotion}], speakers",
        }),
        TtsSynthesize => json!({
            "does": "Text to speech in the voice of a reference recording.",
            "files": [{ "role": "reference_audio", "required": false, "what": "WAV of the voice to clone (a few seconds)" }],
            "params": {
                "text": "string, required: what to say",
                "language": "string: zh, en, ja, ... (IndexTTS) or chinese, english, ... (Qwen3-TTS); guessed when absent",
                "reference_text": "string (Qwen3-TTS): what the reference audio says, for a closer voice",
                "emotion_vector": "IndexTTS-2.5: 8 weights (happy, angry, sad, afraid, disgusted, melancholic, surprised, calm) or an object keyed by those names",
                "emotion_alpha": "number (IndexTTS-2.5): emotion strength, default 1",
                "speed": "number (IndexTTS-2.5): 2 speaks twice as fast",
                "seed": "integer: sampling seed",
            },
            "output": "tts_audio: audio, a WAV file with a download URL",
        }),
        ChatComplete => json!({
            "does": "Chat completion with tool calls.",
            "files": [],
            "params": {
                "messages": "required: [{role: system|user|assistant|tool, content, tool_calls, tool_call_id}]",
                "tools": "OpenAI-style function tools: [{type: function, function: {name, description, parameters}}]",
                "options": "{max_tokens, temperature (0 = greedy), top_p, top_k, presence_penalty, frequency_penalty, seed, stop}",
            },
            "output": "chat_completion: content, tool_calls, finish_reason, usage",
        }),
        TextEmbed => json!({
            "does": "Text embeddings for search.",
            "files": [],
            "params": {
                "input": "string or array of strings, required",
                "input_type": "query or passage (default)",
            },
            "output": "text_embeddings: embeddings (one vector per input)",
        }),
        TextRerank => json!({
            "does": "Order documents by relevance to a query.",
            "files": [],
            "params": {
                "query": "string, required",
                "documents": "array of strings, required",
                "top_n": "integer: keep the best n",
            },
            "output": "text_rerank: results[{index, relevance_score, document}], best first",
        }),
        ObjectDetect => json!({
            "does": "Objects in an image (80 COCO classes).",
            "files": image("PNG, JPEG or BMP"),
            "params": {},
            "output": "object_detections: objects[{label, confidence, bbox{x, y, width, height}}]",
        }),
        DepthEstimate => json!({
            "does": "Metric depth of an image (meters), averaged over a grid.",
            "files": image("PNG, JPEG or BMP"),
            "params": { "cols": "integer, default 64", "rows": "integer, default 36" },
            "output": "depth_map: cols, rows, max_depth, depth (meters, row by row from the top)",
        }),
        OcrRecognize => json!({
            "does": "Document OCR (layout, tables as HTML) of one or more pages; several documents decode in parallel.",
            "files": [{ "role": "image", "required": true, "repeatable": true, "what": "page images (PNG, JPEG or BMP), one file per page, in page order" }],
            "params": {
                "mode": "string, default \"document\": all files are one document parsed together (cross-page context); \"pages\": each file is its own document, all decoded in parallel",
                "documents": "array of page lists (upload indices from 0, slot or stored file names), e.g. [[0,1,2],[3]]: several documents in one task; overrides mode. Use indices when file names repeat or have characters other than letters, digits, '.', '-' and '_': those are stored under other names (uploads[].file_name)",
                "vision_mode": "string, default \"auto\": \"base\" reads each page whole at 1024x1024 (fast); \"gundam\" also reads it as 640x640 tiles (dense or small print); \"auto\" uses gundam for single-page documents and base for longer ones, and reads a document again in gundam when base mode loops",
            },
            "output": "ocr_text: text (all documents, blank line between), documents[{text, pages[], generated_tokens, finish_reason (stop, length, repetition: a decoding loop was cut out), vision_mode, retried}]; each page starts with <PAGE>, each block <BLOCK>category[x1, y1, x2, y2]<FORK>text (coordinates 0-999)",
        }),
        OcrLines => json!({
            "does": "Text lines in a photo, screenshot or game frame, with boxes (PP-OCRv5 mobile: Chinese, English, Japanese; no layout). Documents and scans (dense or multi-column pages, several pages, other scripts) go to ocr.recognize; a low confidence or few lines on such a page means it was not read.",
            "files": image("one PNG, JPEG or BMP image per task (render PDF pages to images first)"),
            "params": {
                "max_side": "integer, default 1280: the longer side the image is scaled down to for text detection (320-4096); raise it for small print on a large image, at more time",
            },
            "output": "ocr_lines: lines[{text, confidence, bbox{x, y, width, height}}], top to bottom",
        }),
        TextModerate => json!({
            "does": "Safety verdict of texts (Qwen3Guard categories).",
            "files": [],
            "params": { "input": "string or array of strings, required" },
            "output": "text_moderations: results[{safe, controversial, unsafe, categories}]",
        }),
        ImageNsfw => json!({
            "does": "NSFW probability of an image.",
            "files": image("PNG, JPEG, BMP, WebP or GIF"),
            "params": {},
            "output": "image_nsfw: nsfw (probability), scores[{label, score}]",
        }),
        VoiceRealtime => json!({
            "does": "Voice conversation over the /v1/realtime WebSocket; not a task.",
        }),
    }
}

fn described(mut schema: JsonObject, description: &str) -> JsonObject {
    schema.insert("description".to_string(), json!(description));
    schema
}

fn asset_list_schema() -> JsonObject {
    object_schema(&[
        ("kind", string_schema()),
        ("prefix", string_schema()),
        ("contains", string_schema()),
        ("include_expired", bool_schema()),
    ])
}

fn id_schema() -> JsonObject {
    object_schema(&[("id", string_schema()), ("model_id", string_schema())])
}

fn string_schema() -> JsonObject {
    typed_schema("string")
}

fn number_schema() -> JsonObject {
    typed_schema("number")
}

fn bool_schema() -> JsonObject {
    typed_schema("boolean")
}

fn array_of(items: JsonObject) -> JsonObject {
    let mut schema = typed_schema("array");
    schema.insert("items".to_string(), Value::Object(items));
    schema
}

fn integer_schema() -> JsonObject {
    typed_schema("integer")
}

fn enum_of(values: &[&str]) -> JsonObject {
    let mut schema = string_schema();
    schema.insert("enum".to_string(), json!(values));
    schema
}

fn required(mut schema: JsonObject, names: &[&str]) -> JsonObject {
    schema.insert("required".to_string(), json!(names));
    schema
}

fn json_object(value: Value) -> JsonObject {
    match value {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

fn typed_schema(kind: &str) -> JsonObject {
    let mut schema = Map::new();
    schema.insert("type".to_string(), json!(kind));
    schema
}

#[cfg(test)]
mod tests {
    use super::*;
    use local_registry::ModelRegistry;

    /// Arrays declare their items: clients that type tool arguments from the
    /// schema (Codex code mode) took a bare array for `string[]`.
    #[test]
    fn task_files_and_signed_assets_declare_their_items() {
        let tools = tool_definitions(McpAccess::Infer)
            .into_iter()
            .map(|tool| {
                let schema = serde_json::to_value(&tool).expect("serialize tool");
                (tool.name.to_string(), schema["inputSchema"].clone())
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        let item = &tools["sign_assets"]["properties"]["items"]["items"];
        assert_eq!(item["type"], "object");
        assert_eq!(item["required"], json!(["operation"]));
        assert_eq!(
            item["properties"]["operation"]["enum"],
            json!(["upload", "download"])
        );
        assert_eq!(
            item["properties"]["kind"]["enum"],
            json!(["material", "artifact"])
        );
        for name in ["run_task", "create_task"] {
            let file = &tools[name]["properties"]["files"]["items"];
            assert_eq!(file["type"], "object", "{name}");
            assert_eq!(file["required"], json!(["name"]), "{name}");
            assert_eq!(file["properties"]["asset_uri"]["type"], "string");
        }
        // The example items parse as the requests they describe.
        serde_json::from_value::<AssetSignRequest>(json!({"items": [
            {"operation": "upload", "kind": "material", "path": "a.jpg",
             "content_type": "image/jpeg", "ttl_sec": 60, "url_ttl_sec": 60},
            {"operation": "download", "uri": "assets://material/a.jpg"},
            {"operation": "upload", "kind": "artifact", "path": "b.wav", "expires": "never"},
        ]}))
        .expect("sign request");
    }

    #[test]
    fn inference_tools_have_no_url_result_policy() {
        for tool in tool_definitions(McpAccess::Infer) {
            let schema = serde_json::to_value(&tool).expect("serialize tool");
            assert!(
                schema["inputSchema"]["properties"]
                    .get("with_url_result")
                    .is_none(),
                "{}: {schema}",
                tool.name
            );
        }
        // Clients that still send it are not refused.
        let arguments = without_retired_arguments(
            "run_task",
            json!({"task_kind": "text.embed", "params": {"input": ["q"]}, "with_url_result": "auto"}),
        );
        assert!(arguments.get("with_url_result").is_none());
        assert_eq!(arguments["task_kind"], "text.embed");
        // Other tools keep every argument.
        let other = without_retired_arguments("list_models", json!({"with_url_result": "on"}));
        assert_eq!(other["with_url_result"], "on");
    }

    /// A long result (here the text lines of a dense page, ~8 KB) comes back
    /// whole: before, results over 1000 bytes were replaced by a preview and
    /// a download URL, and an agent reading `output.lines` found none.
    #[test]
    fn long_task_results_come_back_whole() {
        let dir = tempfile::tempdir().expect("temp data dir");
        let state = ControllerState::new_with_options(
            ModelRegistry::from_models(Vec::new()),
            None,
            ControllerOptions {
                data_dir: dir.path().to_path_buf(),
                upload_signing_secret: Some("result-test-secret".to_string()),
                asset_cleanup_interval: None,
                max_upload_bytes: DEFAULT_MAX_UPLOAD_BYTES,
                ..ControllerOptions::default()
            },
        );
        let server = StandardMcpServer {
            state: state.clone(),
            access: McpAccess::Infer,
        };
        let lines = (0..60)
            .map(|i| {
                json!({
                    "text": format!("第 {i} 行 line {i} of a dense page"),
                    "confidence": 0.97,
                    "bbox": {"x": 12.0, "y": 20.0 * i as f64, "width": 600.0, "height": 18.0},
                })
            })
            .collect::<Vec<_>>();
        let result = json!({
            "task_id": "t",
            "state": "succeeded",
            "output": {"type": "ocr_lines", "lines": lines},
        });
        assert!(serde_json::to_string(&result).unwrap().len() > 4_000);
        for tool in [
            "start_task",
            "wait_task",
            "get_task",
            "run_task",
            "create_task",
        ] {
            let returned = server.present_inference_result(tool, result.clone());
            assert_eq!(returned, result, "{tool}");
            assert_eq!(returned["output"]["lines"].as_array().unwrap().len(), 60);
        }
        // No result artifact is stored.
        assert!(state
            .assets
            .list(&AssetListQuery::default())
            .expect("list assets")
            .assets
            .is_empty());
    }

    #[test]
    fn inference_catalog_is_the_generic_task_tools_and_list_models() {
        let infer = tool_definitions(McpAccess::Infer)
            .into_iter()
            .map(|tool| tool.name.to_string())
            .collect::<std::collections::BTreeSet<_>>();
        let expected = [
            "create_task",
            "get_task",
            "list_models",
            "run_task",
            "sign_assets",
            "start_task",
            "wait_task",
        ];
        assert_eq!(infer, expected.map(String::from).into_iter().collect());
        for name in expected {
            assert!(McpAccess::Infer.allows(name), "{name}");
        }
        for removed in [
            "asr_transcribe",
            "object_detect",
            "text_embed",
            "sign_asset_urls",
        ] {
            assert!(!McpAccess::Infer.allows(removed), "{removed}");
        }
        // The catalogs share only list_models, which differs per catalog.
        let admin = tool_definitions(McpAccess::Admin)
            .into_iter()
            .map(|tool| tool.name.to_string())
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            admin.intersection(&infer).collect::<Vec<_>>(),
            vec!["list_models"]
        );
        assert!(admin.contains("enable_model") && !infer.contains("enable_model"));
    }

    #[tokio::test]
    async fn inference_list_models_shows_installed_models_and_their_task_kinds() {
        let dir = tempfile::tempdir().expect("tempdir");
        let models_dir = dir.path().join("models");
        let store = local_model_store::SqliteModelStore::new(
            dir.path().join("data/local.db"),
            models_dir.clone(),
        )
        .expect("store");
        // A local artifact counts as present when its file exists.
        let model = |id: &str, kinds: Vec<local_core::TaskKind>, present: bool| {
            let path = models_dir.join(id).join("model.onnx");
            if present {
                std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
                std::fs::write(&path, b"onnx").expect("write model");
            }
            let mut spec = crate::tests::test_model();
            spec.id = id.to_string();
            spec.task_kinds = kinds;
            spec.artifacts = vec![local_core::ModelArtifact {
                kind: local_core::ArtifactKind::Local,
                path,
                source_path: None,
                sha256: None,
                size: None,
                url: None,
                repo_id: None,
                revision: None,
                files: Vec::new(),
                allow_patterns: Vec::new(),
                metadata: Default::default(),
            }];
            spec
        };
        use local_core::TaskKind::*;
        let mut named_only = model("ocr-export", vec![OcrRecognize], true);
        named_only
            .metadata
            .insert("auto_select".to_string(), json!(false));
        let mut disabled = model("disabled", vec![TextEmbed], true);
        disabled.enabled = false;
        // A downloadable artifact copied into the model directory, with no
        // download record, is installed too.
        let mut copied = model("copied", vec![TextRerank], false);
        let copied_file = models_dir.join("copied").join("model.onnx");
        std::fs::create_dir_all(copied_file.parent().expect("parent")).expect("mkdir");
        std::fs::write(&copied_file, b"onnx").expect("write copied");
        copied.artifacts[0].kind = local_core::ArtifactKind::Url;
        copied.artifacts[0].url = Some("https://example.invalid/model.onnx".to_string());
        let specs = [
            model("detector", vec![ObjectDetect], true),
            named_only,
            model("missing", vec![TtsSynthesize], false),
            model("voice", vec![VoiceRealtime], true),
            disabled,
            copied,
        ]
        .map(|spec| store.upsert_model(spec).expect("upsert"));
        let server = StandardMcpServer {
            state: ControllerState::with_store(ModelRegistry::from_models(specs.to_vec()), store),
            access: McpAccess::Infer,
        };

        let listed = server
            .call_tool_json("list_models", json!({}))
            .await
            .expect("list_models");
        let ids = listed["models"]
            .as_array()
            .expect("models")
            .iter()
            .map(|model| model["id"].as_str().expect("id"))
            .collect::<Vec<_>>();
        assert_eq!(ids, ["copied", "detector", "ocr-export"], "{listed}");
        assert_eq!(listed["models"][1]["task_kinds"], json!(["object.detect"]));
        assert_eq!(listed["models"][1]["auto_select"], true);
        assert_eq!(listed["models"][2]["auto_select"], false);
        let kinds = listed["task_kinds"].as_object().expect("task kinds");
        // Key order depends on serde_json's preserve_order feature, which
        // other crates in the workspace turn on.
        let mut names = kinds.keys().collect::<Vec<_>>();
        names.sort();
        assert_eq!(names, ["object.detect", "ocr.recognize", "text.rerank"]);
        assert_eq!(kinds["object.detect"]["files"][0]["role"], "image");

        // The admin catalog still lists every configured model.
        let admin = StandardMcpServer {
            access: McpAccess::Admin,
            ..server
        };
        let all = admin
            .call_tool_json("list_models", json!({}))
            .await
            .expect("admin list_models");
        assert_eq!(all.as_array().expect("models").len(), 6);
    }

    #[tokio::test]
    async fn url_results_and_the_assets_in_them_download_over_http() {
        let dir = tempfile::tempdir().expect("temp data dir");
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind test server");
        let base_url = format!("http://{}", listener.local_addr().expect("local addr"));
        let state = ControllerState::new_with_options(
            ModelRegistry::from_models(Vec::new()),
            None,
            ControllerOptions {
                public_base_url: base_url.clone(),
                data_dir: dir.path().to_path_buf(),
                upload_signing_secret: Some("download-test-secret".to_string()),
                asset_cleanup_interval: None,
                max_upload_bytes: DEFAULT_MAX_UPLOAD_BYTES,
                ..ControllerOptions::default()
            },
        );
        let app = state.clone().app();
        let server_task = tokio::spawn(async move {
            axum::serve(listener, app).await.expect("serve test app");
        });
        let server = StandardMcpServer {
            state: state.clone(),
            access: McpAccess::Infer,
        };
        // Speech a task generated, as its stored result names it: the URL
        // signed when the task ended has expired.
        let speech = b"RIFF....WAVEfmt speech bytes";
        let record = state
            .assets
            .put(
                AssetKind::Artifact,
                "tasks/t1/outputs/speech.wav",
                Some("audio/wav".to_string()),
                None,
                speech,
            )
            .expect("store speech");
        let mut result = json!({
            "task_id": "t1",
            "state": "succeeded",
            "output": {"type": "tts_audio", "audio": {"uri": record.uri, "url": "http://stale.invalid/x"}},
            "files": [{"uri": record.uri}],
        });
        server.refresh_asset_urls(&mut result);
        let client = reqwest::Client::new();
        for url in [
            &result["output"]["audio"]["url"],
            &result["files"][0]["url"],
        ] {
            let url = url.as_str().expect("fresh url");
            assert!(url.starts_with(&base_url), "{url}");
            let response = client.get(url).send().await.expect("download speech");
            assert_eq!(response.status(), StatusCode::OK, "{url}");
            assert_eq!(
                response.bytes().await.expect("speech bytes").as_ref(),
                speech
            );
        }

        server_task.abort();
    }

    #[test]
    fn task_tools_describe_task_kinds_and_files() {
        let run = tool_definitions(McpAccess::Infer)
            .into_iter()
            .find(|tool| tool.name.as_ref() == "run_task")
            .expect("run_task");
        let schema = serde_json::to_value(run).expect("serialize tool");
        let kinds = &schema["inputSchema"]["properties"]["task_kind"]["enum"];
        assert!(kinds
            .as_array()
            .is_some_and(|kinds| kinds.contains(&json!("asr.transcribe"))));
        assert!(!kinds.as_array().unwrap().contains(&json!("voice.realtime")));
        for name in ["model", "files", "params"] {
            assert!(
                schema["inputSchema"]["properties"][name]["description"].is_string(),
                "{name}: {schema}"
            );
        }
        for kind in TASK_KINDS {
            let guide = task_kind_guide(kind);
            for field in ["does", "files", "params", "output"] {
                assert!(guide.get(field).is_some(), "{kind:?} lacks {field}");
            }
        }
    }

    #[tokio::test]
    async fn rpc_routes_share_admin_and_inference_auth_policies() {
        let state = test_state(Some("admin-secret"), &["infer-a", "infer-b"]);
        let (base_url, server) = serve(state.app()).await;
        let client = reqwest::Client::new();
        let admin_body = json!({"jsonrpc":"2.0","id":1,"method":"list_models","params":{}});
        let infer_body =
            json!({"jsonrpc":"2.0","id":2,"method":"get_task","params":{"task_id":"missing"}});

        assert_eq!(
            client
                .post(format!("{base_url}/rpc/admin"))
                .json(&admin_body)
                .send()
                .await
                .expect("admin without token")
                .status(),
            reqwest::StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            client
                .post(format!("{base_url}/rpc/admin"))
                .bearer_auth("admin-secret")
                .json(&admin_body)
                .send()
                .await
                .expect("admin with token")
                .status(),
            reqwest::StatusCode::OK
        );
        assert_eq!(
            client
                .post(format!("{base_url}/rpc/infer"))
                .json(&infer_body)
                .send()
                .await
                .expect("infer without token")
                .status(),
            reqwest::StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            client
                .post(format!("{base_url}/rpc/infer"))
                .bearer_auth("not-listed")
                .json(&infer_body)
                .send()
                .await
                .expect("infer with wrong token")
                .status(),
            reqwest::StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            client
                .post(format!("{base_url}/rpc/infer"))
                .header("x-local-infer-token", "infer-b")
                .json(&infer_body)
                .send()
                .await
                .expect("infer with listed token")
                .status(),
            reqwest::StatusCode::OK
        );
        server.abort();
    }

    #[tokio::test]
    async fn openai_inference_routes_use_inference_tokens() {
        let state = test_state(Some("admin-secret"), &["infer-a", "infer-b"]);
        let (base_url, server) = serve(state.app()).await;
        let client = reqwest::Client::new();
        let inference_paths = [
            "/v1/audio/transcriptions",
            "/v1/audio/speech",
            "/v1/embeddings",
            "/rerank",
            "/v1/rerank",
            "/v2/rerank",
        ];

        for path in inference_paths {
            assert_eq!(
                client
                    .post(format!("{base_url}{path}"))
                    .json(&json!({}))
                    .send()
                    .await
                    .expect("OpenAI inference without token")
                    .status(),
                reqwest::StatusCode::UNAUTHORIZED,
                "{path} must reject a missing inference token"
            );
            assert_eq!(
                client
                    .post(format!("{base_url}{path}"))
                    .bearer_auth("not-listed")
                    .json(&json!({}))
                    .send()
                    .await
                    .expect("OpenAI inference with wrong token")
                    .status(),
                reqwest::StatusCode::UNAUTHORIZED,
                "{path} must reject an unlisted inference token"
            );
            assert_ne!(
                client
                    .post(format!("{base_url}{path}"))
                    .bearer_auth("infer-a")
                    .json(&json!({}))
                    .send()
                    .await
                    .expect("OpenAI inference with listed token")
                    .status(),
                reqwest::StatusCode::UNAUTHORIZED,
                "{path} must accept a listed inference token"
            );
        }

        assert_eq!(
            client
                .get(format!("{base_url}/v1/models"))
                .send()
                .await
                .expect("OpenAI model list without token")
                .status(),
            reqwest::StatusCode::OK,
            "/v1/models is a catalog route, not an inference route"
        );
        assert_eq!(
            client
                .get(format!("{base_url}/mcp/infer"))
                .send()
                .await
                .expect("standard MCP path on controller port")
                .status(),
            reqwest::StatusCode::NOT_FOUND,
            "OpenAI route auth must not intercept unmatched controller paths"
        );
        server.abort();
    }

    #[tokio::test]
    async fn inference_auth_is_optional_but_admin_auth_is_not() {
        let state = test_state(None, &[]);
        let (base_url, server) = serve(state.app()).await;
        let client = reqwest::Client::new();
        let body =
            json!({"jsonrpc":"2.0","id":1,"method":"get_task","params":{"task_id":"missing"}});

        assert_eq!(
            client
                .post(format!("{base_url}/rpc/infer"))
                .json(&body)
                .send()
                .await
                .expect("open infer")
                .status(),
            reqwest::StatusCode::OK
        );
        assert_ne!(
            client
                .post(format!("{base_url}/v1/embeddings"))
                .json(&json!({}))
                .send()
                .await
                .expect("open OpenAI inference")
                .status(),
            reqwest::StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            client
                .post(format!("{base_url}/rpc/admin"))
                .json(&body)
                .send()
                .await
                .expect("unconfigured admin")
                .status(),
            reqwest::StatusCode::SERVICE_UNAVAILABLE
        );
        server.abort();
    }

    #[tokio::test]
    async fn both_standard_mcp_paths_enforce_their_auth_policy() {
        let state = test_state(Some("admin-secret"), &["infer-secret"]);
        let (base_url, server) = serve(state.standard_mcp_app()).await;
        let client = reqwest::Client::new();

        for path in ["/mcp/admin", "/mcp/infer"] {
            assert_eq!(
                client
                    .post(format!("{base_url}{path}"))
                    .send()
                    .await
                    .expect("MCP without token")
                    .status(),
                reqwest::StatusCode::UNAUTHORIZED
            );
        }
        assert_ne!(
            client
                .post(format!("{base_url}/mcp/admin"))
                .bearer_auth("admin-secret")
                .send()
                .await
                .expect("admin MCP with token")
                .status(),
            reqwest::StatusCode::UNAUTHORIZED
        );
        assert_ne!(
            client
                .post(format!("{base_url}/mcp/infer"))
                .bearer_auth("infer-secret")
                .send()
                .await
                .expect("infer MCP with token")
                .status(),
            reqwest::StatusCode::UNAUTHORIZED
        );
        server.abort();
    }

    #[tokio::test]
    async fn rpc_list_models_is_the_inference_mcp_listing_behind_the_token() {
        let (base_url, server) = serve(test_state(None, &["infer-token"]).app()).await;
        let client = reqwest::Client::new();
        let request = json!({ "jsonrpc": "2.0", "id": 1, "method": "list_models" });
        let refused = client
            .post(format!("{base_url}/rpc/infer"))
            .json(&request)
            .send()
            .await
            .expect("rpc without token");
        assert_eq!(refused.status(), reqwest::StatusCode::UNAUTHORIZED);
        let reply: Value = client
            .post(format!("{base_url}/rpc/infer"))
            .header("x-local-infer-token", "infer-token")
            .json(&request)
            .send()
            .await
            .expect("rpc with token")
            .json()
            .await
            .expect("rpc json");
        assert_eq!(reply["result"], json!({ "models": [], "task_kinds": {} }));
        server.abort();
    }

    fn test_state(admin_token: Option<&str>, infer_tokens: &[&str]) -> ControllerState {
        ControllerState::new_with_options(
            ModelRegistry::from_models(Vec::new()),
            None,
            ControllerOptions {
                admin_token: admin_token.map(str::to_string),
                mcp_infer_tokens: infer_tokens.iter().map(|token| token.to_string()).collect(),
                asset_cleanup_interval: None,
                max_upload_bytes: DEFAULT_MAX_UPLOAD_BYTES,
                ..ControllerOptions::default()
            },
        )
    }

    async fn serve(app: Router) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind test server");
        let base_url = format!("http://{}", listener.local_addr().expect("local addr"));
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.expect("serve test app");
        });
        (base_url, server)
    }
}
