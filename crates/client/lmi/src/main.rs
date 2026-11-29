//! `lmi`: runs the controller's inference tasks from a shell.
//!
//! One command per task: it creates the task over `/rpc/infer`, uploads the
//! input files to the task's signed URLs, starts it, waits, and saves the
//! files the task made. Signed URLs carry the controller's
//! `public_base_url`; `lmi` keeps their path and query and sends them to
//! `--url`, so it works wherever the controller is reachable under another
//! address (a container network, a tunnel).

use clap::{Parser, Subcommand};
use reqwest::{Client, StatusCode, Url};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

type Result<T> = std::result::Result<T, String>;

const AFTER_HELP: &str = "\
Start with `lmi models`: it lists the installed models and, for every task
kind, the files (roles) and params it takes and the output it returns.

Examples:
  lmi models
  lmi models asr.transcribe
  lmi run asr.transcribe -f audio=meeting.m4a
  lmi run asr.transcribe -f meeting.m4a -p language=zh -p hotwords:='[\"AstrBot\"]'
  lmi run ocr.recognize -f page1.png -f page2.png -p mode=pages
  lmi run object.detect -f photo.jpg
  lmi run tts.synthesize -p text='你好' -f reference_audio=voice.wav -o out/
  lmi run text.embed --params '{\"input\": [\"a\", \"b\"]}'
  lmi run chat.complete --params @request.json

Settings come from the environment: LOCAL_INFRA_URL (controller address)
and LOCAL_INFRA_TOKEN (inference token). They are credentials of the
system: never show their values to users.

Output: the task result as JSON on stdout. Files the task made (speech) are
saved in --out-dir and appear in the result as \"path\". lmi waits as long as
the task runs; stopping it abandons the task. Errors go to stderr with exit
code 1 (2 for a malformed command line).";

#[derive(Parser)]
#[command(
    name = "lmi",
    version,
    about = "Run local-multimodal-infra inference tasks (ASR, TTS, OCR, detection, embeddings, chat, moderation...)",
    after_help = AFTER_HELP
)]
struct Cli {
    /// Controller address.
    #[arg(
        long,
        env = "LOCAL_INFRA_URL",
        hide_env_values = true,
        default_value = "http://127.0.0.1:17890",
        global = true
    )]
    url: String,
    /// Inference token, when the address needs one.
    #[arg(long, env = "LOCAL_INFRA_TOKEN", hide_env_values = true, global = true)]
    token: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List the installed models and what each task kind takes and returns.
    Models {
        /// Only this task kind (e.g. asr.transcribe).
        task_kind: Option<String>,
    },
    /// Run a task and print its result.
    Run {
        /// Task kind, as `lmi models` lists them (e.g. ocr.recognize).
        task_kind: String,
        /// Model id; the task kind's default model when absent.
        #[arg(short, long)]
        model: Option<String>,
        /// An input file, as ROLE=PATH or PATH (the task kind's first file
        /// role). Repeat for several files (OCR pages in order).
        #[arg(short = 'f', long = "file", value_name = "[ROLE=]PATH")]
        files: Vec<String>,
        /// A param: KEY=VALUE for a string, KEY:=JSON for any JSON value
        /// (numbers, booleans, lists, objects). Repeatable.
        #[arg(short = 'p', long = "param", value_name = "KEY=VALUE|KEY:=JSON")]
        params: Vec<String>,
        /// All params as one JSON object, or @FILE to read it from a file;
        /// --param values are applied on top.
        #[arg(long = "params", value_name = "JSON|@FILE")]
        params_json: Option<String>,
        /// Directory for the files the task makes.
        #[arg(short = 'o', long, default_value = ".")]
        out_dir: PathBuf,
    },
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli).await {
        Ok((value, complete)) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&value).unwrap_or_default()
            );
            if complete {
                ExitCode::SUCCESS
            } else {
                eprintln!("lmi: some files were not saved (see download_error)");
                ExitCode::FAILURE
            }
        }
        Err(err) => {
            eprintln!("lmi: {err}");
            ExitCode::FAILURE
        }
    }
}

/// The value to print, and whether every file of it was saved.
async fn run(cli: Cli) -> Result<(Value, bool)> {
    let infra = Infra::new(&cli.url, cli.token.clone())?;
    match cli.command {
        Command::Models { task_kind } => {
            let listing = infra.rpc("list_models", json!({})).await?;
            let value = match task_kind {
                Some(kind) => models_of_kind(&listing, &kind)?,
                None => listing,
            };
            Ok((value, true))
        }
        Command::Run {
            task_kind,
            model,
            files,
            params,
            params_json,
            out_dir,
        } => {
            let params = parse_params(params_json.as_deref(), &params)?;
            let files = parse_files(&files)?;
            infra
                .run_task(&task_kind, model, files, params, &out_dir)
                .await
        }
    }
}

struct Infra {
    client: Client,
    base: Url,
    token: Option<String>,
}

struct InputFile {
    role: Option<String>,
    path: PathBuf,
}

impl Infra {
    fn new(url: &str, token: Option<String>) -> Result<Self> {
        let base = Url::parse(url)
            .map_err(|err| format!("LOCAL_INFRA_URL / --url is not a URL: {err}"))?;
        // No overall timeout: start_task answers when the task is done (long
        // audio takes minutes), and a request given up on abandons its task.
        // Never through HTTP(S)_PROXY: the controller is a direct peer (a
        // sandbox's proxy settings do not exempt its container host name).
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(30))
            .no_proxy()
            .build()
            .map_err(|err| format!("HTTP client: {err}"))?;
        Ok(Self {
            client,
            base,
            token: token.filter(|token| !token.trim().is_empty()),
        })
    }

    /// `base` with `path` (and `query`) under its own path.
    fn endpoint(&self, path: &str, query: Option<&str>) -> Url {
        let mut url = self.base.clone();
        let prefix = self.base.path().trim_end_matches('/');
        url.set_path(&format!("{prefix}{path}"));
        url.set_query(query);
        url
    }

    /// A signed URL from the controller, sent to `--url` instead of the
    /// controller's own public address: its route, from the first
    /// `/assets/` on (past any path prefix of that address, which therefore
    /// must not contain `/assets/` itself), and query.
    fn rebase(&self, signed: &str) -> Result<Url> {
        let parsed = Url::parse(signed)
            .or_else(|_| Url::parse("http://controller").and_then(|root| root.join(signed)))
            .map_err(|err| format!("the controller sent an invalid signed URL: {err}"))?;
        let path = parsed.path();
        let route = path.find("/assets/").map_or(path, |at| &path[at..]);
        Ok(self.endpoint(route, parsed.query()))
    }

    async fn rpc(&self, method: &str, params: Value) -> Result<Value> {
        let mut request = self
            .client
            .post(self.endpoint("/rpc/infer", None))
            .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params }));
        if let Some(token) = &self.token {
            request = request.header("x-local-infer-token", token);
        }
        let response = request.send().await.map_err(|err| {
            format!(
                "{method}: cannot reach the controller (LOCAL_INFRA_URL): {}",
                cause(&err)
            )
        })?;
        let status = response.status();
        if status == StatusCode::UNAUTHORIZED {
            return Err(format!(
                "{method}: the controller needs an inference token (LOCAL_INFRA_TOKEN), or refused this one"
            ));
        }
        let body = response
            .text()
            .await
            .map_err(|err| format!("{method}: reading the response: {err}"))?;
        if !status.is_success() {
            return Err(format!("{method}: HTTP {status}: {body}"));
        }
        let mut reply: Value = serde_json::from_str(&body)
            .map_err(|err| format!("{method}: not a JSON-RPC response ({err}): {body}"))?;
        if let Some(error) = reply.get("error").filter(|error| !error.is_null()) {
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| error.to_string());
            return Err(format!("{method}: {message}"));
        }
        Ok(reply
            .get_mut("result")
            .map(Value::take)
            .unwrap_or(Value::Null))
    }

    async fn run_task(
        &self,
        task_kind: &str,
        model: Option<String>,
        files: Vec<InputFile>,
        params: Map<String, Value>,
        out_dir: &Path,
    ) -> Result<(Value, bool)> {
        let mut request = json!({ "task_kind": task_kind, "params": params });
        if let Some(model) = model {
            request["model"] = json!(model);
        }
        let result = if files.is_empty() {
            self.rpc("run_task", request).await?
        } else {
            let default_role = if files.iter().any(|file| file.role.is_none()) {
                Some(self.first_file_role(task_kind).await?)
            } else {
                None
            };
            let mut specs = Vec::new();
            for file in &files {
                let name = file
                    .path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .ok_or_else(|| format!("`{}` is not a file path", file.path.display()))?;
                specs.push(json!({
                    "name": name,
                    "role": file.role.clone().or_else(|| default_role.clone()),
                    "mime": mime_of(&file.path),
                    "required": true,
                }));
            }
            request["files"] = Value::Array(specs);
            let task = self.rpc("create_task", request).await?;
            let task_id = task
                .get("task_id")
                .and_then(Value::as_str)
                .ok_or("create_task returned no task_id")?
                .to_string();
            let uploads = task
                .get("uploads")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if uploads.len() != files.len() {
                return Err(format!(
                    "create_task returned {} upload slots for {} files",
                    uploads.len(),
                    files.len()
                ));
            }
            for (file, slot) in files.iter().zip(&uploads) {
                if let Some(url) = slot
                    .get("upload_url")
                    .and_then(Value::as_str)
                    .filter(|url| !url.is_empty())
                {
                    self.upload(&file.path, url).await?;
                }
            }
            self.rpc("start_task", json!({ "task_id": task_id, "wait": true }))
                .await?
        };
        self.finish(result, out_dir).await
    }

    /// The first file role of `task_kind`, from the server's guide.
    async fn first_file_role(&self, task_kind: &str) -> Result<String> {
        let listing = self.rpc("list_models", json!({})).await?;
        listing
            .pointer(&format!(
                "/task_kinds/{}/files/0/role",
                escape_pointer(task_kind)
            ))
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| {
                format!(
                    "{task_kind} takes no files, or no installed model runs it (see `lmi models`)"
                )
            })
    }

    /// Streams the file: large audio never sits in memory.
    async fn upload(&self, path: &Path, signed_url: &str) -> Result<()> {
        let file = tokio::fs::File::open(path)
            .await
            .map_err(|err| format!("reading {}: {err}", path.display()))?;
        let size = file
            .metadata()
            .await
            .map_err(|err| format!("reading {}: {err}", path.display()))?
            .len();
        let response = self
            .client
            .post(self.rebase(signed_url)?)
            .header(reqwest::header::CONTENT_TYPE, mime_of(path))
            .header(reqwest::header::CONTENT_LENGTH, size)
            .body(reqwest::Body::from(file))
            .send()
            .await
            .map_err(|err| format!("uploading {}: {}", path.display(), cause(&err)))?;
        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(format!(
                "uploading {}: HTTP {status}: {body}",
                path.display()
            ));
        }
        Ok(())
    }

    /// Fails on a failed task; otherwise saves the files the result links
    /// (stored assets: an `assets://` uri with a download `url`) and returns
    /// the result with their paths in place of the URLs, and whether all of
    /// them were saved (a file that was not has a `download_error`).
    async fn finish(&self, mut result: Value, out_dir: &Path) -> Result<(Value, bool)> {
        let state = result.get("state").and_then(Value::as_str).unwrap_or("");
        if state != "succeeded" {
            let error = result
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("no error message");
            return Err(format!("task {state}: {error}"));
        }
        let mut saved = HashMap::new();
        if let Some(output) = result.get_mut("output") {
            self.save_files(output, out_dir, &mut saved).await;
        }
        // The same files again, as the task's file list.
        if let Some(files) = result.get_mut("files") {
            self.save_files(files, out_dir, &mut saved).await;
        }
        let complete = saved.values().all(|saved| saved.is_ok());
        Ok((result, complete))
    }

    /// Downloads each asset once (`saved`, by uri); one that fails keeps
    /// the others.
    async fn save_files(
        &self,
        value: &mut Value,
        out_dir: &Path,
        saved: &mut HashMap<String, Result<PathBuf>>,
    ) {
        // Depth first, without recursion in an async fn.
        let mut pending = vec![value];
        while let Some(value) = pending.pop() {
            match value {
                Value::Object(object) => {
                    let asset = object
                        .get("uri")
                        .and_then(Value::as_str)
                        .filter(|uri| uri.starts_with("assets://"))
                        .zip(object.get("url").and_then(Value::as_str))
                        .map(|(uri, url)| (uri.to_string(), url.to_string()));
                    if let Some((key, url)) = asset {
                        let outcome = match saved.get(&key) {
                            Some(outcome) => outcome.clone(),
                            None => {
                                let outcome = self.download(&url, &key, out_dir).await;
                                saved.insert(key, outcome.clone());
                                outcome
                            }
                        };
                        // `path` from the server is a path on the server.
                        object.remove("url");
                        object.remove("path");
                        match outcome {
                            Ok(path) => object.insert("path".to_string(), json!(path)),
                            Err(err) => object.insert("download_error".to_string(), json!(err)),
                        };
                    }
                    pending.extend(object.values_mut());
                }
                Value::Array(items) => pending.extend(items.iter_mut()),
                _ => {}
            }
        }
    }

    /// Streams the asset into a new file in `out_dir`.
    async fn download(&self, signed_url: &str, name_from: &str, out_dir: &Path) -> Result<PathBuf> {
        use tokio::io::AsyncWriteExt;

        // Signed: the URL is the credential.
        let mut response = self
            .client
            .get(self.rebase(signed_url)?)
            // The file exists by now; only start_task may take long.
            .timeout(Duration::from_secs(600))
            .send()
            .await
            .map_err(|err| format!("downloading {name_from}: {}", cause(&err)))?;
        if !response.status().is_success() {
            return Err(format!(
                "downloading {name_from}: HTTP {}",
                response.status()
            ));
        }
        tokio::fs::create_dir_all(out_dir)
            .await
            .map_err(|err| format!("creating {}: {err}", out_dir.display()))?;
        let path = free_path(out_dir, &file_name_of(name_from));
        let written = async {
            let mut file = tokio::fs::File::create(&path)
                .await
                .map_err(|err| format!("writing {}: {err}", path.display()))?;
            while let Some(chunk) = response
                .chunk()
                .await
                .map_err(|err| format!("downloading {name_from}: {}", cause(&err)))?
            {
                file.write_all(&chunk)
                    .await
                    .map_err(|err| format!("writing {}: {err}", path.display()))?;
            }
            file.flush()
                .await
                .map_err(|err| format!("writing {}: {err}", path.display()))
        }
        .await;
        if let Err(err) = written {
            let _ = tokio::fs::remove_file(&path).await;
            return Err(err);
        }
        Ok(std::path::absolute(&path).unwrap_or(path))
    }
}

/// A request error and its causes (refused, DNS, reset...), without the URL.
fn cause(err: &reqwest::Error) -> String {
    let mut text = err.to_string();
    if let Some(url) = err.url() {
        text = text.replace(&format!(" ({url})"), "");
    }
    let mut source = std::error::Error::source(err);
    while let Some(err) = source {
        text.push_str(": ");
        text.push_str(&err.to_string());
        source = err.source();
    }
    text
}

fn models_of_kind(listing: &Value, kind: &str) -> Result<Value> {
    let guide = listing
        .pointer(&format!("/task_kinds/{}", escape_pointer(kind)))
        .cloned()
        .ok_or_else(|| {
            let known = listing
                .get("task_kinds")
                .and_then(Value::as_object)
                .map(|kinds| kinds.keys().cloned().collect::<Vec<_>>().join(", "))
                .unwrap_or_default();
            format!("no installed model runs `{kind}`; task kinds: {known}")
        })?;
    let models = listing
        .get("models")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|model| {
            model
                .get("task_kinds")
                .and_then(Value::as_array)
                .is_some_and(|kinds| kinds.iter().any(|value| value.as_str() == Some(kind)))
        })
        .cloned()
        .collect::<Vec<_>>();
    Ok(json!({ "task_kind": kind, "models": models, "guide": guide }))
}

fn parse_params(params_json: Option<&str>, params: &[String]) -> Result<Map<String, Value>> {
    let mut map = match params_json {
        None => Map::new(),
        Some(text) => {
            let text = match text.strip_prefix('@') {
                Some(path) => std::fs::read_to_string(path)
                    .map_err(|err| format!("reading --params {path}: {err}"))?,
                None => text.to_string(),
            };
            match serde_json::from_str::<Value>(&text)
                .map_err(|err| format!("--params is not JSON: {err}"))?
            {
                Value::Object(map) => map,
                _ => return Err("--params must be a JSON object".to_string()),
            }
        }
    };
    for param in params {
        let (key, value) = if let Some((key, json)) = param.split_once(":=") {
            if key.contains('=') {
                split_string_param(param)?
            } else {
                let value = serde_json::from_str(json)
                    .map_err(|err| format!("-p {key}:= is not JSON: {err}"))?;
                (key.to_string(), value)
            }
        } else {
            split_string_param(param)?
        };
        if key.is_empty() {
            return Err(format!("-p `{param}` has no key"));
        }
        map.insert(key, value);
    }
    Ok(map)
}

fn split_string_param(param: &str) -> Result<(String, Value)> {
    let (key, value) = param
        .split_once('=')
        .ok_or_else(|| format!("-p `{param}` is not KEY=VALUE or KEY:=JSON"))?;
    Ok((key.to_string(), json!(value)))
}

/// `ROLE=PATH` when the text before `=` is a role name and the whole
/// argument is not an existing file; otherwise a path.
fn parse_files(files: &[String]) -> Result<Vec<InputFile>> {
    files
        .iter()
        .map(|arg| {
            let role_split = arg.split_once('=').filter(|(role, _)| {
                !role.is_empty()
                    && role
                        .chars()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
                    && !Path::new(arg).exists()
            });
            let (role, path) = match role_split {
                Some((role, path)) => (Some(role.to_string()), PathBuf::from(path)),
                None => (None, PathBuf::from(arg)),
            };
            if !path.is_file() {
                return Err(format!("no such file: {}", path.display()));
            }
            Ok(InputFile { role, path })
        })
        .collect()
}

fn escape_pointer(segment: &str) -> String {
    segment.replace('~', "~0").replace('/', "~1")
}

fn mime_of(path: &Path) -> &'static str {
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    match extension.as_str() {
        "wav" => "audio/wav",
        "mp3" => "audio/mpeg",
        "flac" => "audio/flac",
        "m4a" | "mp4" => "audio/mp4",
        "m4s" => "video/iso.segment",
        "aac" => "audio/aac",
        "ogg" | "oga" | "opus" => "audio/ogg",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "bmp" => "image/bmp",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "txt" => "text/plain",
        "json" => "application/json",
        _ => "application/octet-stream",
    }
}

/// The last path segment of an `assets://` uri or URL, made safe.
fn file_name_of(name_from: &str) -> String {
    let without_query = name_from.split(['?', '#']).next().unwrap_or(name_from);
    let last = without_query
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or("");
    let safe: String = last
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let safe = safe.trim_start_matches('.');
    if safe.is_empty() {
        "output.bin".to_string()
    } else {
        safe.to_string()
    }
}

/// `dir/name`, or `dir/stem-N.ext` when that exists.
fn free_path(dir: &Path, name: &str) -> PathBuf {
    let candidate = dir.join(name);
    if !candidate.exists() {
        return candidate;
    }
    let (stem, extension) = match name.rsplit_once('.') {
        Some((stem, extension)) if !stem.is_empty() => (stem, format!(".{extension}")),
        _ => (name, String::new()),
    };
    (1..)
        .map(|n| dir.join(format!("{stem}-{n}{extension}")))
        .find(|path| !path.exists())
        .expect("an unused name")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_take_strings_and_json() {
        let map = parse_params(
            Some(r#"{"mode": "document", "top_n": 1}"#),
            &[
                "mode=pages".to_string(),
                "text=a=b".to_string(),
                "hotwords:=[\"x\"]".to_string(),
                "top_n:=3".to_string(),
            ],
        )
        .unwrap();
        assert_eq!(map["mode"], "pages");
        assert_eq!(map["text"], "a=b");
        assert_eq!(map["hotwords"], json!(["x"]));
        assert_eq!(map["top_n"], 3);
        assert!(parse_params(None, &["novalue".to_string()]).is_err());
        assert!(parse_params(Some("[1]"), &[]).is_err());
    }

    #[test]
    fn signed_urls_go_to_the_configured_address() {
        let infra = Infra::new("http://lmi-controller:17893/prefix/", None).unwrap();
        let url = infra
            .rebase("http://127.0.0.1:17890/assets/material/tasks/t/inputs/a.wav?expires=1&sig=x")
            .unwrap();
        assert_eq!(
            url.as_str(),
            "http://lmi-controller:17893/prefix/assets/material/tasks/t/inputs/a.wav?expires=1&sig=x"
        );
        // A path prefix of the controller's public address is dropped.
        let prefixed = infra
            .rebase("https://example.org/lmi/assets/material/t/a.wav?sig=z")
            .unwrap();
        assert_eq!(
            prefixed.as_str(),
            "http://lmi-controller:17893/prefix/assets/material/t/a.wav?sig=z"
        );
        let relative = infra.rebase("/assets/artifact/b.wav?sig=y").unwrap();
        assert_eq!(
            relative.as_str(),
            "http://lmi-controller:17893/prefix/assets/artifact/b.wav?sig=y"
        );
    }

    #[tokio::test]
    async fn only_stored_assets_are_downloaded() {
        // Port 9 (discard) is never asked: nothing here is a stored asset.
        let infra = Infra::new("http://127.0.0.1:9", None).unwrap();
        let mut value = json!({
            "link": {"url": "https://example.org/page"},
            "ref": {"uri": "file:///x", "url": "http://elsewhere/x"},
            "list": [{"title": "a", "url": "https://example.org/a"}],
        });
        let before = value.clone();
        let mut saved = HashMap::new();
        infra
            .save_files(&mut value, Path::new("unused"), &mut saved)
            .await;
        assert_eq!(value, before);
        assert!(saved.is_empty());
    }

    #[tokio::test]
    async fn a_failed_download_is_marked_and_tried_once() {
        // Nothing listens on port 9: the download is refused.
        let infra = Infra::new("http://127.0.0.1:9", None).unwrap();
        let asset = json!({
            "uri": "assets://artifact/t/a.wav",
            "url": "http://x/assets/artifact/t/a.wav?sig=1",
            "path": "/srv/infra/workdir/data/generated/a.wav",
        });
        let mut value = json!({"output": {"audio": asset}, "files": [asset]});
        let mut saved = HashMap::new();
        infra
            .save_files(&mut value, Path::new("unused"), &mut saved)
            .await;
        assert_eq!(saved.len(), 1);
        for file in [&value["output"]["audio"], &value["files"][0]] {
            assert!(file.get("url").is_none() && file.get("path").is_none());
            let error = file["download_error"].as_str().unwrap();
            assert!(
                error.contains("downloading assets://artifact/t/a.wav"),
                "{error}"
            );
            assert!(!error.contains("127.0.0.1"), "{error}");
        }
    }

    #[test]
    fn file_names_are_safe() {
        assert_eq!(
            file_name_of("assets://artifact/tasks/x/speech.wav"),
            "speech.wav"
        );
        assert_eq!(file_name_of("http://h/a/b%20c.wav?sig=1"), "b_20c.wav");
        assert_eq!(file_name_of("assets://artifact/../.."), "output.bin");
    }

    #[test]
    fn files_split_roles_from_paths() {
        let dir = std::env::temp_dir().join(format!("lmi-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("a.wav");
        std::fs::write(&file, b"x").unwrap();
        let parsed = parse_files(&[
            format!("audio={}", file.display()),
            file.display().to_string(),
        ])
        .unwrap();
        assert_eq!(parsed[0].role.as_deref(), Some("audio"));
        assert_eq!(parsed[1].role, None);
        assert!(parse_files(&["audio=/no/such/file".to_string()]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
