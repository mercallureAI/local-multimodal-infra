//! Document OCR with baidu/Unlimited-OCR-2 (DeepSeek-OCR vision encoder,
//! DeepSeek-V2 MoE decoder with SR-SWA attention) on ONNX Runtime.
//!
//! The package (`scripts/local/unlimited_ocr_export.py`) has a vision graph and
//! prefill and decode graphs of the LLM. The sessions load once and the LLM
//! weights are uploaded once, shared by both LLM sessions.
//!
//! A request is a list of documents of one or more pages. Each document is one
//! sequence (upstream's multi-page prompt: the pages are parsed together,
//! with cross-page context) decoded in one row of a batched cache: up to
//! `max_batch` documents decode in the same steps, and a row that finishes
//! takes the next pending document. The cache stays on the device, bound to
//! both LLM sessions; [`sequence`] holds the per-document host logic
//! (page-2D RoPE coordinates, the Page Gate's candidate blocks, the ring of
//! generated slots, the page-count guard).

mod artifacts;
mod preprocess;
mod sequence;

pub use artifacts::{PackageManifest, PackageRuntime, UnlimitedOcrArtifacts};
pub use sequence::{DecodeRow, Finish, Geometry, Limits, Sequence};

use local_backend_ort::{
    CudaMemoryOptions, OrtBackend, OrtSession, OrtTensorData, OrtTensorInput, OrtTensorOutput,
    ProviderKind, ProviderSelection, SessionProviderReport, SharedInitializers, SharedKvBinding,
    SharedKvLayer, SharedKvPair,
};
use local_core::{
    FileRef, InferenceInput, InferenceOutput, ModelSpec, OcrDocument, OcrDocumentText,
};
use local_error::{InfraError, Result};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::Instant;
use tokenizers::Tokenizer;

/// Generated tokens per page unless the model spec sets `max_new_tokens`.
pub const DEFAULT_MAX_NEW_TOKENS: usize = 8192;
pub const MAX_NEW_TOKENS_ENV: &str = "LOCAL_UNLIMITED_OCR_MAX_NEW_TOKENS";
/// Documents decoded together unless the spec sets `max_batch`.
pub const DEFAULT_MAX_BATCH: usize = 8;
pub const MAX_BATCH_ENV: &str = "LOCAL_UNLIMITED_OCR_MAX_BATCH";
/// Cache slots of all rows together (`max_batch_slots`): ~66 KB each.
pub const DEFAULT_BATCH_SLOTS: usize = 16384;
/// Pages of one document unless the spec sets `max_pages_per_document`.
pub const DEFAULT_MAX_PAGES: usize = 32;
/// Pages of one request unless the spec sets `max_pages_per_request`.
pub const DEFAULT_MAX_REQUEST_PAGES: usize = 256;
/// Prompt tokens per prefill run.
pub const PREFILL_CHUNK: usize = 1024;
/// In the error for an int8 package without CUDA; the smoke scripts match it.
pub const NEEDS_CUDA: &str = "packed for CUDA";
const HOST_OUTPUTS: [&str; 2] = ["top_values", "top_ids"];

#[derive(Debug, Clone, Default)]
pub struct OcrTimings {
    pub vision_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub documents: usize,
    pub pages: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub decode_steps: usize,
    pub rows: usize,
    pub capacity: usize,
}

/// A page to read: a file, or an image already decoded.
#[derive(Debug, Clone)]
pub enum Page {
    Path(PathBuf),
    Image(image::RgbImage),
}

/// One document's result.
#[derive(Debug, Clone, PartialEq)]
pub struct DocumentOutput {
    /// The model's output, special tokens included (`<PAGE>`, `<BLOCK>`, ...).
    pub text: String,
    /// `text` split at `<PAGE>`, one entry per page.
    pub pages: Vec<String>,
    pub generated_tokens: usize,
    pub finish: Finish,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    pub max_new_tokens_per_page: usize,
    pub max_batch: usize,
    pub max_batch_slots: usize,
    pub max_pages_per_document: usize,
    pub max_pages_per_request: usize,
    pub max_page_tokens: usize,
}

#[derive(Debug)]
pub struct UnlimitedOcrAdapter {
    model_id: String,
    artifacts: UnlimitedOcrArtifacts,
    tokenizer: Tokenizer,
    /// Token ids of the instruction after the page images.
    instruction: Vec<u32>,
    settings: Settings,
    vision: OrtSession,
    prefill: OrtSession,
    decode: OrtSession,
    cache: Option<KvCache>,
    last_timings: OcrTimings,
    /// Device weights of `prefill` and `decode`: must outlive both sessions,
    /// so it is the last field.
    _shared_weights: Option<SharedInitializers>,
}

/// One batched cache, bound to the prefill and the decode session.
#[derive(Debug)]
struct KvCache {
    prefill: SharedKvBinding,
    decode: SharedKvBinding,
    rows: usize,
    capacity: usize,
}

impl UnlimitedOcrAdapter {
    pub fn load(spec: &ModelSpec) -> Result<Self> {
        let artifacts = UnlimitedOcrArtifacts::from_spec(spec)?;
        let runtime = &artifacts.manifest.runtime;
        let tokenizer = Tokenizer::from_file(&artifacts.tokenizer).map_err(|e| {
            InfraError::Adapter(format!(
                "load tokenizer {}: {e}",
                artifacts.tokenizer.display()
            ))
        })?;
        let instruction = tokenizer
            .encode(runtime.instruction.as_str(), false)
            .map_err(|e| InfraError::Adapter(format!("tokenize OCR instruction: {e}")))?
            .get_ids()
            .to_vec();
        let settings = settings(spec, runtime)?;

        // int8 experts are CUTLASS-prepacked: only the CUDA `QMoE` kernel reads
        // them, so such a package never falls back to CPU.
        let int8_experts = artifacts.manifest.precision.routed_experts.as_deref() == Some("int8");
        let mut selection = ProviderSelection::from_strings(&spec.runtime.provider_order);
        if int8_experts {
            selection
                .order
                .retain(|provider| provider.kind != ProviderKind::Cpu);
            selection.fallback_to_cpu = false;
        }
        // The SAM encoder's activations (global attention over 4096 patches)
        // are several GB: grow the arena by what is asked and give the vision
        // run's memory back after each page.
        let backend = OrtBackend::new(selection).with_cuda_memory_options(CudaMemoryOptions {
            arena_same_as_requested: true,
            conv_max_workspace: false,
        });
        let needs_cuda = |found: &str| {
            InfraError::Unsupported(format!(
                "model `{}`: the int8 experts of {} are {NEEDS_CUDA} and cannot run on {found}; \
                 use a CUDA worker or re-export with --expert-precision fp16",
                spec.id,
                artifacts.root.display()
            ))
        };
        if int8_experts && backend.preferred_cuda_device().is_none() {
            return Err(needs_cuda("this worker (no usable CUDA device)"));
        }
        let started = Instant::now();
        let vision = backend.load_session(&artifacts.vision)?;
        let shared_weights =
            match &artifacts.manifest.device_shared_initializers {
                Some(shared) if !shared.tensors.is_empty() => Some(backend.upload_initializers(
                    &artifacts.root.join(&shared.data_file),
                    &shared.tensors,
                )?),
                _ => None,
            };
        let load_llm = |path: &std::path::Path| match &shared_weights {
            Some(shared) => backend.load_session_with_initializers(path, shared),
            None => backend.load_session(path),
        };
        let prefill = load_llm(&artifacts.prefill)?;
        let decode = load_llm(&artifacts.decode)?;
        if int8_experts
            && (prefill.provider() != ProviderKind::Cuda || decode.provider() != ProviderKind::Cuda)
        {
            return Err(needs_cuda(&format!("the {:?} provider", decode.provider())));
        }
        tracing::info!(
            model_id = spec.id,
            root = %artifacts.root.display(),
            vision_provider = ?vision.provider(),
            llm_provider = ?decode.provider(),
            shared_weight_mib = shared_weights.as_ref().map(|w| w.bytes() >> 20),
            load_ms = started.elapsed().as_millis() as u64,
            ?settings,
            "Unlimited-OCR loaded"
        );
        Ok(Self {
            model_id: spec.id.clone(),
            artifacts,
            tokenizer,
            instruction,
            settings,
            vision,
            prefill,
            decode,
            cache: None,
            last_timings: OcrTimings::default(),
            _shared_weights: shared_weights,
        })
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn artifacts(&self) -> &UnlimitedOcrArtifacts {
        &self.artifacts
    }

    pub fn settings(&self) -> Settings {
        self.settings
    }

    pub fn provider_report(&self) -> SessionProviderReport {
        self.decode.provider_report()
    }

    pub fn last_timings(&self) -> &OcrTimings {
        &self.last_timings
    }

    /// The `ocr.recognize` task: every document of the input, in order.
    pub fn ocr_recognize(
        &mut self,
        image: &Option<FileRef>,
        documents: &[OcrDocument],
    ) -> Result<InferenceOutput> {
        let documents = InferenceInput::ocr_documents(image, documents)
            .into_iter()
            .map(|pages| {
                pages
                    .iter()
                    .map(|page| local_files::local_path(page).map(Page::Path))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let outputs = self.recognize(&documents)?;
        let text = outputs
            .iter()
            .map(|doc| doc.text.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        Ok(InferenceOutput::OcrText {
            text,
            documents: outputs
                .into_iter()
                .map(|doc| OcrDocumentText {
                    text: doc.text,
                    pages: doc.pages,
                    generated_tokens: doc.generated_tokens,
                    finish_reason: match doc.finish {
                        Finish::Stop => "stop",
                        Finish::Length => "length",
                    }
                    .to_string(),
                })
                .collect(),
        })
    }

    /// OCR of documents (base mode, each page padded to the square), decoded
    /// in parallel; results in the order of `documents`.
    pub fn recognize(&mut self, documents: &[Vec<Page>]) -> Result<Vec<DocumentOutput>> {
        let settings = self.settings;
        if documents.is_empty() {
            return Err(InfraError::BadRequest(
                "ocr.recognize needs at least one page".to_string(),
            ));
        }
        let total_pages = documents.iter().map(Vec::len).sum::<usize>();
        if let Some(index) = documents.iter().position(Vec::is_empty) {
            return Err(InfraError::BadRequest(format!(
                "OCR document {index} has no pages"
            )));
        }
        if let Some(doc) = documents
            .iter()
            .find(|doc| doc.len() > settings.max_pages_per_document)
        {
            return Err(InfraError::BadRequest(format!(
                "an OCR document has {} pages; at most {} per document (model `{}` max_pages_per_document): split it",
                doc.len(),
                settings.max_pages_per_document,
                self.model_id
            )));
        }
        if total_pages > settings.max_pages_per_request {
            return Err(InfraError::BadRequest(format!(
                "the OCR request has {total_pages} pages; at most {} per request (model `{}` max_pages_per_request)",
                settings.max_pages_per_request, self.model_id
            )));
        }
        let runtime = self.artifacts.manifest.runtime.clone();
        let geometry = Geometry::from_runtime(&runtime);
        let mut sequences = documents
            .iter()
            .map(|pages| {
                let limits = Limits {
                    max_page_tokens: settings.max_page_tokens,
                    max_new_tokens: settings.max_new_tokens_per_page * pages.len(),
                    ngram_size: runtime.no_repeat_ngram_size,
                    ngram_window: if pages.len() > 1 {
                        runtime.ngram_window_document
                    } else {
                        runtime.ngram_window_page
                    },
                };
                Sequence::new(&runtime, &self.instruction, pages.len(), limits)
            })
            .collect::<Vec<_>>();
        let region = geometry.region(sequences.iter().map(|s| s.block_region));
        let capacity = geometry.capacity(region);
        let rows = settings
            .max_batch
            .min(sequences.len())
            .min(settings.max_batch_slots / capacity)
            .max(1);
        self.ensure_cache(rows, capacity, &runtime)?;

        let mut timings = OcrTimings {
            documents: documents.len(),
            pages: total_pages,
            rows,
            capacity,
            ..OcrTimings::default()
        };
        let mut pending = (0..sequences.len()).collect::<VecDeque<_>>();
        let mut active: Vec<Option<usize>> = vec![None; rows];
        let started_all = Instant::now();
        loop {
            for (row, slot) in active.iter_mut().enumerate() {
                while slot.is_none() {
                    let Some(index) = pending.pop_front() else {
                        break;
                    };
                    let started = Instant::now();
                    let features = self.page_features(&documents[index], &runtime)?;
                    timings.vision_ms += ms(started);
                    let started = Instant::now();
                    self.prefill_row(row, &mut sequences[index], &features, region, &runtime)?;
                    timings.prefill_ms += ms(started);
                    timings.prompt_tokens += sequences[index].prompt;
                    if !sequences[index].done() {
                        *slot = Some(index);
                    }
                }
            }
            if active.iter().all(Option::is_none) {
                break;
            }
            let started = Instant::now();
            self.decode_step(&active, &mut sequences, region, &runtime)?;
            timings.decode_ms += ms(started);
            timings.decode_steps += 1;
            for slot in active.iter_mut() {
                if slot.is_some_and(|index| sequences[index].done()) {
                    *slot = None;
                }
            }
        }

        let mut outputs = Vec::with_capacity(sequences.len());
        for sequence in &sequences {
            timings.generated_tokens += sequence.generated.len();
            let text = self
                .tokenizer
                .decode(&sequence.generated, false)
                .map_err(|e| InfraError::Adapter(format!("detokenize OCR output: {e}")))?;
            let text = text.trim().to_string();
            outputs.push(DocumentOutput {
                pages: split_pages(&text),
                text,
                generated_tokens: sequence.generated.len(),
                finish: sequence.finish.unwrap_or(Finish::Length),
            });
        }
        tracing::info!(
            model_id = %self.model_id,
            documents = timings.documents,
            pages = timings.pages,
            rows = timings.rows,
            capacity = timings.capacity,
            prompt_tokens = timings.prompt_tokens,
            generated_tokens = timings.generated_tokens,
            decode_steps = timings.decode_steps,
            vision_ms = timings.vision_ms,
            prefill_ms = timings.prefill_ms,
            decode_ms = timings.decode_ms,
            total_ms = ms(started_all),
            "Unlimited-OCR documents recognized"
        );
        self.last_timings = timings;
        Ok(outputs)
    }

    /// The image-token embeddings of a document's pages, `[pages * 273, hidden]`.
    fn page_features(&mut self, pages: &[Page], runtime: &PackageRuntime) -> Result<Vec<f32>> {
        let size = runtime.image_size as usize;
        let per_page = runtime.image_tokens_per_page * runtime.hidden_size;
        let mut features = Vec::with_capacity(per_page * pages.len());
        for page in pages {
            let loaded;
            let image = match page {
                Page::Image(image) => image,
                Page::Path(path) => {
                    loaded = preprocess::load_page(path)?;
                    &loaded
                }
            };
            let pixels = preprocess::page_tensor(image, runtime.image_size);
            let output = self
                .vision
                .run_tensors_releasing_memory(&[OrtTensorInput {
                    name: "pixel_values".to_string(),
                    shape: vec![1, 3, size, size],
                    data: OrtTensorData::F32(pixels),
                }])?
                .into_iter()
                .next()
                .ok_or_else(|| {
                    InfraError::Backend("vision graph returned no output".to_string())
                })?;
            let OrtTensorData::F32(page_features) = output.data else {
                return Err(InfraError::Backend(
                    "vision graph image_features is not f32".to_string(),
                ));
            };
            if page_features.len() != per_page {
                return Err(InfraError::Backend(format!(
                    "vision graph returned {} values, expected {} x {}",
                    page_features.len(),
                    runtime.image_tokens_per_page,
                    runtime.hidden_size
                )));
            }
            features.extend(page_features);
        }
        Ok(features)
    }

    /// Writes a document's prompt into cache row `row` (in chunks) and picks
    /// its first token.
    fn prefill_row(
        &mut self,
        row: usize,
        sequence: &mut Sequence,
        features: &[f32],
        region: usize,
        runtime: &PackageRuntime,
    ) -> Result<()> {
        let cache = self.cache.as_mut().expect("cache is allocated");
        let capacity = cache.capacity;
        let hidden = runtime.hidden_size;
        let nblk = region / runtime.block_size;
        let mut image_cursor = 0usize;
        let mut last = None;
        for start in (0..sequence.prompt).step_by(PREFILL_CHUNK) {
            let end = (start + PREFILL_CHUNK).min(sequence.prompt);
            let len = end - start;
            let mask = sequence.image_mask[start..end].to_vec();
            let images = mask.iter().filter(|&&m| m).count();
            let rows = if images == 0 {
                vec![0.0; hidden]
            } else {
                features[image_cursor * hidden..(image_cursor + images) * hidden].to_vec()
            };
            image_cursor += images;
            let (local, remote) = sequence.prefill_masks(start, end, capacity, region);
            let i64s = |values: Vec<i64>| OrtTensorData::I64(values);
            let inputs = vec![
                tensor(
                    "input_ids",
                    vec![1, len],
                    i64s(
                        sequence.ids[start..end]
                            .iter()
                            .map(|&id| i64::from(id))
                            .collect(),
                    ),
                ),
                tensor("images_seq_mask", vec![1, len], OrtTensorData::Bool(mask)),
                tensor(
                    "image_features",
                    vec![rows.len() / hidden, hidden],
                    OrtTensorData::F32(rows),
                ),
                tensor(
                    "rope_tok",
                    vec![1, len],
                    i64s(sequence.rope_tok[start..end].to_vec()),
                ),
                tensor(
                    "rope_page",
                    vec![1, len],
                    i64s(sequence.rope_page[start..end].to_vec()),
                ),
                tensor(
                    "write_index",
                    vec![len],
                    i64s((start as i64..end as i64).collect()),
                ),
                tensor("row", vec![], i64s(vec![row as i64])),
                tensor(
                    "local_mask",
                    vec![1, len, capacity],
                    OrtTensorData::Bool(local),
                ),
                tensor(
                    "remote_mask",
                    vec![1, len, nblk],
                    OrtTensorData::Bool(remote),
                ),
            ];
            last = Some(
                self.prefill
                    .run_shared_kv_binding_outputs_releasing_memory(&mut cache.prefill, inputs)?,
            );
        }
        let outputs = last.expect("a prompt has at least one token");
        let ids = top_ids(&outputs, 1, runtime.top_logits)?;
        let token = choose(sequence, &ids[0]);
        sequence.push(token);
        Ok(())
    }

    /// One token of every active row.
    fn decode_step(
        &mut self,
        active: &[Option<usize>],
        sequences: &mut [Sequence],
        region: usize,
        runtime: &PackageRuntime,
    ) -> Result<()> {
        let cache = self.cache.as_mut().expect("cache is allocated");
        let rows = cache.rows;
        let capacity = cache.capacity;
        let nblk = region / runtime.block_size;
        let mut tokens = vec![0i64; rows];
        let mut rope_tok = vec![0i64; rows];
        let mut rope_page = vec![0i64; rows];
        // An idle row writes its own last ring slot and reads only it.
        let mut slots = vec![(capacity - 1) as i64; rows];
        let mut local = vec![false; rows * capacity];
        let mut remote = vec![false; rows * nblk];
        for (row, index) in active.iter().enumerate() {
            match index {
                Some(index) => {
                    let inputs = sequences[*index].decode_row(capacity, region);
                    tokens[row] = i64::from(inputs.token);
                    rope_tok[row] = inputs.rope_tok;
                    rope_page[row] = inputs.rope_page;
                    slots[row] = inputs.slot as i64;
                    local[row * capacity..(row + 1) * capacity].copy_from_slice(&inputs.local);
                    remote[row * nblk..(row + 1) * nblk].copy_from_slice(&inputs.remote);
                }
                None => local[row * capacity + capacity - 1] = true,
            }
        }
        let inputs = vec![
            tensor("input_ids", vec![rows, 1], OrtTensorData::I64(tokens)),
            tensor("rope_tok", vec![rows, 1], OrtTensorData::I64(rope_tok)),
            tensor("rope_page", vec![rows, 1], OrtTensorData::I64(rope_page)),
            tensor("write_index", vec![rows], OrtTensorData::I64(slots)),
            tensor(
                "local_mask",
                vec![rows, 1, capacity],
                OrtTensorData::Bool(local),
            ),
            tensor(
                "remote_mask",
                vec![rows, 1, nblk],
                OrtTensorData::Bool(remote),
            ),
        ];
        let outputs = self
            .decode
            .run_shared_kv_binding_outputs(&mut cache.decode, inputs)?;
        let ids = top_ids(&outputs, rows, runtime.top_logits)?;
        for (row, index) in active.iter().enumerate() {
            if let Some(index) = index {
                let sequence = &mut sequences[*index];
                let token = choose(sequence, &ids[row]);
                sequence.push(token);
            }
        }
        Ok(())
    }

    /// The cache is kept between requests and rebuilt only when its shape
    /// changes. Stale slots are harmless: every slot a mask opens was written
    /// for the current document, and the rest only need finite values (the
    /// first allocation is zero-filled).
    fn ensure_cache(
        &mut self,
        rows: usize,
        capacity: usize,
        runtime: &PackageRuntime,
    ) -> Result<()> {
        if self
            .cache
            .as_ref()
            .is_some_and(|cache| cache.rows == rows && cache.capacity == capacity)
        {
            return Ok(());
        }
        self.cache = None;
        let heads = runtime.num_key_value_heads;
        let layers = (0..runtime.num_hidden_layers)
            .flat_map(|layer| {
                [
                    ("key", [rows, heads, capacity, runtime.head_dim]),
                    ("value", [rows, heads, capacity, runtime.head_dim]),
                    ("router", [rows, 1, capacity, runtime.router_dim]),
                ]
                .map(|(kind, shape)| SharedKvLayer {
                    pair: SharedKvPair {
                        past_input: format!("past.{layer}.{kind}"),
                        present_output: format!("present.{layer}.{kind}"),
                    },
                    shape,
                })
            })
            .collect::<Vec<_>>();
        let prefill = self
            .prefill
            .create_zeroed_shared_kv_layers(&layers, &HOST_OUTPUTS)?;
        let decode = self
            .decode
            .share_kv_binding_outputs(&prefill, &HOST_OUTPUTS)?;
        tracing::debug!(
            model_id = %self.model_id,
            rows,
            capacity,
            cache_mib = prefill.bytes() >> 20,
            "Unlimited-OCR cache allocated"
        );
        self.cache = Some(KvCache {
            prefill,
            decode,
            rows,
            capacity,
        });
        Ok(())
    }
}

/// The row's next token; when the n-gram ban covers every returned logit
/// (never seen), the best one regardless.
fn choose(sequence: &mut Sequence, ids: &[i64]) -> u32 {
    sequence.pick(ids).unwrap_or_else(|| {
        tracing::warn!("every top logit of an OCR row is banned; taking the best one");
        ids[0] as u32
    })
}

fn tensor(name: &str, shape: Vec<usize>, data: OrtTensorData) -> OrtTensorInput {
    OrtTensorInput {
        name: name.to_string(),
        shape,
        data,
    }
}

/// `top_ids [rows, k]` as one vector per row.
fn top_ids(outputs: &[OrtTensorOutput], rows: usize, k: usize) -> Result<Vec<Vec<i64>>> {
    let ids = outputs
        .iter()
        .find(|output| output.name == "top_ids")
        .ok_or_else(|| InfraError::Backend("LLM graph returned no top_ids".to_string()))?;
    let OrtTensorData::I64(values) = &ids.data else {
        return Err(InfraError::Backend(format!(
            "OCR top_ids are {:?}, expected i64",
            ids.data.element_type()
        )));
    };
    if values.len() != rows * k {
        return Err(InfraError::Backend(format!(
            "OCR top_ids has {} values, expected {rows} x {k}",
            values.len()
        )));
    }
    Ok(values.chunks(k).map(<[i64]>::to_vec).collect())
}

/// The text of each page: the output split at `<PAGE>` (the whole text when
/// it has no marker).
pub fn split_pages(text: &str) -> Vec<String> {
    if !text.contains("<PAGE>") {
        return vec![text.trim().to_string()];
    }
    text.split("<PAGE>")
        .skip(1)
        .map(|page| page.trim().to_string())
        .collect()
}

fn settings(spec: &ModelSpec, runtime: &PackageRuntime) -> Result<Settings> {
    let number = |key: &str, env: Option<&str>, default: usize| -> Result<usize> {
        if let Some(env) = env {
            if let Ok(value) = std::env::var(env) {
                return value
                    .trim()
                    .parse::<usize>()
                    .map_err(|e| InfraError::BadRequest(format!("{env}={value:?}: {e}")));
            }
        }
        Ok(spec
            .metadata
            .get(key)
            .and_then(|value| value.as_u64())
            .map(|value| value as usize)
            .unwrap_or(default))
    };
    Ok(Settings {
        max_new_tokens_per_page: number(
            "max_new_tokens",
            Some(MAX_NEW_TOKENS_ENV),
            DEFAULT_MAX_NEW_TOKENS,
        )?
        .max(1),
        max_batch: number("max_batch", Some(MAX_BATCH_ENV), DEFAULT_MAX_BATCH)?.max(1),
        max_batch_slots: number("max_batch_slots", None, DEFAULT_BATCH_SLOTS)?,
        max_pages_per_document: number("max_pages_per_document", None, DEFAULT_MAX_PAGES)?.max(1),
        max_pages_per_request: number("max_pages_per_request", None, DEFAULT_MAX_REQUEST_PAGES)?
            .max(1),
        max_page_tokens: number("max_page_tokens", None, runtime.max_page_tokens)?,
    })
}

fn ms(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1e3
}

#[cfg(test)]
mod tests;
