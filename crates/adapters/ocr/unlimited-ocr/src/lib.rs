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
//!
//! Decode runs in a session whose shapes are fixed to a bucket of (rows,
//! capacity), replayed as a CUDA graph from fixed device buffers: the step is
//! ~480 small kernels, so launching them one by one would cost more than
//! running them. Buckets are powers of two (rows up to `max_batch`, the block
//! region from 512 slots) and their sessions are kept (a few, least recently
//! used out). The router of each layer is the package's custom op library.

mod artifacts;
mod preprocess;
mod repetition;
mod sequence;

pub use artifacts::{PackageManifest, PackageRuntime, UnlimitedOcrArtifacts};
pub use sequence::{DecodeRow, Finish, Geometry, Limits, Sequence};

use local_backend_ort::{
    CudaMemoryOptions, CudaSessionOptions, FixedTensorSpec, OrtBackend, OrtSession, OrtTensorData,
    OrtTensorInput, OrtTensorOutput, ProviderKind, ProviderSelection, SessionProviderReport,
    SharedInitializers, SharedKvBinding, SharedKvLayer, SharedKvPair, StaticIoBinding,
    TensorElement,
};
use local_core::{
    FileRef, InferenceInput, InferenceOutput, ModelSpec, OcrDocument, OcrDocumentText,
    OcrVisionMode,
};
use local_error::{InfraError, Result};
use std::collections::{BTreeMap, VecDeque};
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
/// `0` turns the CUDA graph decode off (the spec's `cuda_graph`).
pub const CUDA_GRAPH_ENV: &str = "LOCAL_UNLIMITED_OCR_CUDA_GRAPH";
/// Generated tokens between two repetition checks of a row.
const LOOP_CHECK_EVERY: usize = 16;
/// Tiles per run of the tile vision graph (bounds its activations).
const TILES_PER_RUN: usize = 4;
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
    /// Read with gundam tiles (else base mode).
    pub gundam: bool,
    /// Read again in gundam mode after base mode looped.
    pub retried: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    pub max_new_tokens_per_page: usize,
    pub max_batch: usize,
    pub max_batch_slots: usize,
    pub max_pages_per_document: usize,
    pub max_pages_per_request: usize,
    pub max_page_tokens: usize,
    /// Decode as CUDA graphs of bucketed static shapes.
    pub cuda_graph: bool,
    /// `vision_mode` of requests that leave it `auto` (the spec's).
    pub vision_mode: OcrVisionMode,
}

#[derive(Debug)]
pub struct UnlimitedOcrAdapter {
    model_id: String,
    artifacts: UnlimitedOcrArtifacts,
    tokenizer: Tokenizer,
    /// Token ids of the instruction after the page images.
    instruction: Vec<u32>,
    /// Host embedding table `[rows, hidden]` when the package keeps it out of
    /// the graphs (they then take embeddings instead of token ids).
    embeddings: Option<Vec<half::f16>>,
    settings: Settings,
    /// Which tokens carry text (the repetition guard skips the others).
    token_classes: repetition::TokenClasses,
    /// Gundam tiles: the tile graph and the row-end feature.
    vision_tile: Option<(OrtSession, Vec<f32>)>,
    /// For the decode sessions loaded later (bucket shapes, CUDA graphs).
    backend: OrtBackend,
    cache: Option<KvCache>,
    vision: OrtSession,
    prefill: OrtSession,
    /// The dynamic-shape decode session (`cuda_graph` off), loaded on use.
    decode: Option<OrtSession>,
    /// The fixed-shape decode session of the current cache (CUDA graphs).
    graph_decoder: Option<GraphDecoder>,
    last_timings: OcrTimings,
    /// Device weights of the LLM sessions: must outlive them, so it is the
    /// last field (with the vision graphs').
    shared_weights: Option<SharedInitializers>,
    _vision_weights: Option<SharedInitializers>,
}

/// A decode session of fixed shapes, replayed as a CUDA graph.
#[derive(Debug)]
struct GraphDecoder {
    rows: usize,
    capacity: usize,
    session: OrtSession,
    /// The CUDA graph of its binding (one per session: see `ensure_cache`).
    graph_id: i64,
}

/// One batched cache, bound to the prefill and the decode session.
#[derive(Debug)]
struct KvCache {
    prefill: SharedKvBinding,
    decode: DecodeBinding,
    rows: usize,
    capacity: usize,
}

#[derive(Debug)]
enum DecodeBinding {
    Dynamic(SharedKvBinding),
    Graph {
        binding: StaticIoBinding,
        graph_id: i64,
    },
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
        let embeddings = match (&artifacts.embeddings, &artifacts.manifest.embeddings) {
            (Some(path), Some(table)) => {
                let bytes =
                    std::fs::read(path).map_err(|e| InfraError::io(Some(path.clone()), e))?;
                if bytes.len() != table.rows * table.dim * 2 {
                    return Err(InfraError::Adapter(format!(
                        "{} holds {} bytes, expected {} x {} f16",
                        path.display(),
                        bytes.len(),
                        table.rows,
                        table.dim
                    )));
                }
                Some(
                    bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| half::f16::from_bits(u16::from_le_bytes(*b)))
                        .collect::<Vec<_>>(),
                )
            }
            _ => None,
        };

        // int8 experts are CUTLASS-prepacked: only the CUDA `QMoE` kernel reads
        // them, so such a package never falls back to CPU.
        // int8 / int4 experts (any precision but fp16).
        let int8_experts = !matches!(
            artifacts.manifest.precision.routed_experts.as_deref(),
            None | Some("fp16")
        );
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
                "model `{}`: the quantized experts and custom ops of {} are {NEEDS_CUDA} and \
                 cannot run on {found}; use a CUDA worker",
                spec.id,
                artifacts.root.display()
            ))
        };
        if int8_experts && backend.preferred_cuda_device().is_none() {
            return Err(needs_cuda("this worker (no usable CUDA device)"));
        }
        let backend = match &artifacts.custom_ops {
            Some(path) => backend.with_operator_library(path),
            None => backend,
        };
        let started = Instant::now();
        let vision_weights =
            match &artifacts.manifest.vision_shared_initializers {
                Some(shared) if !shared.tensors.is_empty() => Some(backend.upload_initializers(
                    &artifacts.root.join(&shared.data_file),
                    &shared.tensors,
                )?),
                _ => None,
            };
        let vision = load_llm(&backend, &artifacts.vision, vision_weights.as_ref())?;
        let vision_tile = match &artifacts.vision_tile {
            Some((graph, newline)) => {
                let session = load_llm(&backend, graph, vision_weights.as_ref())?;
                let bytes =
                    std::fs::read(newline).map_err(|e| InfraError::io(Some(newline.clone()), e))?;
                let newline = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect::<Vec<_>>();
                if newline.len() != runtime.hidden_size {
                    return Err(InfraError::Adapter(format!(
                        "the newline feature has {} values, expected {}",
                        newline.len(),
                        runtime.hidden_size
                    )));
                }
                Some((session, newline))
            }
            None => None,
        };
        let token_classes = repetition::TokenClasses::from_tokenizer(&tokenizer);
        let shared_weights =
            match &artifacts.manifest.device_shared_initializers {
                Some(shared) if !shared.tensors.is_empty() => Some(backend.upload_initializers(
                    &artifacts.root.join(&shared.data_file),
                    &shared.tensors,
                )?),
                _ => None,
            };
        let prefill = load_llm(&backend, &artifacts.prefill, shared_weights.as_ref())?;
        if int8_experts && prefill.provider() != ProviderKind::Cuda {
            return Err(needs_cuda(&format!(
                "the {:?} provider",
                prefill.provider()
            )));
        }
        if artifacts.custom_ops.is_some() && prefill.provider() != ProviderKind::Cuda {
            return Err(InfraError::Unsupported(format!(
                "model `{}`: the custom ops of {} are CUDA kernels; use a CUDA worker",
                spec.id,
                artifacts.root.display()
            )));
        }
        tracing::info!(
            model_id = spec.id,
            root = %artifacts.root.display(),
            vision_provider = ?vision.provider(),
            gundam = vision_tile.is_some(),
            llm_provider = ?prefill.provider(),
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
            embeddings,
            settings,
            token_classes,
            vision_tile,
            backend,
            cache: None,
            vision,
            prefill,
            decode: None,
            graph_decoder: None,
            last_timings: OcrTimings::default(),
            shared_weights,
            _vision_weights: vision_weights,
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
        self.prefill.provider_report()
    }

    pub fn last_timings(&self) -> &OcrTimings {
        &self.last_timings
    }

    /// The `ocr.recognize` task: every document of the input, in order.
    pub fn ocr_recognize(
        &mut self,
        image: &Option<FileRef>,
        documents: &[OcrDocument],
        vision_mode: OcrVisionMode,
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
        let outputs = self.recognize_with(&documents, vision_mode)?;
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
                        Finish::Repetition => "repetition",
                    }
                    .to_string(),
                    vision_mode: if doc.gundam { "gundam" } else { "base" }.to_string(),
                    retried: doc.retried,
                })
                .collect(),
        })
    }

    /// OCR of documents in the spec's `vision_mode` (see [`Self::recognize_with`]).
    pub fn recognize(&mut self, documents: &[Vec<Page>]) -> Result<Vec<DocumentOutput>> {
        self.recognize_with(documents, OcrVisionMode::Auto)
    }

    /// OCR of documents, decoded in parallel; results in the order of
    /// `documents`.
    ///
    /// `vision_mode` (`auto`: the spec's setting, itself `auto` by default):
    /// `base` reads each page padded to 1024x1024, `gundam` also as 640x640
    /// tiles (upstream's crop mode, for dense pages). `auto` reads a one-page
    /// document in gundam mode (upstream's default for one image) and longer
    /// ones in base mode; a document whose decoding loops in base mode is read
    /// again in gundam mode. A loop in gundam mode (or with no tiles to read)
    /// is cut out of the text and its page closed (`Finish::Repetition`).
    pub fn recognize_with(
        &mut self,
        documents: &[Vec<Page>],
        vision_mode: OcrVisionMode,
    ) -> Result<Vec<DocumentOutput>> {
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
        let mode = match vision_mode {
            OcrVisionMode::Auto => settings.vision_mode,
            other => other,
        };
        let tiles = self.artifacts.manifest.runtime.tiles.clone();
        if mode == OcrVisionMode::Gundam && (tiles.is_none() || self.vision_tile.is_none()) {
            return Err(InfraError::BadRequest(format!(
                "model `{}` has no gundam tile graph; re-export the package or use vision_mode base",
                self.model_id
            )));
        }
        // Each page's tile grid (None: one tile or less, no tiles to read).
        let grids = documents
            .iter()
            .map(|pages| {
                pages
                    .iter()
                    .map(|page| {
                        let (width, height) = page_size(page)?;
                        Ok(tiles.as_ref().and_then(|t| {
                            preprocess::tile_grid(
                                width,
                                height,
                                t.tile_size,
                                t.min_tiles,
                                t.max_tiles,
                            )
                        }))
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let can_tile =
            |doc: usize| self.vision_tile.is_some() && grids[doc].iter().any(Option::is_some);
        // A row's cache is at most what the longest base document, or one
        // page with the most tiles, takes: gundam prompts are several times
        // longer, so a long document may not fit with tiles.
        let runtime = &self.artifacts.manifest.runtime;
        let max_region = self
            .prompt_region(&vec![
                runtime.image_tokens_per_page;
                settings.max_pages_per_document
            ])
            .max(self.prompt_region(&[largest_gundam_page(runtime)]));
        let gundam_fits = (0..documents.len())
            .map(|doc| {
                self.prompt_region(&page_token_counts(runtime, &grids[doc], true)) <= max_region
            })
            .collect::<Vec<_>>();
        if mode == OcrVisionMode::Gundam {
            if let Some(doc) = gundam_fits.iter().position(|fits| !fits) {
                return Err(InfraError::BadRequest(format!(
                    "OCR document {doc} ({} pages) is too long to read with gundam tiles; use vision_mode base or split it",
                    documents[doc].len()
                )));
            }
        }
        let first_gundam = (0..documents.len())
            .map(|doc| match mode {
                OcrVisionMode::Base => false,
                OcrVisionMode::Gundam => true,
                OcrVisionMode::Auto => {
                    documents[doc].len() == 1 && can_tile(doc) && gundam_fits[doc]
                }
            })
            .collect::<Vec<_>>();
        // Auto mode: a base-mode loop sends the document to the gundam pass.
        let retry_on_loop = (0..documents.len())
            .map(|doc| {
                mode == OcrVisionMode::Auto
                    && !first_gundam[doc]
                    && can_tile(doc)
                    && gundam_fits[doc]
            })
            .collect::<Vec<_>>();

        let started_all = Instant::now();
        let mut timings = OcrTimings {
            documents: documents.len(),
            pages: total_pages,
            ..OcrTimings::default()
        };
        let all = (0..documents.len()).collect::<Vec<_>>();
        let mut results = self.decode_pass(
            documents,
            &grids,
            &all,
            &first_gundam,
            &retry_on_loop,
            &mut timings,
        )?;
        let retry = all
            .iter()
            .copied()
            .filter(|&doc| results[doc].as_ref().is_some_and(|r| r.retry))
            .collect::<Vec<_>>();
        if !retry.is_empty() {
            tracing::info!(
                model_id = %self.model_id,
                documents = retry.len(),
                "Unlimited-OCR base mode looped; reading again with gundam tiles"
            );
            let gundam = vec![true; documents.len()];
            let none = vec![false; documents.len()];
            let again =
                self.decode_pass(documents, &grids, &retry, &gundam, &none, &mut timings)?;
            for doc in retry {
                let mut result = again[doc].clone().expect("the retry pass decoded it");
                result.retried = true;
                results[doc] = Some(result);
            }
        }

        let mut outputs = Vec::with_capacity(documents.len());
        for result in results {
            let result = result.expect("every document was decoded");
            timings.generated_tokens += result.generated;
            let text = self
                .tokenizer
                .decode(&result.tokens, false)
                .map_err(|e| InfraError::Adapter(format!("detokenize OCR output: {e}")))?;
            let text = text.trim().to_string();
            outputs.push(DocumentOutput {
                pages: split_pages(&text),
                text,
                generated_tokens: result.generated,
                finish: result.finish,
                gundam: result.gundam,
                retried: result.retried,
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

    /// The cache block region (bucketed) of a prompt with these per-page
    /// image token counts.
    fn prompt_region(&self, page_tokens: &[usize]) -> usize {
        let geometry = Geometry::from_runtime(&self.artifacts.manifest.runtime);
        let prompt =
            1 + page_tokens.len() + page_tokens.iter().sum::<usize>() + self.instruction.len();
        bucket_region(
            geometry.region([prompt.div_ceil(geometry.block) * geometry.block]),
            geometry.min_blocks * geometry.block,
        )
    }

    /// Decodes the documents `which` (gundam ones with their tiles) in one
    /// batched cache. A loop in a document with `retry_on_loop` ends it with
    /// `retry` set; a loop elsewhere is cut out and its page closed.
    fn decode_pass(
        &mut self,
        documents: &[Vec<Page>],
        grids: &[Vec<Option<(usize, usize)>>],
        which: &[usize],
        gundam: &[bool],
        retry_on_loop: &[bool],
        timings: &mut OcrTimings,
    ) -> Result<Vec<Option<PassResult>>> {
        let settings = self.settings;
        let runtime = self.artifacts.manifest.runtime.clone();
        let geometry = Geometry::from_runtime(&runtime);
        let mut sequences = which
            .iter()
            .map(|&doc| {
                let pages = documents[doc].len();
                let limits = Limits {
                    max_page_tokens: settings.max_page_tokens,
                    max_new_tokens: settings.max_new_tokens_per_page * pages,
                    ngram_size: runtime.no_repeat_ngram_size,
                    ngram_window: if pages > 1 {
                        runtime.ngram_window_document
                    } else {
                        runtime.ngram_window_page
                    },
                };
                let counts = page_token_counts(&runtime, &grids[doc], gundam[doc]);
                Sequence::new(&runtime, &self.instruction, &counts, limits)
            })
            .collect::<Vec<_>>();
        let min_region = geometry.min_blocks * geometry.block;
        let regions = sequences
            .iter()
            .map(|sequence| bucket_region(geometry.region([sequence.block_region]), min_region))
            .collect::<Vec<_>>();
        let groups = cache_groups(&regions, &geometry, &settings);
        let rows_for =
            |region: usize, documents: usize| group_rows(region, documents, &geometry, &settings);

        // Per sequence: where the repetition check starts, when it last ran,
        // and whether it ended on a loop to retry.
        let mut scan_from = vec![0usize; sequences.len()];
        let mut checked_at = vec![0usize; sequences.len()];
        let mut retry = vec![false; sequences.len()];
        for (region, group) in groups {
            let capacity = geometry.capacity(region);
            let rows = rows_for(region, group.len());
            self.ensure_cache(rows, capacity, &runtime)?;
            timings.rows = timings.rows.max(rows);
            timings.capacity = timings.capacity.max(capacity);
            let mut pending = group.into_iter().collect::<VecDeque<_>>();
            let mut active: Vec<Option<usize>> = vec![None; rows];
            loop {
                for (row, slot) in active.iter_mut().enumerate() {
                    while slot.is_none() {
                        let Some(index) = pending.pop_front() else {
                            break;
                        };
                        let doc = which[index];
                        let started = Instant::now();
                        let features = self.page_features(
                            &documents[doc],
                            &grids[doc],
                            gundam[doc],
                            &runtime,
                        )?;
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
                    let Some(index) = *slot else { continue };
                    let sequence = &mut sequences[index];
                    let len = sequence.generated.len();
                    if !sequence.done() && len >= checked_at[index] + LOOP_CHECK_EVERY {
                        checked_at[index] = len;
                        // The current page only: a page may repeat the one before
                        // it, and a cut must not take a page marker with it.
                        let page_start = sequence
                            .generated
                            .iter()
                            .rposition(|&token| token == runtime.page_token_id)
                            .map_or(0, |at| at + 1);
                        let from = scan_from[index].max(page_start);
                        if let Some(cut) =
                            repetition::find_loop(&sequence.generated[from..], &self.token_classes)
                        {
                            let cut = from + cut;
                            tracing::info!(
                                model_id = %self.model_id,
                                document = which[index],
                                gundam = gundam[which[index]],
                                generated = len,
                                cut,
                                retry = retry_on_loop[which[index]],
                                "Unlimited-OCR decoding loop"
                            );
                            if retry_on_loop[which[index]] {
                                retry[index] = true;
                                sequence.finish = Some(Finish::Repetition);
                            } else {
                                sequence.cut_repetition(cut);
                                scan_from[index] = len;
                            }
                        }
                    }
                    if sequence.done() {
                        *slot = None;
                    }
                }
            }
        }

        let mut results = vec![None; documents.len()];
        for (index, sequence) in sequences.into_iter().enumerate() {
            let doc = which[index];
            results[doc] = Some(PassResult {
                tokens: sequence.output_tokens(),
                generated: sequence.generated.len(),
                finish: sequence.finish.unwrap_or(Finish::Length),
                gundam: gundam[doc] && grids[doc].iter().any(Option::is_some),
                retry: retry[index],
                retried: false,
            });
        }
        Ok(results)
    }

    /// The image-token embeddings of a document's pages, `[tokens, hidden]`:
    /// per page (gundam with a grid) the tile features, 10 per row and each
    /// row ended by the newline feature, then the global view (16 rows of 17
    /// and the separator), as upstream lays them out.
    fn page_features(
        &mut self,
        pages: &[Page],
        grids: &[Option<(usize, usize)>],
        gundam: bool,
        runtime: &PackageRuntime,
    ) -> Result<Vec<f32>> {
        let size = runtime.image_size as usize;
        let hidden = runtime.hidden_size;
        let per_page = runtime.image_tokens_per_page * hidden;
        let mut features = Vec::with_capacity(per_page * pages.len());
        for (page, grid) in pages.iter().zip(grids) {
            let loaded;
            let image = match page {
                Page::Image(image) => image,
                Page::Path(path) => {
                    loaded = preprocess::load_page(path)?;
                    &loaded
                }
            };
            if let (true, Some((w, h)), Some(layout)) = (gundam, grid, runtime.tiles.as_ref()) {
                let (tile_session, newline) = self
                    .vision_tile
                    .as_mut()
                    .expect("gundam needs the tile graph");
                let tile = layout.tile_size as usize;
                let g = layout.tile_grid;
                let pixels = preprocess::tile_tensors(image, (*w, *h), layout.tile_size);
                let per_tile = 3 * tile * tile;
                let mut tile_features = Vec::with_capacity(w * h * g * g * hidden);
                for chunk in pixels.chunks(per_tile * TILES_PER_RUN) {
                    let count = chunk.len() / per_tile;
                    let output = tile_session
                        .run_tensors_releasing_memory(&[OrtTensorInput {
                            name: "pixel_values".to_string(),
                            shape: vec![count, 3, tile, tile],
                            data: OrtTensorData::F32(chunk.to_vec()),
                        }])?
                        .into_iter()
                        .next()
                        .ok_or_else(|| {
                            InfraError::Backend("tile vision graph returned no output".to_string())
                        })?;
                    let OrtTensorData::F32(values) = output.data else {
                        return Err(InfraError::Backend(
                            "tile vision graph output is not f32".to_string(),
                        ));
                    };
                    if values.len() != count * g * g * hidden {
                        return Err(InfraError::Backend(format!(
                            "tile vision graph returned {} values, expected {count} x {} x {hidden}",
                            values.len(),
                            g * g
                        )));
                    }
                    tile_features.extend(values);
                }
                // [h, w, g, g, D] -> rows of the whole grid: (tile row, feature row) then
                // (tile column, feature column), each row followed by the newline.
                for ty in 0..*h {
                    for fy in 0..g {
                        for tx in 0..*w {
                            let tile_index = ty * w + tx;
                            let start = ((tile_index * g + fy) * g) * hidden;
                            features.extend_from_slice(&tile_features[start..start + g * hidden]);
                        }
                        features.extend_from_slice(newline);
                    }
                }
            }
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
            let dim = runtime.head_dim;
            let mut cos = vec![0f32; len * dim];
            let mut sin = vec![0f32; len * dim];
            for (i, q) in (start..end).enumerate() {
                sequence::rope(
                    runtime,
                    sequence.rope_tok[q],
                    sequence.rope_page[q],
                    &mut cos[i * dim..(i + 1) * dim],
                    &mut sin[i * dim..(i + 1) * dim],
                );
            }
            let i64s = |values: Vec<i64>| OrtTensorData::I64(values);
            let (ids_shape, ids_data) = token_input(
                self.embeddings.as_deref(),
                hidden,
                &sequence.ids[start..end],
                vec![1, len],
            );
            let inputs = vec![
                tensor("input_ids", ids_shape, ids_data),
                tensor("images_seq_mask", vec![1, len], OrtTensorData::Bool(mask)),
                tensor(
                    "image_features",
                    vec![rows.len() / hidden, hidden],
                    OrtTensorData::F32(rows),
                ),
                tensor("rope_cos", vec![1, len, dim], OrtTensorData::F32(cos)),
                tensor("rope_sin", vec![1, len, dim], OrtTensorData::F32(sin)),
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
        let dim = runtime.head_dim;
        let mut tokens = vec![0i64; rows];
        let mut cos = vec![0f32; rows * dim];
        let mut sin = vec![0f32; rows * dim];
        // An idle row writes its own last ring slot and reads only it.
        let mut slots = vec![(capacity - 1) as i64; rows];
        let mut local = vec![false; rows * capacity];
        let mut remote = vec![false; rows * nblk];
        for (row, index) in active.iter().enumerate() {
            match index {
                Some(index) => {
                    let inputs = sequences[*index].decode_row(capacity, region);
                    tokens[row] = i64::from(inputs.token);
                    sequence::rope(
                        runtime,
                        inputs.rope_tok,
                        inputs.rope_page,
                        &mut cos[row * dim..(row + 1) * dim],
                        &mut sin[row * dim..(row + 1) * dim],
                    );
                    slots[row] = inputs.slot as i64;
                    local[row * capacity..(row + 1) * capacity].copy_from_slice(&inputs.local);
                    remote[row * nblk..(row + 1) * nblk].copy_from_slice(&inputs.remote);
                }
                None => local[row * capacity + capacity - 1] = true,
            }
        }
        let outputs = match &mut cache.decode {
            DecodeBinding::Graph { binding, graph_id } => {
                let ids = tokens.iter().map(|&t| t as u32).collect::<Vec<_>>();
                let (_, data) = token_input(
                    self.embeddings.as_deref(),
                    runtime.hidden_size,
                    &ids,
                    vec![rows, 1],
                );
                binding.write("input_ids", &data)?;
                binding.write("rope_cos", &OrtTensorData::F32(cos))?;
                binding.write("rope_sin", &OrtTensorData::F32(sin))?;
                binding.write("write_index", &OrtTensorData::I64(slots))?;
                binding.write("local_mask", &OrtTensorData::Bool(local))?;
                binding.write("remote_mask", &OrtTensorData::Bool(remote))?;
                let decoder = self
                    .graph_decoder
                    .as_mut()
                    .filter(|d| d.rows == rows && d.capacity == capacity)
                    .expect("the cache's decode session is loaded");
                decoder.session.run_static_fixed(binding, Some(*graph_id))?;
                vec![binding.read("top_ids")?]
            }
            DecodeBinding::Dynamic(binding) => {
                let inputs = vec![
                    {
                        let ids = tokens.iter().map(|&t| t as u32).collect::<Vec<_>>();
                        let (shape, data) = token_input(
                            self.embeddings.as_deref(),
                            runtime.hidden_size,
                            &ids,
                            vec![rows, 1],
                        );
                        tensor("input_ids", shape, data)
                    },
                    tensor("rope_cos", vec![rows, 1, dim], OrtTensorData::F32(cos)),
                    tensor("rope_sin", vec![rows, 1, dim], OrtTensorData::F32(sin)),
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
                self.decode
                    .as_mut()
                    .expect("the dynamic decode session is loaded")
                    .run_shared_kv_binding_outputs(binding, inputs)?
            }
        };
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
        let started = Instant::now();
        let decode = if self.settings.cuda_graph {
            let nblk = (capacity - runtime.ring) / runtime.block_size;
            let host_embeddings = self.embeddings.is_some();
            // A session keeps every CUDA graph it captured until it is
            // dropped, and a new binding (new cache addresses) needs a new
            // graph: rather than piling graphs up in one session (~8 MB per
            // cache change), each cache gets a fresh session (~70 ms; the
            // weights are shared). The old cache, and so its binding, is gone.
            self.graph_decoder = None;
            let decoder = self.load_graph_decoder(rows, capacity, nblk)?;
            let graph_id = decoder.graph_id;
            let fixed_inputs = [
                match host_embeddings {
                    true => FixedTensorSpec::new(
                        "input_ids",
                        TensorElement::F16,
                        &[rows, 1, runtime.hidden_size],
                    ),
                    false => FixedTensorSpec::new("input_ids", TensorElement::I64, &[rows, 1]),
                },
                FixedTensorSpec::new("rope_cos", TensorElement::F32, &[rows, 1, runtime.head_dim]),
                FixedTensorSpec::new("rope_sin", TensorElement::F32, &[rows, 1, runtime.head_dim]),
                FixedTensorSpec::new("write_index", TensorElement::I64, &[rows]),
                FixedTensorSpec::new("local_mask", TensorElement::Bool, &[rows, 1, capacity]),
                FixedTensorSpec::new("remote_mask", TensorElement::Bool, &[rows, 1, nblk]),
            ];
            let fixed_outputs = [
                FixedTensorSpec::new(
                    "top_values",
                    TensorElement::F32,
                    &[rows, runtime.top_logits],
                ),
                FixedTensorSpec::new("top_ids", TensorElement::I64, &[rows, runtime.top_logits]),
            ];
            let binding = decoder.session.create_static_binding_on_kv(
                &prefill,
                &fixed_inputs,
                &fixed_outputs,
            )?;
            DecodeBinding::Graph { binding, graph_id }
        } else {
            if self.decode.is_none() {
                self.decode = Some(load_llm(
                    &self.backend,
                    &self.artifacts.decode,
                    self.shared_weights.as_ref(),
                )?);
            }
            let decode = self.decode.as_ref().expect("just loaded");
            DecodeBinding::Dynamic(decode.share_kv_binding_outputs(&prefill, &HOST_OUTPUTS)?)
        };
        tracing::debug!(
            model_id = %self.model_id,
            rows,
            capacity,
            cache_mib = prefill.bytes() >> 20,
            cuda_graph = self.settings.cuda_graph,
            bind_ms = started.elapsed().as_millis() as u64,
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

impl UnlimitedOcrAdapter {
    /// Gives the cache and its decode session back (the next request makes
    /// new ones): what an idle model holds beyond its weights.
    pub fn release_idle_cache(&mut self) {
        self.cache = None;
        self.graph_decoder = None;
    }

    /// A decode session of fixed shapes for a new cache.
    fn load_graph_decoder(
        &mut self,
        rows: usize,
        capacity: usize,
        nblk: usize,
    ) -> Result<&mut GraphDecoder> {
        let started = Instant::now();
        let backend = self
            .backend
            .clone()
            .with_dimension_override("batch", rows as i64)
            .with_dimension_override("capacity", capacity as i64)
            .with_dimension_override("blocks", nblk as i64)
            .with_cuda_session_options(CudaSessionOptions {
                cuda_graph: true,
                ..CudaSessionOptions::default()
            });
        let session = load_llm(
            &backend,
            &self.artifacts.decode,
            self.shared_weights.as_ref(),
        )?;
        if session.provider() != ProviderKind::Cuda {
            return Err(InfraError::Unsupported(format!(
                "Unlimited-OCR CUDA graph decode needs CUDA, got {:?}",
                session.provider()
            )));
        }
        tracing::info!(
            model_id = %self.model_id,
            rows,
            capacity,
            load_ms = started.elapsed().as_millis() as u64,
            "Unlimited-OCR decode session loaded"
        );
        Ok(self.graph_decoder.insert(GraphDecoder {
            rows,
            capacity,
            session,
            graph_id: 1,
        }))
    }
}

fn load_llm(
    backend: &OrtBackend,
    path: &std::path::Path,
    shared: Option<&SharedInitializers>,
) -> Result<OrtSession> {
    match shared {
        Some(shared) => backend.load_session_with_initializers(path, shared),
        None => backend.load_session(path),
    }
}

/// Rows of a cache: a power of two (the bucket of the decode session) for
/// `documents`, within `limit` (max_batch and the slot budget).
/// Each page's image token count: 273 in base mode, plus the tile features
/// (10 per tile and row, a newline after each row) for a gundam page with a
/// grid.
fn page_token_counts(
    runtime: &PackageRuntime,
    grids: &[Option<(usize, usize)>],
    gundam: bool,
) -> Vec<usize> {
    let tile_grid = runtime.tiles.as_ref().map_or(0, |t| t.tile_grid);
    grids
        .iter()
        .map(|grid| match grid {
            Some((w, h)) if gundam => {
                runtime.image_tokens_per_page + (tile_grid * w + 1) * tile_grid * h
            }
            _ => runtime.image_tokens_per_page,
        })
        .collect()
}

/// Cache rows for `documents` documents in a cache of block region `region`.
fn group_rows(region: usize, documents: usize, geometry: &Geometry, settings: &Settings) -> usize {
    bucket_rows(
        documents,
        settings
            .max_batch
            .min(settings.max_batch_slots / geometry.capacity(region))
            .max(1),
    )
}

/// The documents (by index) to decode in each cache, by block region: one
/// cache for all when it gives them as many rows as they could get with no
/// slot budget (rows come in powers of two, up to max_batch); otherwise a
/// group per region, so one long document does not leave the short ones fewer
/// rows than they could have.
fn cache_groups(
    regions: &[usize],
    geometry: &Geometry,
    settings: &Settings,
) -> BTreeMap<usize, Vec<usize>> {
    let mut groups = BTreeMap::<usize, Vec<usize>>::new();
    let Some(&merged) = regions.iter().max() else {
        return groups;
    };
    let n = regions.len();
    if group_rows(merged, n, geometry, settings) >= bucket_rows(n, settings.max_batch) {
        groups.insert(merged, (0..n).collect());
    } else {
        for (index, &region) in regions.iter().enumerate() {
            groups.entry(region).or_default().push(index);
        }
    }
    groups
}

/// The image token count of a gundam page with the largest tile grid.
fn largest_gundam_page(runtime: &PackageRuntime) -> usize {
    let Some(tiles) = runtime.tiles.as_ref() else {
        return runtime.image_tokens_per_page;
    };
    let mut largest = 0;
    for w in 1..=tiles.max_tiles {
        for h in 1..=tiles.max_tiles / w {
            if w * h >= tiles.min_tiles {
                largest = largest.max((tiles.tile_grid * w + 1) * tiles.tile_grid * h);
            }
        }
    }
    runtime.image_tokens_per_page + largest
}

fn bucket_rows(documents: usize, limit: usize) -> usize {
    let limit = limit.max(1);
    let floor = 1usize << (usize::BITS - 1 - limit.leading_zeros());
    documents.max(1).next_power_of_two().min(floor)
}

/// One document's result of a decode pass.
#[derive(Debug, Clone)]
struct PassResult {
    /// The output tokens (loops cut out).
    tokens: Vec<u32>,
    generated: usize,
    finish: Finish,
    gundam: bool,
    /// Looped in base mode: read again with tiles.
    retry: bool,
    retried: bool,
}

/// A page's pixel size, from its file header when it is a file.
fn page_size(page: &Page) -> Result<(u32, u32)> {
    match page {
        Page::Image(image) => Ok(image.dimensions()),
        Page::Path(path) => preprocess::page_size(path),
    }
}

/// The block region of a cache: `min` doubled until it holds `needed`.
fn bucket_region(needed: usize, min: usize) -> usize {
    let mut region = min.max(1);
    while region < needed {
        region *= 2;
    }
    region
}

/// The row's next token; when the n-gram ban covers every returned logit
/// (never seen), the best one regardless.
fn choose(sequence: &mut Sequence, ids: &[i64]) -> u32 {
    sequence.pick(ids).unwrap_or_else(|| {
        tracing::warn!("every top logit of an OCR row is banned; taking the best one");
        ids[0] as u32
    })
}

/// The LLM graphs' `input_ids` for `ids` laid out as `shape`: the ids, or with a
/// host table their FP16 embeddings (`shape` + `[hidden]`).
fn token_input(
    embeddings: Option<&[half::f16]>,
    hidden: usize,
    ids: &[u32],
    mut shape: Vec<usize>,
) -> (Vec<usize>, OrtTensorData) {
    match embeddings {
        None => (
            shape,
            OrtTensorData::I64(ids.iter().map(|&id| i64::from(id)).collect()),
        ),
        Some(table) => {
            let mut data = Vec::with_capacity(ids.len() * hidden);
            for &id in ids {
                let row = id as usize * hidden;
                data.extend_from_slice(&table[row..row + hidden]);
            }
            shape.push(hidden);
            (shape, OrtTensorData::F16(data))
        }
    }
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
        vision_mode: OcrVisionMode::parse(spec.metadata.get("vision_mode"))
            .map_err(|e| InfraError::Adapter(format!("model `{}` metadata: {e}", spec.id)))?,
        cuda_graph: match std::env::var(CUDA_GRAPH_ENV) {
            Ok(value) => !matches!(value.trim(), "0" | "false" | "off"),
            Err(_) => spec
                .metadata
                .get("cuda_graph")
                .and_then(|value| value.as_bool())
                .unwrap_or(true),
        },
    })
}

fn ms(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1e3
}

#[cfg(test)]
mod tests;
