//! Package layout written by `scripts/local/unlimited_ocr_export.py export`.

use local_backend_ort::InitializerRange;
use local_core::ModelSpec;
use local_error::{InfraError, Result};
use serde::Deserialize;
use std::{
    fs,
    path::{Path, PathBuf},
};

pub const MANIFEST_FILE: &str = "manifest.json";
pub const MANIFEST_SCHEMA: &str = "local.unlimited_ocr.package.v2";

#[derive(Debug, Clone, Deserialize)]
pub struct PackageManifest {
    pub schema: String,
    pub graphs: PackageGraphs,
    pub runtime: PackageRuntime,
    #[serde(default)]
    pub precision: PackagePrecision,
    #[serde(default)]
    pub device_shared_initializers: Option<DeviceSharedInitializers>,
    /// Weights both vision graphs reference.
    #[serde(default)]
    pub vision_shared_initializers: Option<DeviceSharedInitializers>,
    /// ONNX Runtime custom op library (CUDA) the LLM graphs use.
    #[serde(default)]
    pub custom_ops_library: Option<String>,
    /// Host embeddings: the LLM graphs' `input_ids` are FP16 embeddings looked
    /// up in this table (kept in host memory).
    #[serde(default)]
    pub embeddings: Option<EmbeddingTable>,
}

/// A raw row-major FP16 `[rows, dim]` table.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct EmbeddingTable {
    pub file: String,
    pub rows: usize,
    pub dim: usize,
    pub element: String,
}

/// Weights the prefill and decode graphs both reference: uploaded once and
/// handed to both sessions.
#[derive(Debug, Clone, Deserialize)]
pub struct DeviceSharedInitializers {
    pub data_file: String,
    pub tensors: Vec<InitializerRange>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct PackagePrecision {
    /// `int8`: CUTLASS-prepacked weights that only the CUDA `QMoE` kernel reads.
    #[serde(default)]
    pub routed_experts: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PackageGraphs {
    pub vision: String,
    /// Gundam tiles (640x640); packages without it read pages in base mode only.
    #[serde(default)]
    pub vision_tile: Option<String>,
    pub prefill: String,
    pub decode: String,
}

/// Gundam mode: the page is also read as 640x640 tiles (upstream crop_mode).
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct TileLayout {
    pub tile_size: u32,
    /// Features per tile side (10: 100 per tile).
    pub tile_grid: usize,
    pub min_tiles: usize,
    pub max_tiles: usize,
    /// f32 `[hidden]` file: the feature that ends each row of tile features.
    pub newline: String,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct PackageRuntime {
    pub image_size: u32,
    pub image_tokens_per_page: usize,
    #[serde(flatten, default)]
    pub tiles: Option<TileLayout>,
    pub image_token_id: u32,
    pub page_token_id: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    /// Text after the page images (`Multi page parsing.`).
    pub instruction: String,
    pub num_hidden_layers: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    /// Router key width (one head).
    pub router_dim: usize,
    pub hidden_size: usize,
    /// SR-SWA: blocks of `block_size` tokens, a `local_window` read without
    /// bias, a `ring` of generated slots after the block region, which is at
    /// least `min_blocks` blocks (the router's top-16).
    pub block_size: usize,
    pub local_window: usize,
    pub ring: usize,
    pub min_blocks: usize,
    /// Logits per row the graphs return (best first).
    pub top_logits: usize,
    pub no_repeat_ngram_size: usize,
    /// n-gram ban window of one-page and of multi-page documents.
    pub ngram_window_page: usize,
    pub ngram_window_document: usize,
    /// Page-count guard: a page this long is closed (the next `<PAGE>` forced).
    pub max_page_tokens: usize,
    /// Page-2D RoPE: angle `j` is `tok * f[j]` for `j < rope_tok_pairs`, else
    /// `(page mod rope_page_mod) * f[j]`; the graphs take cos/sin of
    /// `[angles, angles]`.
    pub rope_inv_freq: Vec<f32>,
    pub rope_tok_pairs: usize,
    pub rope_page_mod: i64,
}

#[derive(Debug, Clone)]
pub struct UnlimitedOcrArtifacts {
    pub root: PathBuf,
    pub vision: PathBuf,
    /// The gundam tile graph and the newline feature (both or neither).
    pub vision_tile: Option<(PathBuf, PathBuf)>,
    pub prefill: PathBuf,
    pub decode: PathBuf,
    pub tokenizer: PathBuf,
    pub custom_ops: Option<PathBuf>,
    pub embeddings: Option<PathBuf>,
    pub manifest: PackageManifest,
}

impl UnlimitedOcrArtifacts {
    pub fn from_spec(spec: &ModelSpec) -> Result<Self> {
        let root = spec
            .artifacts
            .first()
            .map(|artifact| artifact.path.clone())
            .filter(|path| !path.as_os_str().is_empty())
            .ok_or_else(|| InfraError::ModelNotConfigured {
                model_id: spec.id.clone(),
                reason: "OCR model has no artifact directory".to_string(),
            })?;
        Self::open(&spec.id, root)
    }

    pub fn open(model_id: &str, root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let missing = |name: &str| InfraError::ModelNotConfigured {
            model_id: model_id.to_string(),
            reason: format!("{name} is missing below {}", root.display()),
        };
        let manifest_path = root.join(MANIFEST_FILE);
        if !manifest_path.is_file() {
            return Err(missing(MANIFEST_FILE));
        }
        let text = fs::read_to_string(&manifest_path)
            .map_err(|e| InfraError::io(Some(manifest_path.clone()), e))?;
        let manifest: PackageManifest = serde_json::from_str(&text)
            .map_err(|e| InfraError::Adapter(format!("parse {}: {e}", manifest_path.display())))?;
        if manifest.schema != MANIFEST_SCHEMA {
            return Err(InfraError::Adapter(format!(
                "{} has schema `{}`, expected `{MANIFEST_SCHEMA}`; re-export with scripts/local/unlimited_ocr_export.py",
                manifest_path.display(),
                manifest.schema
            )));
        }
        let vision = root.join(&manifest.graphs.vision);
        let vision_tile = match (&manifest.graphs.vision_tile, &manifest.runtime.tiles) {
            (Some(graph), Some(tiles)) => Some((root.join(graph), root.join(&tiles.newline))),
            _ => None,
        };
        let vision_data = manifest
            .vision_shared_initializers
            .as_ref()
            .filter(|shared| !shared.tensors.is_empty())
            .map(|shared| root.join(&shared.data_file));
        let prefill = root.join(&manifest.graphs.prefill);
        let decode = root.join(&manifest.graphs.decode);
        let tokenizer = root.join("tokenizer.json");
        let shared_data = manifest
            .device_shared_initializers
            .as_ref()
            .map(|shared| root.join(&shared.data_file));
        let embeddings = manifest
            .embeddings
            .as_ref()
            .map(|table| root.join(&table.file));
        if let Some(table) = &manifest.embeddings {
            if table.element != "f16" || table.dim != manifest.runtime.hidden_size {
                return Err(InfraError::Adapter(format!(
                    "{}: embeddings must be f16 [rows, {}]",
                    manifest_path.display(),
                    manifest.runtime.hidden_size
                )));
            }
        }
        let custom_ops = manifest
            .custom_ops_library
            .as_ref()
            .map(|name| root.join(name));
        if manifest.runtime.rope_inv_freq.len() * 2 != manifest.runtime.head_dim
            || manifest.runtime.rope_tok_pairs > manifest.runtime.rope_inv_freq.len()
            || manifest.runtime.rope_page_mod <= 0
        {
            return Err(InfraError::Adapter(format!(
                "{}: rope_inv_freq / rope_tok_pairs / rope_page_mod do not fit head_dim {}",
                manifest_path.display(),
                manifest.runtime.head_dim
            )));
        }
        for path in [&vision, &prefill, &decode, &tokenizer]
            .into_iter()
            .chain(shared_data.as_ref())
            .chain(custom_ops.as_ref())
            .chain(embeddings.as_ref())
            .chain(vision_data.as_ref())
            .chain(
                vision_tile
                    .iter()
                    .flat_map(|(graph, newline)| [graph, newline]),
            )
        {
            if !path.is_file() {
                return Err(missing(
                    &path.file_name().unwrap_or_default().to_string_lossy(),
                ));
            }
        }
        Ok(Self {
            root,
            vision,
            vision_tile,
            prefill,
            decode,
            tokenizer,
            custom_ops,
            embeddings,
            manifest,
        })
    }
}
