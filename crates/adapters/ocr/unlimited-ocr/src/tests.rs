use super::*;
use local_core::{
    AdapterKind, ArtifactKind, BackendKind, LoadPolicy, ModelArtifact, ResourceRequirement,
    RuntimePolicy, TaskKind,
};
use std::{collections::BTreeMap, path::PathBuf};

const BOS: u32 = 0;
const EOS: u32 = 1;
const PAGE: u32 = 50;
const IMG: u32 = 60;

/// A small layout: 5 image tokens per page, blocks of 4, a local window and
/// ring of 8, at least 4 blocks.
fn runtime() -> PackageRuntime {
    PackageRuntime {
        image_size: 64,
        image_tokens_per_page: 5,
        tiles: None,
        image_token_id: IMG,
        page_token_id: PAGE,
        bos_token_id: BOS,
        eos_token_id: EOS,
        instruction: "x".to_string(),
        num_hidden_layers: 1,
        num_key_value_heads: 1,
        head_dim: 4,
        router_dim: 4,
        hidden_size: 4,
        block_size: 4,
        local_window: 8,
        ring: 8,
        min_blocks: 4,
        top_logits: 4,
        no_repeat_ngram_size: 3,
        ngram_window_page: 128,
        ngram_window_document: 1024,
        max_page_tokens: 6,
        rope_inv_freq: vec![0.5, 1.0],
        rope_tok_pairs: 1,
        rope_page_mod: 2,
    }
}

#[test]
fn rope_angles_split_token_and_page_pairs() {
    let mut cos = [0f32; 4];
    let mut sin = [0f32; 4];
    sequence::rope(&runtime(), 3, 5, &mut cos, &mut sin);
    // Pair 0: token 3 x 0.5; pair 1: page 5 mod 2 = 1 x 1.0; both halves alike.
    for (j, angle) in [(0, 1.5f32), (1, 1.0), (2, 1.5), (3, 1.0)] {
        assert!((cos[j] - angle.cos()).abs() < 1e-6 && (sin[j] - angle.sin()).abs() < 1e-6);
    }
}

#[test]
fn buckets_are_powers_of_two() {
    assert_eq!(bucket_rows(1, 8), 1);
    assert_eq!(bucket_rows(3, 8), 4);
    assert_eq!(bucket_rows(5, 8), 8);
    assert_eq!(bucket_rows(5, 6), 4);
    assert_eq!(bucket_rows(7, 7), 4);
    assert_eq!(bucket_region(288, 512), 512);
    assert_eq!(bucket_region(832, 512), 1024);
    assert_eq!(bucket_region(2048, 512), 2048);
}

#[test]
fn documents_share_a_cache_unless_a_long_one_costs_rows() {
    let geometry = Geometry {
        block: 32,
        local_window: 128,
        ring: 128,
        min_blocks: 16,
    };
    let settings = |max_batch| Settings {
        max_new_tokens_per_page: 8192,
        max_batch,
        max_batch_slots: 16384,
        max_pages_per_document: 32,
        max_pages_per_request: 256,
        max_page_tokens: 8192,
        cuda_graph: true,
        vision_mode: OcrVisionMode::Auto,
    };
    let groups = |regions: &[usize], max_batch| {
        cache_groups(regions, &geometry, &settings(max_batch))
            .into_iter()
            .collect::<Vec<_>>()
    };
    // Five one-page documents and a 5-page one (capacity 2176: 7 rows fit,
    // 4 in powers of two): one cache would give them 4 rows of 8.
    assert_eq!(
        groups(&[512, 512, 512, 512, 512, 2048], 8),
        [(512, vec![0, 1, 2, 3, 4]), (2048, vec![5])]
    );
    // Three documents get 4 rows either way: one cache.
    assert_eq!(groups(&[512, 1024, 2048], 8), [(2048, vec![0, 1, 2])]);
    // max_batch 3 gives 2 rows at most, which the largest cache allows too.
    assert_eq!(groups(&[512, 1024, 2048], 3), [(2048, vec![0, 1, 2])]);
    // A document too long for more than one row keeps the others apart.
    assert_eq!(groups(&[512, 16384], 8), [(512, vec![0]), (16384, vec![1])]);
    assert_eq!(groups(&[16384], 8), [(16384, vec![0])]);
    assert!(groups(&[], 8).is_empty());
}

fn limits() -> Limits {
    Limits {
        max_page_tokens: 6,
        max_new_tokens: 100,
        ngram_size: 3,
        ngram_window: 128,
    }
}

/// `[BOS, PAGE, 5 x IMG, PAGE, 5 x IMG, 13, 14]`: 15 tokens.
fn two_pages() -> Sequence {
    Sequence::new(&runtime(), &[13, 14], &[5, 5], limits())
}

#[test]
fn prompt_layout_and_page_coordinates_follow_upstream() {
    let seq = two_pages();
    assert_eq!(seq.prompt, 15);
    assert_eq!(seq.block_region, 16);
    assert_eq!(seq.ids[..3], [BOS, PAGE, IMG]);
    assert_eq!(seq.ids[7], PAGE);
    assert_eq!(seq.ids[13..], [13, 14]);
    assert_eq!(seq.image_mask.iter().filter(|&&m| m).count(), 10);
    // Page 0 holds BOS and the instruction, pages 1 and 2 a marker and images.
    assert_eq!(seq.rope_page, [0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 0, 0]);
    // A running count inside each page bucket.
    assert_eq!(seq.rope_tok, [0, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 1, 2]);
}

#[test]
fn decode_rows_advance_the_page_state_and_use_the_ring() {
    let mut seq = two_pages();
    let region = Geometry::from_runtime(&runtime()).region([seq.block_region]);
    assert_eq!(region, 16);
    let capacity = region + 8;
    // The first generated <PAGE> opens page 1 at its prefill length (6).
    seq.push(PAGE);
    let row = seq.decode_row(capacity, region);
    assert_eq!(
        (row.token, row.rope_tok, row.rope_page, row.slot),
        (PAGE, 6, 1, 15)
    );
    let opened = |mask: &[bool]| {
        mask.iter()
            .enumerate()
            .filter(|(_, &m)| m)
            .map(|(i, _)| i)
            .collect::<Vec<_>>()
    };
    assert_eq!(opened(&row.local), (8..16).collect::<Vec<_>>());
    // Query block 3, local blocks 2: remote blocks 0..=1, both page 0 images.
    assert_eq!(row.remote, [true, true, false, false]);
    // Position 16 is past the block region: ring slot 16.
    seq.push(7);
    let row = seq.decode_row(capacity, region);
    assert_eq!((row.rope_tok, row.rope_page, row.slot), (7, 1, 16));
    assert_eq!(opened(&row.local), vec![9, 10, 11, 12, 13, 14, 15, 16]);
    // The ring wraps after 8 positions.
    for token in 8..16 {
        seq.push(token);
        let row = seq.decode_row(capacity, region);
        assert_eq!(row.slot, 16 + (token as usize - 7) % 8);
    }
    // The second <PAGE> moves the query to page 1's image blocks.
    seq.push(PAGE);
    let row = seq.decode_row(capacity, region);
    assert_eq!((row.rope_tok, row.rope_page), (6, 2));
    assert_eq!(row.remote, [false, false, true, true]);
    assert_eq!(opened(&row.local).len(), 8);
}

#[test]
fn prefill_masks_scope_queries_to_their_page() {
    let seq = two_pages();
    let (local, remote) = seq.prefill_masks(0, 15, 24, 16);
    let row = |q: usize| remote[q * 4..(q + 1) * 4].to_vec();
    // Early queries have no remote block yet.
    assert_eq!(row(5), [false; 4]);
    // A page-2 image query sees no own-page block that far back: all remote ones.
    assert_eq!(row(12), [true, true, false, false]);
    // The instruction has no page: every remote block.
    assert_eq!(row(14), [true, true, false, false]);
    // Causal local window of 8.
    let opened = (0..24).filter(|&s| local[14 * 24 + s]).collect::<Vec<_>>();
    assert_eq!(opened, (7..15).collect::<Vec<_>>());
}

#[test]
fn page_guard_matches_upstream() {
    let mut seq = two_pages();
    // EOS is banned until both pages are open.
    assert_eq!(seq.pick(&[EOS as i64, 9]), Some(9));
    seq.push(PAGE);
    assert_eq!(seq.pick(&[EOS as i64, 9]), Some(9));
    seq.push(9);
    seq.push(PAGE);
    assert_eq!(seq.pick(&[EOS as i64, 9]), Some(EOS));
    // A page of max_page_tokens closes: EOS on the last page.
    for token in 20..26 {
        seq.push(token);
    }
    assert_eq!(seq.pick(&[9, 10]), Some(EOS));
    seq.push(EOS);
    assert_eq!(seq.finish, Some(Finish::Stop));

    // On an earlier page the guard forces the next <PAGE>.
    let mut seq = two_pages();
    seq.push(PAGE);
    for token in 20..26 {
        seq.push(token);
    }
    assert_eq!(seq.pick(&[9]), Some(PAGE));
}

#[test]
fn ngram_ban_covers_generated_ids() {
    let mut seq = two_pages();
    for token in [PAGE, 21, 22, 23, 21] {
        seq.push(token);
    }
    // 21 22 -> 23 would repeat "21 22 23".
    seq.push(22);
    assert_eq!(seq.pick(&[23, 24]), Some(24));
    assert_eq!(seq.pick(&[23]), None);
}

#[test]
fn token_budget_ends_with_length() {
    let mut seq = Sequence::new(
        &runtime(),
        &[13],
        &[5],
        Limits {
            max_new_tokens: 2,
            ..limits()
        },
    );
    seq.push(PAGE);
    assert!(!seq.done());
    seq.push(9);
    assert_eq!(seq.finish, Some(Finish::Length));
}

#[test]
fn pages_split_at_markers() {
    assert_eq!(split_pages("<PAGE>a\n<PAGE> b "), vec!["a", "b"]);
    assert_eq!(split_pages("plain"), vec!["plain"]);
}

fn spec(model_dir: &str, metadata: BTreeMap<String, serde_json::Value>) -> ModelSpec {
    let provider = if cfg!(feature = "cuda") {
        "cuda"
    } else {
        "cpu"
    };
    ModelSpec {
        id: "unlimited-ocr-2-onnx".to_string(),
        name: "Unlimited-OCR-2".to_string(),
        enabled: true,
        task_kinds: vec![TaskKind::OcrRecognize],
        adapter: AdapterKind::UnlimitedOcr,
        backend: BackendKind::Ort,
        artifacts: vec![ModelArtifact {
            kind: ArtifactKind::Local,
            path: PathBuf::from(model_dir),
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
            provider_order: vec![provider.to_string()],
            ..Default::default()
        },
        resources: ResourceRequirement::default(),
        load_policy: LoadPolicy::default(),
        metadata,
    }
}

fn load(model_dir: &str, metadata: BTreeMap<String, serde_json::Value>) -> UnlimitedOcrAdapter {
    let started = Instant::now();
    let adapter = UnlimitedOcrAdapter::load(&spec(model_dir, metadata)).expect("load adapter");
    eprintln!(
        "loaded in {:.1}s, provider {:?}",
        started.elapsed().as_secs_f64(),
        adapter.provider_report()
    );
    if cfg!(feature = "cuda") {
        assert_eq!(
            adapter.provider_report().provider,
            local_backend_ort::ProviderKind::Cuda
        );
    }
    adapter
}

fn report(adapter: &UnlimitedOcrAdapter, label: &str) {
    let t = adapter.last_timings();
    eprintln!(
        "{label}: {} documents / {} pages in {} rows (capacity {}), vision {:.0} ms, prefill {:.0} ms ({} tokens), \
         decode {:.0} ms for {} tokens in {} steps ({:.1} tokens/s)",
        t.documents,
        t.pages,
        t.rows,
        t.capacity,
        t.vision_ms,
        t.prefill_ms,
        t.prompt_tokens,
        t.decode_ms,
        t.generated_tokens,
        t.decode_steps,
        t.generated_tokens as f64 / (t.decode_ms / 1e3)
    );
}

fn smoke_image() -> PathBuf {
    std::env::var_os("LOCAL_UNLIMITED_OCR_TEST_IMAGE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../../../scripts/assets/ocr-input.png")
        })
}

/// `LOCAL_UNLIMITED_OCR_MODEL_DIR=<package> [LOCAL_UNLIMITED_OCR_TEST_IMAGE=<png>]
/// cargo test --release -p local-adapter-unlimited-ocr --features cuda real_model_smoke_if_env_set -- --nocapture`
#[test]
fn real_model_smoke_if_env_set() {
    let Ok(model_dir) = std::env::var("LOCAL_UNLIMITED_OCR_MODEL_DIR") else {
        return;
    };
    let mut adapter = load(&model_dir, BTreeMap::new());
    let page = Page::Path(smoke_image());
    let out = adapter.recognize(&[vec![page]]).expect("ocr");
    report(&adapter, "one page");
    eprintln!("--- text ---\n{}\n------------", out[0].text);
    assert_eq!(out[0].finish, Finish::Stop);
    assert_eq!(out[0].pages.len(), 1);
    assert!(out[0].text.starts_with("<PAGE>"));
    assert!(out[0].pages[0].contains("Local Multimodal Infra"));
}

/// Token-for-token check against the Python runtime of the export script:
/// `LOCAL_UNLIMITED_OCR_REFERENCE=<json written by unlimited_ocr_export parity --json>`
/// with `LOCAL_UNLIMITED_OCR_REFERENCE_CASES=<upstream reference json>` (for the
/// page lists), both runs at the same `LOCAL_UNLIMITED_OCR_MAX_BATCH`.
#[test]
fn python_runtime_parity_if_env_set() {
    let (Ok(model_dir), Ok(reference), Ok(cases)) = (
        std::env::var("LOCAL_UNLIMITED_OCR_MODEL_DIR"),
        std::env::var("LOCAL_UNLIMITED_OCR_REFERENCE"),
        std::env::var("LOCAL_UNLIMITED_OCR_REFERENCE_CASES"),
    ) else {
        return;
    };
    let reference: BTreeMap<String, Vec<u32>> =
        serde_json::from_str(&std::fs::read_to_string(reference).unwrap()).unwrap();
    let cases: BTreeMap<String, serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(cases).unwrap()).unwrap();
    let names = reference.keys().cloned().collect::<Vec<_>>();
    let pages = |name: &String| {
        cases[name]["case"]["pages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| Page::Path(PathBuf::from(p.as_str().unwrap())))
            .collect::<Vec<_>>()
    };
    let crop_mode = |name: &String| cases[name]["case"]["crop_mode"].as_bool().unwrap_or(false);
    let mut adapter = load(&model_dir, BTreeMap::new());
    // As the Python runtime: gundam for references made in crop mode, base
    // for the others.
    let mut outputs = BTreeMap::new();
    for (mode, gundam) in [(OcrVisionMode::Base, false), (OcrVisionMode::Gundam, true)] {
        let picked = names
            .iter()
            .filter(|name| crop_mode(name) == gundam)
            .cloned()
            .collect::<Vec<_>>();
        if picked.is_empty() {
            continue;
        }
        let documents = picked.iter().map(pages).collect::<Vec<_>>();
        let out = adapter.recognize_with(&documents, mode).expect("ocr");
        outputs.extend(picked.into_iter().zip(out));
    }
    let out = names
        .iter()
        .map(|name| outputs.remove(name).unwrap())
        .collect::<Vec<_>>();
    report(&adapter, "parity");
    let tokenizer = Tokenizer::from_file(&adapter.artifacts().tokenizer).unwrap();
    let mut mismatched = Vec::new();
    for (name, doc) in names.iter().zip(&out) {
        let expected = tokenizer
            .decode(&reference[name], false)
            .unwrap()
            .trim()
            .to_string();
        // The page preprocessing (image crate vs PIL resampling) moves pixels
        // slightly, so box coordinates near a tie may differ by one.
        let same_text = without_boxes(&doc.text) == without_boxes(&expected);
        eprintln!(
            "{name}: {} tokens (python {}), identical: {}, identical without boxes: {same_text}",
            doc.generated_tokens,
            reference[name].len(),
            doc.text == expected
        );
        if !same_text {
            mismatched.push(name.clone());
        }
    }
    assert!(
        mismatched.is_empty(),
        "differs from the Python runtime: {mismatched:?}"
    );
}

/// `text` with every `[x1, y1, x2, y2]` box emptied.
fn without_boxes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('[') {
        out.push_str(&rest[..start]);
        let tail = &rest[start..];
        match tail.find(']') {
            Some(end)
                if tail[1..end]
                    .chars()
                    .all(|c| c.is_ascii_digit() || c == ',' || c == ' ') =>
            {
                out.push_str("[]");
                rest = &tail[end + 1..];
            }
            _ => {
                out.push('[');
                rest = &tail[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

#[test]
fn boxes_are_removed_for_comparison() {
    assert_eq!(
        without_boxes("a[1, 2, 3, 4]<FORK>b [x] c[5]"),
        "a[]<FORK>b [x] c[]"
    );
}

/// Every image of `LOCAL_UNLIMITED_OCR_PAGES_DIR` (sorted), recognized as one
/// document and then as one document per page (parallel rows), with
/// timings; `LOCAL_UNLIMITED_OCR_OUT_DIR` keeps the texts.
#[test]
fn pages_dir_if_env_set() {
    let (Ok(model_dir), Ok(pages_dir)) = (
        std::env::var("LOCAL_UNLIMITED_OCR_MODEL_DIR"),
        std::env::var("LOCAL_UNLIMITED_OCR_PAGES_DIR"),
    ) else {
        return;
    };
    let out_dir = std::env::var_os("LOCAL_UNLIMITED_OCR_OUT_DIR").map(PathBuf::from);
    let mut pages = std::fs::read_dir(&pages_dir)
        .expect("read pages dir")
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| {
            matches!(
                path.extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase)
                    .as_deref(),
                Some("png" | "jpg" | "jpeg" | "bmp")
            )
        })
        .collect::<Vec<_>>();
    pages.sort();
    assert!(!pages.is_empty(), "no images in {pages_dir}");
    let mut adapter = load(&model_dir, BTreeMap::new());
    let document = vec![pages.iter().cloned().map(Page::Path).collect::<Vec<_>>()];
    let started = Instant::now();
    let out = adapter.recognize(&document).expect("document");
    report(
        &adapter,
        &format!("one document ({:.1}s)", started.elapsed().as_secs_f64()),
    );
    eprintln!(
        "  document: {} retried {} finish {:?}, {} tokens, pages {}",
        if out[0].gundam { "gundam" } else { "base" },
        out[0].retried,
        out[0].finish,
        out[0].generated_tokens,
        out[0].pages.len()
    );
    assert_eq!(out[0].pages.len(), pages.len());
    let separate = pages
        .iter()
        .cloned()
        .map(|page| vec![Page::Path(page)])
        .collect::<Vec<_>>();
    let started = Instant::now();
    let each = adapter.recognize(&separate).expect("pages");
    report(
        &adapter,
        &format!(
            "page per document ({:.1}s)",
            started.elapsed().as_secs_f64()
        ),
    );
    if let Some(dir) = out_dir {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("document.txt"), &out[0].text).unwrap();
        for (page, doc) in pages.iter().zip(&each) {
            let name = page.file_stem().unwrap().to_string_lossy();
            std::fs::write(dir.join(format!("{name}.txt")), &doc.text).unwrap();
        }
    }
}

/// Every image of `LOCAL_UNLIMITED_OCR_PAGES_DIR` as its own document in
/// `LOCAL_UNLIMITED_OCR_VISION_MODE` (auto, base or gundam; default auto):
/// how each was read (mode, retry, finish) and the timings;
/// `LOCAL_UNLIMITED_OCR_OUT_DIR` keeps the texts.
#[test]
fn vision_mode_pages_if_env_set() {
    let (Ok(model_dir), Ok(pages_dir)) = (
        std::env::var("LOCAL_UNLIMITED_OCR_MODEL_DIR"),
        std::env::var("LOCAL_UNLIMITED_OCR_PAGES_DIR"),
    ) else {
        return;
    };
    let mode = OcrVisionMode::parse(
        std::env::var("LOCAL_UNLIMITED_OCR_VISION_MODE")
            .ok()
            .map(serde_json::Value::String)
            .as_ref(),
    )
    .expect("vision mode");
    let out_dir = std::env::var_os("LOCAL_UNLIMITED_OCR_OUT_DIR").map(PathBuf::from);
    let mut pages = std::fs::read_dir(&pages_dir)
        .expect("read pages dir")
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| {
            matches!(
                path.extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase)
                    .as_deref(),
                Some("png" | "jpg" | "jpeg" | "bmp")
            )
        })
        .collect::<Vec<_>>();
    pages.sort();
    let mut adapter = load(&model_dir, BTreeMap::new());
    let documents = pages
        .iter()
        .cloned()
        .map(|page| vec![Page::Path(page)])
        .collect::<Vec<_>>();
    let started = Instant::now();
    let out = adapter.recognize_with(&documents, mode).expect("ocr");
    report(
        &adapter,
        &format!(
            "{} ({:.1}s)",
            mode.as_str(),
            started.elapsed().as_secs_f64()
        ),
    );
    for (page, doc) in pages.iter().zip(&out) {
        eprintln!(
            "  {:28} {:6} retried {:5} finish {:10} {:5} tokens {:6} chars",
            page.file_stem().unwrap().to_string_lossy(),
            if doc.gundam { "gundam" } else { "base" },
            doc.retried,
            format!("{:?}", doc.finish),
            doc.generated_tokens,
            doc.text.chars().count()
        );
    }
    if let Some(dir) = out_dir {
        std::fs::create_dir_all(&dir).unwrap();
        for (page, doc) in pages.iter().zip(&out) {
            let name = page.file_stem().unwrap().to_string_lossy();
            std::fs::write(dir.join(format!("{name}.txt")), &doc.text).unwrap();
        }
    }
    // A dense page can hold more text than the token budget (Length): only
    // never-ending pages would be a problem, and the guard ends loops.
    for (page, doc) in pages.iter().zip(&out) {
        assert!(!doc.text.is_empty(), "{} has no text", page.display());
    }
}
