//! One document decoded in one cache row: what upstream derives from the
//! token ids (page-2D RoPE coordinates, the image page of every prompt block,
//! the page-count guard) and the cache slots and masks the graphs read.
//! `scripts/local/unlimited_ocr_export.py` (`Sequence`) is the reference.

use crate::artifacts::PackageRuntime;
use std::collections::HashSet;

/// Why a document's generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// The model ended it (EOS, also forced by the page-count guard).
    Stop,
    /// The token budget ran out.
    Length,
    /// Repetition was cut out of the text (the guard closed a looping page).
    Repetition,
}

/// Layout constants of the package (from its manifest).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub block: usize,
    pub local_window: usize,
    pub ring: usize,
    pub min_blocks: usize,
}

impl Geometry {
    pub fn from_runtime(runtime: &PackageRuntime) -> Self {
        Self {
            block: runtime.block_size,
            local_window: runtime.local_window,
            ring: runtime.ring,
            min_blocks: runtime.min_blocks,
        }
    }

    /// The block region (slots `[0, R)`) for prompts of these block regions.
    pub fn region(&self, block_regions: impl IntoIterator<Item = usize>) -> usize {
        block_regions
            .into_iter()
            .fold(self.min_blocks * self.block, usize::max)
    }

    pub fn capacity(&self, region: usize) -> usize {
        region + self.ring
    }
}

/// cos and sin of the page-2D RoPE angles of a token (`[angles, angles]`,
/// float32 as upstream computes them), written to `cos` / `sin` (head_dim each).
pub fn rope(runtime: &PackageRuntime, tok: i64, page: i64, cos: &mut [f32], sin: &mut [f32]) {
    let half = runtime.rope_inv_freq.len();
    let page = page.rem_euclid(runtime.rope_page_mod) as f32;
    let tok = tok as f32;
    for (j, &freq) in runtime.rope_inv_freq.iter().enumerate() {
        let angle = if j < runtime.rope_tok_pairs {
            tok * freq
        } else {
            page * freq
        };
        let (s, c) = angle.sin_cos();
        cos[j] = c;
        cos[j + half] = c;
        sin[j] = s;
        sin[j + half] = s;
    }
}

/// Inputs of one decode row.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodeRow {
    pub token: u32,
    pub rope_tok: i64,
    pub rope_page: i64,
    pub slot: usize,
    pub local: Vec<bool>,
    pub remote: Vec<bool>,
}

#[derive(Debug, Clone)]
pub struct Sequence {
    pub ids: Vec<u32>,
    /// Rows of `ids` that are image tokens.
    pub image_mask: Vec<bool>,
    pub pages: usize,
    pub prompt: usize,
    /// The prompt rounded up to a block: these positions keep their own slot.
    pub block_region: usize,
    pub rope_tok: Vec<i64>,
    pub rope_page: Vec<i64>,
    /// Page of each prompt token as a query (-1: none).
    query_page: Vec<i64>,
    /// (min, max) image page held by each prompt block, (-1, -1) for none.
    block_pages: Vec<(i64, i64)>,
    prompt_pages: i64,
    n_pg: i64,
    pf_cnt: Vec<i64>,
    state_page: i64,
    state_tok: i64,
    marker_count: i64,
    pub generated: Vec<u32>,
    /// Ranges of `generated` cut out of the output (repetition).
    pub excluded: Vec<(usize, usize)>,
    /// The next token, forced (a page closed by the repetition guard).
    forced: Option<u32>,
    /// A loop was cut out.
    pub repetition: bool,
    max_page_tokens: usize,
    max_new_tokens: usize,
    ngram_size: usize,
    ngram_window: usize,
    guard_markers: usize,
    guard_scanned: usize,
    guard_page_len: usize,
    page_token: u32,
    eos_token: u32,
    geometry: Geometry,
    pub finish: Option<Finish>,
}

/// Settings of one sequence.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_page_tokens: usize,
    pub max_new_tokens: usize,
    pub ngram_size: usize,
    pub ngram_window: usize,
}

impl Sequence {
    /// `[BOS] + "<PAGE>" + image tokens per page + instruction`.
    /// `page_tokens`: each page's image token count (273 in base mode, more
    /// with gundam tiles).
    pub fn new(
        runtime: &PackageRuntime,
        instruction: &[u32],
        page_tokens: &[usize],
        limits: Limits,
    ) -> Self {
        let mut ids = vec![runtime.bos_token_id];
        let mut image_mask = vec![false];
        for &count in page_tokens {
            ids.push(runtime.page_token_id);
            image_mask.push(false);
            ids.extend(std::iter::repeat_n(runtime.image_token_id, count));
            image_mask.extend(std::iter::repeat_n(true, count));
        }
        ids.extend_from_slice(instruction);
        image_mask.extend(std::iter::repeat_n(false, instruction.len()));
        Self::from_ids(runtime, ids, image_mask, page_tokens.len(), limits)
    }

    pub fn from_ids(
        runtime: &PackageRuntime,
        ids: Vec<u32>,
        image_mask: Vec<bool>,
        pages: usize,
        limits: Limits,
    ) -> Self {
        let geometry = Geometry::from_runtime(runtime);
        let block = geometry.block;
        let prompt = ids.len();
        let page_token = runtime.page_token_id;
        let mut cum = Vec::with_capacity(prompt);
        let mut count = 0i64;
        for &id in &ids {
            count += i64::from(id == page_token);
            cum.push(count);
        }
        let last_img = ids
            .iter()
            .rposition(|&id| id == runtime.image_token_id)
            .unwrap_or(0);
        let prompt_pages = cum[last_img];
        let in_prefill = |i: usize| i <= last_img;
        let page = (0..prompt)
            .map(|i| {
                if in_prefill(i) {
                    cum[i]
                } else {
                    cum[i] - prompt_pages
                }
                .max(0)
            })
            .collect::<Vec<_>>();
        let n_pg = page.iter().copied().max().unwrap_or(0) + 1;
        let mut running = vec![0i64; n_pg as usize];
        let mut pf_cnt = vec![0i64; n_pg as usize];
        let mut rope_tok = Vec::with_capacity(prompt);
        for (i, &k) in page.iter().enumerate() {
            rope_tok.push(running[k as usize]);
            running[k as usize] += 1;
            if in_prefill(i) {
                pf_cnt[k as usize] += 1;
            }
        }
        let query_page = (0..prompt)
            .map(|i| {
                let q = if in_prefill(i) {
                    cum[i] - 1
                } else {
                    cum[i] - 1 - prompt_pages
                };
                if q >= 0 {
                    q
                } else {
                    -1
                }
            })
            .collect();
        let block_region = prompt.div_ceil(block) * block;
        let block_pages = (0..block_region / block)
            .map(|b| {
                let pages = (b * block..((b + 1) * block).min(prompt))
                    .filter(|&i| ids[i] == runtime.image_token_id)
                    .map(|i| cum[i] - 1);
                pages.fold((-1i64, -1i64), |(lo, hi), p| {
                    if lo < 0 {
                        (p, p)
                    } else {
                        (lo.min(p), hi.max(p))
                    }
                })
            })
            .collect();
        Self {
            state_page: page[prompt - 1],
            state_tok: rope_tok[prompt - 1],
            marker_count: cum[prompt - 1],
            rope_page: page,
            rope_tok,
            query_page,
            block_pages,
            prompt_pages,
            n_pg,
            pf_cnt,
            ids,
            image_mask,
            pages,
            prompt,
            block_region,
            generated: Vec::new(),
            excluded: Vec::new(),
            forced: None,
            repetition: false,
            max_page_tokens: limits.max_page_tokens,
            max_new_tokens: limits.max_new_tokens.max(1),
            ngram_size: limits.ngram_size,
            ngram_window: limits.ngram_window,
            guard_markers: 0,
            guard_scanned: 0,
            guard_page_len: 0,
            page_token,
            eos_token: runtime.eos_token_id,
            geometry,
            finish: None,
        }
    }

    pub fn done(&self) -> bool {
        self.finish.is_some()
    }

    /// Position of the token decode reads next (the last generated one).
    fn position(&self) -> usize {
        self.prompt + self.generated.len() - 1
    }

    /// The cache slot of `position`: its own below the block region, else the ring.
    pub fn slot(&self, position: usize, region: usize) -> usize {
        if position < self.block_region {
            position
        } else {
            region + (position - self.block_region) % self.geometry.ring
        }
    }

    fn page_has_blocks(&self, page: i64) -> bool {
        page >= 0
            && self
                .block_pages
                .iter()
                .any(|&(lo, hi)| lo <= page && page <= hi)
    }

    /// Candidate remote blocks of the query at `position` (Page Gate): blocks
    /// at least `local_blocks` before its own that hold an image token of its
    /// page, or every such block when there is none.
    fn remote(&self, position: usize, nblk: usize, query_page: i64) -> Vec<bool> {
        let block = self.geometry.block;
        let local_blocks = (self.geometry.local_window / block) as i64;
        let qblk = (position / block) as i64;
        let own = self.block_pages.len();
        let remote = (0..nblk)
            .map(|b| (b as i64) <= qblk - local_blocks && b < own)
            .collect::<Vec<_>>();
        let same = (0..nblk)
            .map(|b| {
                remote[b] && query_page >= 0 && {
                    let (lo, hi) = self.block_pages[b];
                    lo <= query_page && query_page <= hi
                }
            })
            .collect::<Vec<_>>();
        if same.iter().any(|&s| s) {
            same
        } else {
            remote
        }
    }

    /// `local_mask [len, capacity]` and `remote_mask [len, nblk]` of the
    /// prompt positions `start..end`, row-major.
    pub fn prefill_masks(
        &self,
        start: usize,
        end: usize,
        capacity: usize,
        region: usize,
    ) -> (Vec<bool>, Vec<bool>) {
        let nblk = region / self.geometry.block;
        let mut local = vec![false; (end - start) * capacity];
        let mut remote = Vec::with_capacity((end - start) * nblk);
        for (row, q) in (start..end).enumerate() {
            let lo = (q + 1).saturating_sub(self.geometry.local_window);
            local[row * capacity + lo..=row * capacity + q].fill(true);
            let mut qp = self.query_page[q];
            if !self.page_has_blocks(qp) {
                qp = -1;
            }
            remote.extend(self.remote(q, nblk, qp));
        }
        (local, remote)
    }

    /// Feeds the last generated token: advances the RoPE state machine and
    /// returns the decode row's inputs.
    pub fn decode_row(&mut self, capacity: usize, region: usize) -> DecodeRow {
        let token = *self
            .generated
            .last()
            .expect("decode follows the first generated token");
        let position = self.position();
        if token == self.page_token {
            self.state_page = (self.state_page + 1).min(self.n_pg - 1);
            self.state_tok = self.pf_cnt[self.state_page as usize];
            self.marker_count += 1;
        } else {
            self.state_tok += 1;
        }
        let mut query_page = self.marker_count - 1 - self.prompt_pages;
        if !self.page_has_blocks(query_page) {
            query_page = -1;
        }
        let mut local = vec![false; capacity];
        let lo = (position + 1).saturating_sub(self.geometry.local_window);
        for q in lo..=position {
            local[self.slot(q, region)] = true;
        }
        DecodeRow {
            token,
            rope_tok: self.state_tok,
            rope_page: self.state_page,
            slot: self.slot(position, region),
            local,
            remote: self.remote(position, region / self.geometry.block, query_page),
        }
    }

    /// Upstream's no-repeat-ngram ban over the generated ids.
    fn banned(&self) -> HashSet<u32> {
        let gen = &self.generated;
        let n = self.ngram_size;
        let mut banned = HashSet::new();
        if n == 0 || gen.len() < n {
            return banned;
        }
        let prefix = &gen[gen.len() - (n - 1)..];
        let start = gen.len().saturating_sub(self.ngram_window);
        for i in start..gen.len() + 1 - n {
            if &gen[i..i + n - 1] == prefix {
                banned.insert(gen[i + n - 1]);
            }
        }
        banned
    }

    /// The next token from the row's best logits (descending): greedy with
    /// the n-gram ban and upstream's page-count guard. `None` when every
    /// candidate is banned.
    pub fn pick(&mut self, top_ids: &[i64]) -> Option<u32> {
        if let Some(token) = self.forced.take() {
            return Some(token);
        }
        if self.generated.len() > self.guard_scanned {
            let tail = &self.generated[self.guard_scanned..];
            match tail.iter().rposition(|&t| t == self.page_token) {
                Some(last) => {
                    self.guard_markers += tail.iter().filter(|&&t| t == self.page_token).count();
                    self.guard_page_len = tail.len() - 1 - last;
                }
                None => self.guard_page_len += tail.len(),
            }
            self.guard_scanned = self.generated.len();
        }
        let markers = self.guard_markers;
        if markers > self.pages {
            return Some(self.eos_token);
        }
        if self.max_page_tokens > 0 && self.guard_page_len >= self.max_page_tokens {
            return Some(if markers < self.pages {
                self.page_token
            } else {
                self.eos_token
            });
        }
        let mut banned = self.banned();
        if markers < self.pages {
            banned.insert(self.eos_token);
        }
        top_ids
            .iter()
            .map(|&id| id as u32)
            .find(|id| !banned.contains(id))
    }

    /// Cuts `generated[from..]` (a loop) out of the output and closes the
    /// current page: the next token is `<PAGE>` while pages remain, else the
    /// end. Decoding goes on from the model's state (its cache keeps the loop,
    /// the text does not).
    pub fn cut_repetition(&mut self, from: usize) {
        let end = self.generated.len();
        if from < end {
            self.excluded.push((from, end));
        }
        let markers = self.generated[..end]
            .iter()
            .filter(|&&t| t == self.page_token)
            .count();
        self.forced = Some(if markers < self.pages {
            self.page_token
        } else {
            self.eos_token
        });
        self.repetition = true;
    }

    /// The generated tokens kept for the output.
    pub fn output_tokens(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.generated.len());
        let mut next = 0;
        for &(from, to) in &self.excluded {
            out.extend_from_slice(&self.generated[next.min(from)..from]);
            next = next.max(to);
        }
        out.extend_from_slice(&self.generated[next.min(self.generated.len())..]);
        out
    }

    pub fn push(&mut self, token: u32) {
        if token == self.eos_token {
            self.finish = Some(if self.repetition {
                Finish::Repetition
            } else {
                Finish::Stop
            });
            return;
        }
        self.generated.push(token);
        if self.generated.len() >= self.max_new_tokens {
            self.finish = Some(Finish::Length);
        }
    }
}
