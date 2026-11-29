//! Degenerate repetition (a decoding loop) in the generated tokens.
//!
//! On pages it cannot read (small print scaled down, damaged scans) the model
//! can fall into a loop: one phrase or block again and again until the token
//! budget runs out. The no-repeat-ngram ban does not stop it when the copies
//! differ only in their layout boxes (`<BLOCK>text[x1, y1, x2, y2]<FORK>`), so
//! loops are looked for in the *content* tokens alone: tokens without a letter
//! (box coordinates, digits, punctuation) and markup tokens are skipped.
//!
//! The copies of a loop are seldom exact: blocks break off mid-sentence at
//! different points and restart. The test is therefore how much of the recent
//! text repeats itself: in the last [`WINDOW`] content tokens, a tail of at
//! least [`MIN_LOOP_TOKENS`] tokens of which [`MIN_COVERED`] end an
//! [`NGRAM`]-gram already seen in the window. Tuned on 219 outputs of 18 public
//! pages (upstream bf16/fp32, base and gundam, and the exports): every loop
//! found, typically 400-1000 tokens in, and no ordinary page flagged.

use tokenizers::Tokenizer;

/// The repeated n-grams looked for (content tokens).
pub const NGRAM: usize = 6;
/// A loop: a tail of at least this many content tokens...
pub const MIN_LOOP_TOKENS: usize = 96;
/// ...of which at least this share ends an n-gram seen before in the window.
pub const MIN_COVERED: f64 = 0.8;
/// Content tokens looked at (the most recent).
pub const WINDOW: usize = 256;

/// Which vocabulary entries are content tokens.
#[derive(Debug, Clone)]
pub struct TokenClasses {
    content: Vec<bool>,
}

impl TokenClasses {
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Self {
        let size = tokenizer.get_vocab_size(true);
        let special = tokenizer
            .get_added_tokens_decoder()
            .into_keys()
            .map(|id| id as usize)
            .collect::<std::collections::HashSet<_>>();
        let content = (0..size)
            .map(|id| {
                !special.contains(&id)
                    && tokenizer
                        .decode(&[id as u32], false)
                        .map(|text| text.chars().any(char::is_alphabetic))
                        .unwrap_or(false)
            })
            .collect();
        Self { content }
    }

    /// For tests: content flags by id.
    #[cfg(test)]
    pub fn from_flags(content: Vec<bool>) -> Self {
        Self { content }
    }

    fn is_content(&self, id: u32) -> bool {
        self.content.get(id as usize).copied().unwrap_or(false)
    }
}

/// The index in `generated` to cut from when its end is a loop (the first
/// copy is kept: the cut is at the start of the first repeated n-gram), else
/// `None`. The caller passes one page's tokens: a page that repeats the one
/// before it is not a loop.
pub fn find_loop(generated: &[u32], classes: &TokenClasses) -> Option<usize> {
    // Positions (in `generated`) of the most recent content tokens.
    let mut positions = Vec::with_capacity(WINDOW.min(generated.len()));
    for (i, &id) in generated.iter().enumerate().rev() {
        if positions.len() == WINDOW {
            break;
        }
        if classes.is_content(id) {
            positions.push(i);
        }
    }
    positions.reverse();
    let n = positions.len();
    if n < MIN_LOOP_TOKENS {
        return None;
    }
    let tokens = positions.iter().map(|&i| generated[i]).collect::<Vec<_>>();
    // covered[j]: the n-gram ending at j appeared earlier in the window.
    let mut seen = std::collections::HashSet::with_capacity(n);
    let mut covered = vec![false; n];
    for j in NGRAM - 1..n {
        let gram = &tokens[j + 1 - NGRAM..=j];
        if !seen.insert(gram) {
            covered[j] = true;
        }
    }
    // The longest tail that is a loop.
    let mut start = None;
    let mut count = 0usize;
    for i in (0..n).rev() {
        count += usize::from(covered[i]);
        let length = n - i;
        if length >= MIN_LOOP_TOKENS && count as f64 >= MIN_COVERED * length as f64 {
            start = Some(i);
        }
    }
    let start = start?;
    // covered[j] marks where a repeated n-gram ends: the copy starts NGRAM - 1
    // content tokens earlier.
    let first = (start..n).find(|&i| covered[i])?;
    Some(positions[first + 1 - NGRAM])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(tokens seen, cut)` of the first check, every 16 tokens, that finds a loop.
    fn scan(generated: &[u32]) -> Option<(usize, usize)> {
        (16..=generated.len())
            .step_by(16)
            .find_map(|end| find_loop(&generated[..end], &classes()).map(|cut| (end, cut)))
    }

    /// Ids below 100 are content tokens, 100 and above are boxes/markup.
    fn classes() -> TokenClasses {
        TokenClasses::from_flags((0..200).map(|id| id < 100).collect())
    }

    #[test]
    fn a_loop_broken_into_blocks_is_found() {
        // "He was a small company in the first year of the year." four times a
        // block, each block cut off at a different point, with box tokens between.
        let sentence = [10u32, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
        let mut generated = (40..80u32).collect::<Vec<_>>(); // ordinary text first
        for block in 0..12u32 {
            generated.extend([150, 160 + block, 151]);
            for copy in 0..4 {
                let take = if copy == 3 {
                    5 + (block as usize % 6)
                } else {
                    sentence.len()
                };
                generated.extend(&sentence[..take]);
            }
        }
        // Checked every 16 tokens, as the adapter does.
        let (seen, cut) = scan(&generated).expect("a loop");
        assert!(seen < 300, "found only after {seen} tokens");
        // Cut after the first sentence copy: the ordinary text and one copy stay.
        assert!(
            cut > 40 + 3 && cut <= 40 + 3 + sentence.len() + 6,
            "cut at {cut}"
        );
    }

    #[test]
    fn ordinary_text_is_not_a_loop() {
        let generated = (0..90u32)
            .cycle()
            .take(300)
            .enumerate()
            .map(|(i, t)| (t + i as u32 / 90) % 100)
            .collect::<Vec<_>>();
        assert_eq!(find_loop(&generated[..95], &classes()), None);
        let text = (0..100u32).chain(0..20).collect::<Vec<_>>();
        assert_eq!(find_loop(&text, &classes()), None);
        // Box and markup tokens never make a loop.
        let boxes = (100..200u32).cycle().take(1000).collect::<Vec<_>>();
        assert_eq!(find_loop(&boxes, &classes()), None);
    }

    #[test]
    fn a_short_phrase_repeated_many_times_is_a_loop() {
        let mut generated = (40..60u32).collect::<Vec<_>>();
        for _ in 0..40 {
            generated.extend([30, 31, 32, 120]); // "world of the ,"
        }
        let (_, cut) = scan(&generated).expect("a loop");
        assert!((20..20 + 12).contains(&cut), "cut at {cut}");
    }
}
