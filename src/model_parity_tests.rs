//! End-to-end parity with HuggingFace `tokenizers` on real models, for the
//! flows the fixed-corpus tests in `lib.rs` cannot reach:
//!
//! - cross-call state: different inputs sharing a long prefix on one thread
//!   (split cache), several tokenizers sharing a thread (cache keys), the
//!   opt-in prefix cache;
//! - randomized adversarial input, long whitespace runs on small stacks, and
//!   inputs large enough for every parallel path and cache growth;
//! - the metaspace / byte-fallback pipeline (Gemma 4).
//!
//! Needs the HF Hub or a warm HF cache.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::test_support::{
    MARKS, Rng, SPLIT_CACHE_PAIRS, WHITESPACE, adversarial_text, assert_no_failures, chat_requests,
    load_hf, load_ours, prose, random_scalar,
};
use crate::{DecodeStream, NewToken, Tokenizer};

const QWEN3: &str = "Qwen/Qwen3-0.6B";
const GPT_OSS: &str = "openai/gpt-oss-120b";
const KIMI: &str = "hoangquan456/Kimi-K2.5";
const GEMMA4: &str = "google/gemma-4-31B-it";
const MINIMAX: &str = "MiniMaxAI/MiniMax-M2.1";
/// An o200k-style byte-level BPE with `ignore_merges`.
const INKLING2: &str = "thinkingmachines/Inkling-2-Small";

/// Both implementations of one model.
struct Pair {
    name: &'static str,
    ours: Tokenizer,
    hf: tokenizers::Tokenizer,
}

/// The pair for `name`, loaded once per test process and shared by tests.
/// Sharing is safe: every cache involved is thread-local or keyed by input.
fn shared_pair(name: &'static str) -> &'static Pair {
    static PAIRS: Mutex<Option<HashMap<&'static str, &'static Pair>>> = Mutex::new(None);
    let mut pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner());
    pairs
        .get_or_insert_with(HashMap::new)
        .entry(name)
        .or_insert_with(|| {
            Box::leak(Box::new(Pair {
                name,
                ours: load_ours(name),
                hf: load_hf(name),
            }))
        })
}

impl Pair {
    fn hf_ids(&self, input: &str, add_special_tokens: bool) -> Vec<u32> {
        self.hf
            .encode(input, add_special_tokens)
            .unwrap_or_else(|e| panic!("{}: HF encode failed: {e}", self.name))
            .get_ids()
            .to_vec()
    }

    /// Describe how `got` differs from HF's ids for `input`, or `None`.
    fn diff(&self, input: &str, got: &[u32], add_special_tokens: bool) -> Option<String> {
        let want = self.hf_ids(input, add_special_tokens);
        (got != want).then(|| describe_diff(self.name, input, got, &want))
    }

    /// Encode with fastokens (on the calling thread) and compare with HF.
    fn check(&self, input: &str, add_special_tokens: bool) -> Option<String> {
        match self
            .ours
            .encode_with_special_tokens(input, add_special_tokens)
        {
            Ok(got) => self.diff(input, &got, add_special_tokens),
            Err(e) => Some(format!(
                "{}: {:?}: encode error {e}",
                self.name,
                preview(input)
            )),
        }
    }
}

fn preview(s: &str) -> String {
    if s.chars().count() <= 60 {
        return s.to_string();
    }
    let head: String = s.chars().take(30).collect();
    let tail: String = s
        .chars()
        .rev()
        .take(30)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("{head}…[{} bytes]…{tail}", s.len())
}

fn describe_diff(model: &str, input: &str, got: &[u32], want: &[u32]) -> String {
    let at = got
        .iter()
        .zip(want)
        .position(|(a, b)| a != b)
        .unwrap_or(got.len().min(want.len()));
    let from = at.saturating_sub(3);
    format!(
        "{model}: {:?}: {} vs {} ids, first diff at {at}\n    ours: {:?}\n    hf:   {:?}",
        preview(input),
        got.len(),
        want.len(),
        &got[from..(at + 4).min(got.len())],
        &want[from..(at + 4).min(want.len())],
    )
}

// ── Split cache across different inputs ─────────────────────────────────────

fn shared_prefix_pair_failures(pair: &Pair, pairs: &[(String, String)]) -> Vec<String> {
    let mut failures = Vec::new();
    for (a, b) in pairs {
        // A primes the thread-local caches; B must not depend on it.
        let _ = pair.ours.encode(a);
        if let Some(f) = pair.check(b, false) {
            failures.push(format!("after A={:?}:\n  {f}", preview(a)));
        }
    }
    // The production shape: many requests through the rayon pool, whose
    // worker threads keep their caches across items.
    let batch: Vec<&str> = pairs
        .iter()
        .flat_map(|(a, b)| [a.as_str(), b.as_str()])
        .collect();
    let got = pair.ours.encode_batch(&batch, false).unwrap();
    for (input, ids) in batch.iter().zip(&got) {
        if let Some(f) = pair.diff(input, ids, false) {
            failures.push(format!("encode_batch:\n  {f}"));
        }
    }
    failures
}

#[test]
fn qwen3_split_cache_known_pairs() {
    let pair = shared_pair(QWEN3);
    let prefix = "word ".repeat(1000);
    let pairs: Vec<(String, String)> = SPLIT_CACHE_PAIRS
        .iter()
        .map(|(a, b)| (format!("{prefix}{a}"), format!("{prefix}{b}")))
        .collect();
    assert_no_failures(
        "Qwen3 B-after-A (known pairs)",
        &shared_prefix_pair_failures(pair, &pairs),
    );
}

/// Shared prefixes ≥ 4 KiB (the split cache's reuse threshold) from prose,
/// single-character whitespace runs and adversarial text, ending in
/// whitespace half the time; short random tails.
fn shared_prefix_pairs(seed: u64, n: usize) -> Vec<(String, String)> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let mut prefix = match rng.below(3) {
                0 => prose(&mut rng, 900),
                1 => rng.pick(WHITESPACE).repeat(4200 + rng.below(2000)),
                _ => {
                    let mut s = String::new();
                    while s.len() < 4200 {
                        s.push_str(&adversarial_text(&mut rng, 40));
                    }
                    s
                }
            };
            if rng.chance(1, 2) {
                prefix.push_str(&rng.pick(WHITESPACE).repeat(1 + rng.below(6)));
            }
            let (ka, kb) = (1 + rng.below(6), 1 + rng.below(6));
            let a = format!("{prefix}{}", adversarial_text(&mut rng, ka));
            let b = format!("{prefix}{}", adversarial_text(&mut rng, kb));
            (a, b)
        })
        .collect()
}

#[test]
fn shared_prefix_pairs_match_huggingface() {
    let pairs = shared_prefix_pairs(0x5eed_1001, 150);
    let mut failures = Vec::new();
    for model in [QWEN3, GPT_OSS, KIMI, GEMMA4, INKLING2] {
        failures.extend(shared_prefix_pair_failures(shared_pair(model), &pairs));
    }
    assert_no_failures("B-after-A shared-prefix fuzz", &failures);
}

// ── Combining marks ─────────────────────────────────────────────────────────

#[test]
fn qwen3_combining_mark_pairs_match_huggingface() {
    let pair = shared_pair(QWEN3);
    let inputs = [
        "\u{6e0}\u{7fd}",
        "\u{341}\u{7fd}",
        "\u{30a}\u{7fd}",
        "\u{368}\u{7fd}",
        "\u{308}\u{7fd}",
        "\u{1aeb}\u{35b}",
        "\u{1aeb}\u{34e}",
        "\u{346}\u{8cf}",
        // The same pairs inside words and after other text.
        "word\u{6e0}\u{7fd} x",
        "a\u{346}\u{8cf}b",
    ];
    let failures: Vec<String> = inputs.iter().filter_map(|s| pair.check(s, false)).collect();
    assert_no_failures("Qwen3 combining-mark pairs", &failures);
}

// ── Long whitespace runs on small stacks ────────────────────────────────────

fn long_whitespace_inputs() -> Vec<String> {
    let mut inputs = Vec::new();
    for ws in [" ", "\t", "\n", "\r\n", "\u{3000}", "\u{a0}", " \n", "\n "] {
        // Below and above the 16 KiB parallel-regex threshold.
        inputs.push(ws.repeat(8192 / ws.len()));
        inputs.push(ws.repeat(64 * 1024 / ws.len()));
        inputs.push(format!("{}word{}", ws.repeat(4096), ws.repeat(4096)));
    }
    inputs
}

#[test]
fn long_whitespace_runs_match_huggingface_on_a_small_stack() {
    crate::test_support::run_in_child(
        "model_parity_tests::long_whitespace_runs_match_huggingface_on_a_small_stack",
        long_whitespace_runs_body,
    );
}

fn long_whitespace_runs_body() {
    let inputs = long_whitespace_inputs();
    let mut failures = Vec::new();
    for model in [QWEN3, GPT_OSS, KIMI, GEMMA4, INKLING2] {
        let pair = shared_pair(model);
        let want: Vec<Vec<u32>> = inputs.iter().map(|s| pair.hf_ids(s, false)).collect();
        // Small stack; an overflow aborts the child process and fails the test.
        let got: Vec<Vec<u32>> = std::thread::scope(|scope| {
            std::thread::Builder::new()
                .stack_size(512 * 1024)
                .spawn_scoped(scope, || {
                    inputs
                        .iter()
                        .map(|s| pair.ours.encode(s).unwrap())
                        .collect()
                })
                .unwrap()
                .join()
                .unwrap()
        });
        let batched = pair.ours.encode_batch(&inputs, false).unwrap();
        for ((input, want), (got, batched)) in
            inputs.iter().zip(&want).zip(got.iter().zip(&batched))
        {
            if got != want {
                failures.push(describe_diff(model, input, got, want));
            }
            if batched != want {
                failures.push(format!(
                    "encode_batch: {}",
                    describe_diff(model, input, batched, want)
                ));
            }
        }
    }
    assert_no_failures("long whitespace runs", &failures);
}

// ── Randomized parity ───────────────────────────────────────────────────────

fn fuzz_failures(pair: &Pair, seed: u64, n: usize) -> Vec<String> {
    let mut rng = Rng::new(seed);
    let mut failures = Vec::new();
    for i in 0..n {
        let input = match i % 4 {
            0 => (0..1 + rng.below(16))
                .map(|_| random_scalar(&mut rng))
                .collect(),
            1 => {
                // Marks stacked on (or without) a base character.
                let mut s = String::new();
                for _ in 0..1 + rng.below(4) {
                    if rng.chance(1, 2) {
                        s.push(random_scalar(&mut rng));
                    }
                    for _ in 0..1 + rng.below(3) {
                        s.push(rng.pick(MARKS));
                    }
                }
                s
            }
            _ => {
                let k = 1 + rng.below(30);
                adversarial_text(&mut rng, k)
            }
        };
        if let Some(f) = pair.check(&input, i % 2 == 0) {
            failures.push(f);
        }
    }
    failures
}

/// Decoding random id sequences (biased toward specials and the low ids where
/// byte / byte-fallback tokens live) matches HF, with both skip flags.
fn decode_failures(pair: &Pair, seed: u64, n: usize) -> Vec<String> {
    let vocab = pair.hf.get_vocab_size(true) as u32;
    let specials: Vec<u32> = pair
        .hf
        .get_added_tokens_decoder()
        .into_iter()
        .filter(|(_, t)| t.special)
        .map(|(id, _)| id)
        .collect();
    let mut rng = Rng::new(seed);
    let mut failures = Vec::new();
    for _ in 0..n {
        let ids: Vec<u32> = (0..1 + rng.below(12))
            .map(|_| match rng.below(4) {
                0 if !specials.is_empty() => rng.pick(&specials),
                1 => rng.below(600) as u32,
                _ => rng.below(vocab as usize) as u32,
            })
            .collect();
        for skip in [false, true] {
            let want = pair.hf.decode(&ids, skip).unwrap();
            match pair.ours.decode(&ids, skip) {
                Ok(got) if got == want => {}
                Ok(got) => failures.push(format!(
                    "{}: decode({ids:?}, skip={skip}): ours {got:?} hf {want:?}",
                    pair.name
                )),
                Err(e) => failures.push(format!("{}: decode({ids:?}): {e}", pair.name)),
            }
        }
    }
    failures
}

#[test]
fn random_inputs_match_huggingface() {
    let mut failures = Vec::new();
    for (i, model) in [QWEN3, GPT_OSS, KIMI, GEMMA4, INKLING2]
        .into_iter()
        .enumerate()
    {
        let pair = shared_pair(model);
        failures.extend(fuzz_failures(pair, 0x5eed_2000 + i as u64, 2000));
    }
    assert_no_failures("random-input encode parity", &failures);
}

#[test]
fn random_id_sequences_decode_like_huggingface() {
    let mut failures = Vec::new();
    for (i, model) in [QWEN3, GPT_OSS, KIMI, GEMMA4, INKLING2]
        .into_iter()
        .enumerate()
    {
        let pair = shared_pair(model);
        failures.extend(decode_failures(pair, 0x5eed_2100 + i as u64, 1500));
    }
    assert_no_failures("random-id decode parity", &failures);
}

// ── Large inputs: parallel paths and cache growth ───────────────────────────

/// ~200 KiB with tens of thousands of distinct short pretokens, so one encode
/// crosses every parallel threshold (16 KiB regex, 64 KiB scan / BPE) and
/// grows the pretoken cache past its initial size.
fn large_input(seed: u64, newlines: bool) -> String {
    let mut rng = Rng::new(seed);
    let mut s = String::new();
    while s.len() < 200 * 1024 {
        match rng.below(6) {
            0 => {
                let k = 1 + rng.below(20);
                s.push_str(&adversarial_text(&mut rng, k));
            }
            1 => {
                // A unique pseudo-word, to defeat the caches.
                s.push(' ');
                for _ in 0..3 + rng.below(12) {
                    s.push((b'a' + rng.below(26) as u8) as char);
                }
            }
            2 => s.push_str(&format!(" {}", rng.below(100_000))),
            _ => s.push_str(&prose(&mut rng, 20)),
        }
        if newlines && rng.chance(1, 8) {
            s.push_str(rng.pick(&["\n", "\n\n", " \n", "\r\n", ".\n/", "\n  \n"]));
        }
    }
    if newlines {
        s
    } else {
        s.replace(['\n', '\r'], " ")
    }
}

#[test]
fn large_inputs_match_huggingface_twice() {
    let inputs = [
        large_input(0x5eed_3001, true),
        large_input(0x5eed_3002, false),
        // One enormous pretoken, and 15/16-byte pretokens at the buffer end
        // (pretoken-cache key packing boundaries).
        format!("{} tail", "abcdefghij".repeat(7000)),
        format!("{} abcdefghijklmn", prose(&mut Rng::new(1), 30)),
        format!("{} abcdefghijklmno", prose(&mut Rng::new(2), 30)),
    ];
    let mut failures = Vec::new();
    for model in [QWEN3, GPT_OSS, KIMI, GEMMA4, MINIMAX, INKLING2] {
        let pair = shared_pair(model);
        for input in &inputs {
            let want = pair.hf_ids(input, false);
            // Cold, then warm: the second pass reads back cached pretokens.
            for pass in ["cold", "warm"] {
                let got = pair.ours.encode(input).unwrap();
                if got != want {
                    failures.push(format!(
                        "{pass}: {}",
                        describe_diff(model, input, &got, &want)
                    ));
                }
            }
        }
    }
    assert_no_failures("large inputs", &failures);
}

// ── Several tokenizers sharing one thread ───────────────────────────────────

/// The thread-local split/BPE caches are keyed by instance; alternating
/// tokenizers over the same inputs on one thread must not leak results.
#[test]
fn tokenizers_sharing_a_thread_match_huggingface() {
    let pairs = [
        shared_pair(QWEN3),
        shared_pair(GPT_OSS),
        shared_pair(GEMMA4),
        shared_pair(INKLING2),
    ];
    let prefix = prose(&mut Rng::new(3), 1200);
    let mut inputs = vec![
        "Hello world, this is a test.".to_string(),
        format!("{prefix} first tail"),
        format!("{prefix}  \n second tail"),
        large_input(0x5eed_4001, true),
    ];
    let mut rng = Rng::new(0x5eed_4002);
    inputs.extend((0..40).map(|_| {
        let k = 1 + rng.below(20);
        adversarial_text(&mut rng, k)
    }));
    let mut failures = Vec::new();
    for _round in 0..2 {
        for input in &inputs {
            for pair in &pairs {
                failures.extend(pair.check(input, false));
            }
        }
    }
    assert_no_failures("tokenizers sharing a thread", &failures);
}

// ── Opt-in prefix cache ─────────────────────────────────────────────────────

/// The prefix cache on a real vocabulary (o200k scanner path), where a reuse
/// cut at the wrong place changes merges. Covers divergence inside
/// whitespace and newline runs, `\r\n`, o200k's `[\r\n/]*` punctuation tail,
/// non-ASCII prefixes, LRU thrash at capacity 1, exact repeats,
/// `add_special_tokens`, > 64 KiB inputs and concurrent `encode_batch`.
#[test]
fn prefix_cache_matches_huggingface() {
    let pair = shared_pair(GPT_OSS);
    let mut rng = Rng::new(0x5eed_5001);
    let prefixes = [
        prose(&mut rng, 2500),
        format!("{}\n", "网友们说 données café — ".repeat(600)),
        format!("{}\n", "line with code();\r\n".repeat(700)),
        large_input(0x5eed_5002, true),
    ];
    let tails = [
        "",
        "x",
        "\n",
        "\nx",
        "   \n",
        "  \n  x",
        "\r\nnext",
        "!\n/usr/bin",
        ".\n/\n/y",
        "\n\n\nabc",
        "'s tail",
        " 中文",
        "\u{3000}x",
    ];
    let mut inputs = Vec::new();
    for p in &prefixes {
        for t in tails {
            inputs.push(format!("{p}{t}"));
        }
    }
    let mut failures = Vec::new();
    for capacity in [1, 4] {
        let mut cached = load_ours(GPT_OSS);
        cached.enable_input_cache(capacity);
        for round in 0..2 {
            for (i, input) in inputs.iter().enumerate() {
                let special = (i + round) % 3 == 0;
                match cached.encode_with_special_tokens(input, special) {
                    Ok(got) => failures.extend(
                        pair.diff(input, &got, special)
                            .map(|f| format!("capacity {capacity} round {round}: {f}")),
                    ),
                    Err(e) => failures.push(format!("capacity {capacity}: error {e}")),
                }
            }
        }
        let got = cached.encode_batch(&inputs, false).unwrap();
        for (input, ids) in inputs.iter().zip(&got) {
            failures.extend(
                pair.diff(input, ids, false)
                    .map(|f| format!("capacity {capacity} encode_batch: {f}")),
            );
        }
    }
    assert_no_failures("prefix cache", &failures);
}

/// `add_tokens` must invalidate cached encodings: a later input sharing a
/// cached prefix has to recognize the new token.
#[test]
fn prefix_cache_is_invalidated_by_add_tokens() {
    let mut ours = load_ours(GPT_OSS);
    let mut hf = load_hf(GPT_OSS);
    ours.enable_input_cache(4);
    let prefix = prose(&mut Rng::new(4), 3000);
    let input = format!("{prefix}\nzzqq tail");
    ours.encode(&input).unwrap();
    ours.encode(&input).unwrap();

    ours.add_tokens(&[NewToken::new("zzqq")]).unwrap();
    hf.add_tokens(&[tokenizers::AddedToken::from("zzqq", false)]);
    let want = hf.encode(input.as_str(), false).unwrap().get_ids().to_vec();
    assert_eq!(ours.encode(&input).unwrap(), want);
    assert_eq!(
        ours.encode(&format!("{prefix}\nzzqq other")).unwrap(),
        hf.encode(format!("{prefix}\nzzqq other"), false)
            .unwrap()
            .get_ids()
    );
}

// ── Gemma 4: metaspace + byte fallback ──────────────────────────────────────

fn gemma() -> &'static Pair {
    shared_pair(GEMMA4)
}

const GEMMA_EXTRA: &[&str] = &[
    // Chat template with spaces and newlines around the control tokens.
    "<bos><start_of_turn>user\nHello there<end_of_turn>\n<start_of_turn>model\n",
    "Hello <end_of_turn> world",
    " <start_of_turn> ",
    "text<end_of_turn>\n\n<start_of_turn>model\nsure",
    // Characters the vocab only covers through byte fallback.
    "𪛖",
    "𐍈 ꙮ \u{e0041}",
    "a𪛖b 𪛖𪛖 x",
    // The metaspace itself in the input.
    "\u{2581}already\u{2581}escaped",
    "   leading and trailing   ",
    // Chinese, cut between chars no token holds together (see `CharPairs`).
    CHINESE,
];

/// Chinese prose: long runs with no space, where vocab splitting cuts between
/// characters rather than bytes.
const CHINESE: &str = "自然语言处理是计算机科学领域与人工智能领域中的一个重要方向。\
    它研究能实现人与计算机之间用自然语言进行有效通信的各种理论和方法。\
    分词器把文本切分成模型可以理解的词元，例如“的件”应当编码为两个词元——\
    而不是一个跨越两个字的词元。2026年11月，我们测试了中文、日本語とカタカナ、한국어。";

/// Random runs of `tok`'s own CJK tokens (as text: decoded, so ByteLevel vocabs
/// count too), glued together so that a merge could straddle any boundary
/// between them.
fn cjk_token_runs(tok: &Tokenizer, rng: &mut Rng, count: usize) -> Vec<String> {
    let cjk: Vec<String> = (0..tok.vocab_size() as u32)
        .filter_map(|id| tok.decode(&[id], false).ok())
        .filter(|t| {
            t.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)) && !t.contains('\u{fffd}')
        })
        .collect();
    let cjk: Vec<&str> = cjk.iter().map(String::as_str).collect();
    (0..count)
        .map(|_| (0..1 + rng.below(40)).map(|_| rng.pick(&cjk)).collect())
        .collect()
}

/// Chinese, on every byte-level model too: prose, runs of the model's own CJK
/// tokens, punctuation-led runs (o200k's prefix), and capital runs after CJK
/// that cross the scanner's 64-char words.
#[test]
fn chinese_matches_huggingface() {
    let mut failures = Vec::new();
    for (i, model) in [QWEN3, GPT_OSS, KIMI, GEMMA4, INKLING2]
        .into_iter()
        .enumerate()
    {
        let pair = shared_pair(model);
        let mut rng = Rng::new(0x5eed_7000 + i as u64);
        let mut inputs = vec![CHINESE.to_string()];
        inputs.extend(cjk_token_runs(&pair.ours, &mut rng, 150));
        for p in ["，", "：", "“", "（", " ", "_"] {
            inputs.push(format!("我们{p}测试了中文{p}和日本語{p}"));
        }
        for lead in [0, 20, 50, 61, 62, 63] {
            for caps in [1, 2, 3, 30, 70] {
                for tail in ["", "abc", " x", "中", "!"] {
                    inputs.push(format!("{}中{}{tail}", "x".repeat(lead), "Q".repeat(caps)));
                }
            }
        }
        for input in &inputs {
            failures.extend(pair.check(input, false));
        }
    }
    assert_no_failures("Chinese vs HF", &failures);
}

/// A long CJK pretoken is cached from the second time a thread sees it
/// (`long_uncached`): Chinese text encoded four times — nothing cached, then
/// cached, then read back — must match HF on every pass, also when only part of
/// it repeats.
#[test]
fn repeated_chinese_matches_huggingface() {
    let mut failures = Vec::new();
    for (i, model) in [QWEN3, GPT_OSS, KIMI, INKLING2].into_iter().enumerate() {
        let pair = shared_pair(model);
        let mut rng = Rng::new(0x5eed_7100 + i as u64);
        let runs = cjk_token_runs(&pair.ours, &mut rng, 200).join("。");
        let inputs = [
            CHINESE.repeat(3),
            runs.clone(),
            format!("{}\n{}", CHINESE.chars().take(40).collect::<String>(), runs),
        ];
        for input in &inputs {
            let want = pair.hf_ids(input, false);
            for pass in 0..4 {
                let got = pair.ours.encode(input).unwrap();
                if got != want {
                    failures.push(format!(
                        "pass {pass}: {}",
                        describe_diff(pair.name, input, &got, &want)
                    ));
                }
            }
        }
    }
    assert_no_failures("repeated Chinese vs HF", &failures);
}

#[test]
fn gemma4_matches_huggingface() {
    let pair = gemma();
    let mut failures = Vec::new();
    let runs = cjk_token_runs(&pair.ours, &mut Rng::new(0x5eed_6003), 200);
    let inputs = crate::tests::CORPUS.iter().chain(GEMMA_EXTRA).copied();
    for input in inputs.chain(runs.iter().map(String::as_str)) {
        for special in [false, true] {
            failures.extend(pair.check(input, special));
        }
        let hf_ids = pair.hf_ids(input, false);
        let (want, got) = (
            pair.hf.decode(&hf_ids, false).unwrap(),
            pair.ours.decode(&hf_ids, false),
        );
        if got.as_deref().ok() != Some(want.as_str()) {
            failures.push(format!("decode {input:?}: ours {got:?} hf {want:?}"));
        }
    }
    assert_eq!(
        pair.ours.vocab_size(),
        pair.hf.get_vocab_size(true),
        "vocab_size"
    );
    assert_no_failures("Gemma 4 vs HF", &failures);
}

/// Gemma 4 has no newline tokens, so its splits are whole inputs: a long one
/// is cached a line at a time, on the calling thread up to the pool's input
/// size and in a cache the pool's threads share past it, from the second time
/// a line is seen. Every pass must match HF: the first (nothing cached), the
/// second (cached) and the later ones (read back), with and without line
/// breaks (a line past `LINE_CHUNK_BYTES` is cut where the text is), and for
/// inputs that share their first lines and then differ.
#[test]
fn gemma4_repeated_long_inputs_match_huggingface() {
    let pair = gemma();
    let prefix = |s: &str, len: usize| {
        let mut end = len.min(s.len());
        while !s.is_char_boundary(end) {
            end += 1;
        }
        s[..end].to_string()
    };
    let mut inputs = Vec::new();
    for newlines in [true, false] {
        let base = large_input(0x5eed_6101 + newlines as u64, newlines);
        for len in [6 << 10, 40 << 10, 100 << 10, 200 << 10] {
            inputs.push(prefix(&base, len));
        }
    }
    for len in [40 << 10, 100 << 10] {
        let shared = prefix(&inputs[3], len / 2);
        inputs.push(format!(
            "{shared}\nA different ending, then {}",
            prefix(&inputs[0], len / 2)
        ));
    }
    let mut failures = Vec::new();
    for input in &inputs {
        let want = pair.hf_ids(input, false);
        for pass in 0..4 {
            let got = pair.ours.encode(input).unwrap();
            if got != want {
                failures.push(format!(
                    "pass {pass}: {}",
                    describe_diff(GEMMA4, input, &got, &want)
                ));
            }
        }
    }
    assert_no_failures("gemma4 repeated long inputs", &failures);
}

/// Vocab-aware bigram splitting claims to be output-preserving; turning it
/// off must not change a single id.
#[test]
fn gemma4_bigram_splitting_is_output_preserving() {
    let with = &gemma().ours;
    let mut without = load_ours(GEMMA4);
    assert!(
        with.needs_vocab_splitting,
        "Gemma 4 should use bigram splitting"
    );
    assert!(
        with.model().char_pairs().is_some(),
        "Gemma 4 should also cut between chars"
    );
    without.needs_vocab_splitting = false;
    let mut rng = Rng::new(0x5eed_6001);
    let mut inputs: Vec<String> = crate::tests::CORPUS.iter().map(|s| s.to_string()).collect();
    inputs.extend((0..500).map(|_| {
        let k = 1 + rng.below(30);
        adversarial_text(&mut rng, k)
    }));
    inputs.push(CHINESE.to_string());
    inputs.extend(cjk_token_runs(with, &mut rng, 500));
    inputs.push(large_input(0x5eed_6002, true));
    let failures: Vec<String> = inputs
        .iter()
        .filter_map(|input| {
            let (a, b) = (with.encode(input).unwrap(), without.encode(input).unwrap());
            (a != b).then(|| describe_diff("gemma4 split vs unsplit", input, &a, &b))
        })
        .collect();
    assert_no_failures("bigram splitting", &failures);
}

/// Streaming a character that the vocab only encodes as several byte-fallback
/// tokens must reassemble it — no U+FFFD chunk, and the full text back.
#[test]
fn gemma4_decode_stream_reassembles_byte_fallback_chars() {
    let tok = &gemma().ours;
    for text in ["𪛖", "x 𪛖 y", "𐍈ꙮ\u{e0041}", "Hello 𪛖 world 😀 done"] {
        let ids = tok.encode(text).unwrap();
        let mut stream = DecodeStream::new(Vec::new(), false);
        let mut out = String::new();
        for id in ids {
            if let Some(chunk) = stream.step(tok, vec![id]).unwrap() {
                assert!(!chunk.contains('\u{fffd}'), "{text:?}: chunk {chunk:?}");
                out.push_str(&chunk);
            }
        }
        assert_eq!(out, text);
    }
}

// ── Segment cache ───────────────────────────────────────────────────────────

/// Each model's chat-template control tokens, as the templates emit them.
const CHAT_SPECIALS: &[(&str, &[&str])] = &[
    (
        QWEN3,
        &["<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>"],
    ),
    (
        GPT_OSS,
        &["<|start|>", "<|end|>", "<|message|>", "<|channel|>"],
    ),
    (
        KIMI,
        &[
            "<|im_user|>",
            "<|im_middle|>",
            "<|im_end|>",
            "<|im_assistant|>",
        ],
    ),
    (MINIMAX, &["]~b]", "[e~[", "]~!b[", "<think>"]),
    (
        INKLING2,
        &[
            "<|message_user|>",
            "<|message_model|>",
            "<|content_text|>",
            "<|end_message|>",
        ],
    ),
];

fn segment_cache_failures(pair: &Pair, budget: usize, seed: u64) -> Vec<String> {
    let specials = CHAT_SPECIALS
        .iter()
        .find(|(name, _)| *name == pair.name)
        .map(|(_, s)| *s)
        .unwrap();
    for s in specials {
        assert!(
            pair.ours.token_to_id(s).is_some(),
            "{}: {s} is not a token",
            pair.name
        );
    }
    let mut failures = Vec::new();
    let mut cached = load_ours(pair.name);
    cached.enable_segment_cache(budget);
    let what = |s: &str| format!("{}: budget {budget} {s}", pair.name);

    // One session, request by request, specials sometimes added by the
    // post-processor too.
    let requests = chat_requests(seed, specials, 40);
    for (i, request) in requests.iter().enumerate() {
        let special = i % 3 == 0;
        match cached.encode_with_special_tokens(request, special) {
            Ok(got) => failures.extend(pair.diff(request, &got, special).map(|f| what(&f))),
            Err(e) => failures.push(what(&format!("error {e}"))),
        }
    }
    // Special tokens split: the same text, different segment boundaries.
    let split_special_hf = load_hf_split_special(pair.name);
    for request in &requests[..5] {
        let got = cached
            .encode_with_policy(request, false, crate::AddedTokenPolicy::SkipSpecial)
            .unwrap();
        let want = split_special_hf
            .encode(request.as_str(), false)
            .unwrap()
            .get_ids()
            .to_vec();
        if got != want {
            failures.push(what(&describe_diff(pair.name, request, &got, &want)));
        }
    }
    // Several sessions at once, sharing the cache.
    let streams: Vec<Vec<String>> = (1..=4)
        .map(|s| chat_requests(seed + s, specials, 25))
        .collect();
    let cached = &cached;
    let found: Vec<Vec<String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = streams
            .iter()
            .map(|stream| {
                scope.spawn(move || {
                    let mut f = Vec::new();
                    for request in stream {
                        let got = cached.encode(request).unwrap();
                        f.extend(pair.diff(request, &got, false));
                    }
                    f
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    failures.extend(found.into_iter().flatten().map(|f| what(&f)));
    // And as a batch.
    let all: Vec<&String> = streams.iter().flatten().collect();
    for (request, got) in all.iter().zip(cached.encode_batch(&all, false).unwrap()) {
        failures.extend(
            pair.diff(request, &got, false)
                .map(|f| what(&format!("batch: {f}"))),
        );
    }
    let stats = cached.segment_cache_stats().unwrap();
    assert!(
        stats.entries > 0 && stats.hits > stats.misses,
        "{}: {stats:?}",
        pair.name
    );
    assert!(stats.bytes <= budget, "{}: {stats:?}", pair.name);
    failures
}

/// HF's tokenizer for `name` encoding special tokens as text (its
/// `encode_special_tokens` flag), which is what `split_special_tokens=True`
/// means in `transformers`.
fn load_hf_split_special(name: &str) -> tokenizers::Tokenizer {
    let mut hf = load_hf(name);
    hf.set_encode_special_tokens(true);
    hf
}

/// Multi-turn chat streams with history rewrites through the segment cache
/// (roomy, and small enough to evict throughout), request by request, with
/// special tokens split, from several threads and as a batch, on every
/// scanner family and on MiniMax's regex path.
#[test]
fn segment_cache_matches_huggingface() {
    let mut failures = Vec::new();
    for (i, (name, _)) in CHAT_SPECIALS.iter().enumerate() {
        let pair = shared_pair(name);
        for budget in [256 << 20, 512 << 10] {
            failures.extend(segment_cache_failures(pair, budget, 0x5eed_7000 + i as u64));
        }
    }
    assert_no_failures("segment cache", &failures);
}

/// Added tokens that strip surrounding whitespace (`lstrip` / `rstrip`), with
/// and without `single_word`: the segment between two matches is what is left
/// after the stripping, so it must be cached as that.
#[test]
fn segment_cache_with_stripping_tokens_matches_huggingface() {
    let mut ours = load_ours(QWEN3);
    let mut hf = load_hf(QWEN3);
    ours.enable_segment_cache(1 << 20);
    let strip = NewToken {
        content: "<|strip|>".into(),
        single_word: false,
        lstrip: true,
        rstrip: true,
        normalized: false,
        special: true,
    };
    let word = NewToken {
        content: "zzword".into(),
        single_word: true,
        lstrip: false,
        rstrip: false,
        normalized: false,
        special: false,
    };
    ours.add_tokens(&[strip, word]).unwrap();
    hf.add_tokens(&[
        tokenizers::AddedToken::from("<|strip|>", true)
            .lstrip(true)
            .rstrip(true),
        tokenizers::AddedToken::from("zzword", false).single_word(true),
    ]);
    let mut rng = Rng::new(9);
    let mut failures = Vec::new();
    let mut history = String::new();
    for i in 0..40 {
        let words = 10 + rng.below(60);
        let body = prose(&mut rng, words);
        let ws = rng.pick(WHITESPACE);
        history.push_str(&match i % 4 {
            0 => format!("{ws}<|strip|>{ws}{body}{ws}<|strip|>"),
            1 => format!("<|im_start|>{body} zzword {body}zzword<|im_end|>"),
            2 => format!("{body}<|strip|>\n\n{body}"),
            _ => format!("<|im_start|>user\n{body}<|im_end|>\n"),
        });
        let got = ours.encode(&history).unwrap();
        let want = hf
            .encode(history.as_str(), false)
            .unwrap()
            .get_ids()
            .to_vec();
        if got != want {
            failures.push(describe_diff(QWEN3, &history, &got, &want));
        }
    }
    assert_no_failures("segment cache with stripping tokens", &failures);
}

/// Gemma 4's pipeline (a normalizer that is not the identity, metaspace,
/// byte fallback and bigram splitting) through the segment cache: the one
/// model here whose segments go through the general pipeline, not a scanner.
#[test]
fn gemma4_segment_cache_matches_huggingface() {
    let pair = gemma();
    let specials = ["<|turn>", "<turn|>", "<|tool_call>", "<bos>"];
    let mut cached = load_ours(GEMMA4);
    cached.enable_segment_cache(1 << 20);
    let mut failures = Vec::new();
    for (i, request) in chat_requests(0x6e44, &specials, 40).iter().enumerate() {
        let special = i % 2 == 0;
        let got = cached.encode_with_special_tokens(request, special).unwrap();
        failures.extend(pair.diff(request, &got, special));
    }
    assert_no_failures("gemma4 segment cache", &failures);
}
