pub mod bpe;

use self::bpe::Bpe;
use crate::json_structs::{ModelConfig, ModelKind};

pub(crate) type Result<T> = std::result::Result<T, String>;

/// A constructed tokenization model ready for encoding.
#[derive(Debug)]
pub enum Model {
    Bpe(Bpe),
}

impl Model {
    /// Build a model from its JSON configuration.
    ///
    /// Takes the config by value to avoid cloning large structures like the BPE
    /// automaton.
    pub fn from_config(config: ModelConfig) -> Result<Self> {
        match config {
            ModelConfig::Bpe(bpe) => Ok(Self::Bpe(*bpe)),
            // Legacy files (GPT-2's among them) omit the model `type`; HuggingFace
            // `tokenizers` then infers it from the fields, BPE first.
            ModelConfig::Other(v)
                if v.get("type").is_none()
                    && v.get("vocab").is_some()
                    && v.get("merges").is_some() =>
            {
                let bpe: Bpe = serde_json::from_value(v).map_err(|e| format!("BPE model: {e}"))?;
                Ok(Self::Bpe(bpe))
            }
            other => {
                let kind = ModelKind::from(&other);
                Err(format!("unsupported model type: {kind}"))
            }
        }
    }

    /// See [`bpe::Bpe::build_shared_tables`].
    pub(crate) fn build_shared_tables(&self) {
        match self {
            Self::Bpe(bpe) => bpe.build_shared_tables(),
        }
    }

    /// Tokenize a pre-tokenized piece of text into token IDs.
    pub fn tokenize(&self, input: &str) -> Result<Vec<u32>> {
        match self {
            Self::Bpe(bpe) => bpe.tokenize(input),
        }
    }

    /// Tokenize directly into an existing buffer, avoiding intermediate
    /// allocation on cache hits.
    #[inline(always)]
    pub fn tokenize_into(&self, input: &str, out: &mut Vec<u32>) -> Result<()> {
        match self {
            Self::Bpe(bpe) => bpe.tokenize_into(input, out),
        }
    }

    /// Append `input`'s ids from this thread's word cache, if there; see
    /// [`bpe::Bpe::cached_into`].
    #[inline(always)]
    pub(crate) fn cached_into(
        &self,
        input: &str,
        out: &mut Vec<u32>,
    ) -> std::result::Result<(), bool> {
        match self {
            Self::Bpe(bpe) => bpe.cached_into(input, out),
        }
    }

    /// Append `input`'s ids from the cache the pool's threads share; see
    /// [`bpe::Bpe::shared_cached_into`].
    #[inline(always)]
    pub(crate) fn shared_cached_into(
        &self,
        input: &str,
        out: &mut Vec<u32>,
    ) -> std::result::Result<(), bool> {
        match self {
            Self::Bpe(bpe) => bpe.shared_cached_into(input, out),
        }
    }

    /// Cache `ids` as `input`'s for [`Self::shared_cached_into`].
    #[inline(always)]
    pub(crate) fn insert_shared(&self, input: &str, ids: &[u32]) {
        match self {
            Self::Bpe(bpe) => bpe.insert_shared(input, ids),
        }
    }

    /// Cache `ids` as `input`'s; see [`bpe::Bpe::insert_cached`].
    #[inline(always)]
    pub(crate) fn insert_cached(&self, input: &str, ids: &[u32]) {
        match self {
            Self::Bpe(bpe) => bpe.insert_cached(input, ids),
        }
    }

    /// Fused tokenize: `input` is raw (pre-ByteLevel) text. On cache hit,
    /// ByteLevel encoding is skipped entirely. On cache miss, ByteLevel
    /// encoding is done inline before running the BPE forward DP.
    #[inline(always)]
    pub fn tokenize_into_fused(&self, input: &str, out: &mut Vec<u32>) -> Result<()> {
        match self {
            Self::Bpe(bpe) => bpe.tokenize_into_fused(input, out),
        }
    }

    /// Batch fused tokenize: processes an entire chunk of splits within a
    /// single thread-local cache access, avoiding per-split TLS overhead.
    #[inline(always)]
    pub fn tokenize_batch_fused(
        &self,
        buffer: &str,
        splits: &[crate::pre_tokenized::Split],
        out: &mut Vec<u32>,
    ) -> Result<()> {
        match self {
            Self::Bpe(bpe) => bpe.tokenize_batch_fused(buffer, splits, out),
        }
    }

    #[doc(hidden)]
    #[doc(hidden)]
    pub fn __check_atoms(&self, words: &[&str]) -> (usize, usize, Option<String>) {
        match self {
            Self::Bpe(bpe) => bpe.__check_atoms(words),
        }
    }

    pub fn __bench_merge_words(&self, words: &[&str], reps: usize) -> usize {
        match self {
            Self::Bpe(bpe) => bpe.__bench_merge_words(words, reps),
        }
    }

    /// Fused scan+BPE of one segment (see [`bpe::Bpe::tokenize_scanned_segment`]).
    #[inline(always)]
    pub fn tokenize_scanned_segment(
        &self,
        kind: crate::pre_tokenizers::scan::ScanKind,
        seg: &str,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        match self {
            Self::Bpe(bpe) => bpe.tokenize_scanned_segment(kind, seg, out),
        }
    }

    /// Fused scan+BPE of one segment, recording prefix-cache reuse boundaries
    /// (see [`bpe::Bpe::tokenize_scanned_segment_rec`]).
    #[inline(always)]
    pub fn tokenize_scanned_segment_rec(
        &self,
        kind: crate::pre_tokenizers::scan::ScanKind,
        seg: &str,
        out: &mut Vec<u32>,
        bounds: &mut Vec<(u32, u32)>,
    ) -> Result<()> {
        match self {
            Self::Bpe(bpe) => bpe.tokenize_scanned_segment_rec(kind, seg, out, bounds),
        }
    }

    /// Look up the string representation of a token ID.
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        match self {
            Self::Bpe(bpe) => bpe.id_to_token(id),
        }
    }

    /// Look up the token ID for a string.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::Bpe(bpe) => bpe.token_to_id(token),
        }
    }

    /// Return the vocabulary size (number of model tokens).
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Bpe(bpe) => bpe.vocab_size(),
        }
    }

    /// Whether the fused ByteLevel paths can encode for this model (they don't
    /// support word affixes or dropout).
    pub fn supports_fused_byte_level(&self) -> bool {
        match self {
            Self::Bpe(bpe) => bpe.supports_fused_byte_level(),
        }
    }

    /// Whether BPE dropout is set, so that encoding is random by design.
    pub(crate) fn has_dropout(&self) -> bool {
        match self {
            Self::Bpe(bpe) => bpe.has_dropout(),
        }
    }

    /// Access the bigram bridge table for vocab-aware splitting, or `None` when
    /// splitting at unbridgeable byte pairs would change the output.
    pub fn bigram_bridge_table(&self) -> Option<&bpe::BigramBridgeTable> {
        match self {
            Self::Bpe(bpe) => bpe.splittable_bigram_bridge_table(),
        }
    }

    /// The char-pair table for vocab-aware splitting between non-ASCII chars, or
    /// `None` when splitting there would change the output.
    pub fn char_pairs(&self) -> Option<&bpe::CharPairs> {
        match self {
            Self::Bpe(bpe) => bpe.splittable_char_pairs(),
        }
    }
}
