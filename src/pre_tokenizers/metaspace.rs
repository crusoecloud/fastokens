//! HuggingFace's `Metaspace` pre-tokenizer: writes spaces as a visible
//! character, `▁` in SentencePiece-style tokenizers (Mistral, Mixtral).
//!
//! It replaces every space, puts the replacement before text that does not
//! start with it as `prepend_scheme` says, and with `split`, cuts before each
//! one (`"a b"` → `▁a`, `▁b`).

use serde::Deserialize;

use super::Error;
use crate::pre_tokenized::{PreTokenizedString, Split as PtSplit};

/// Which text gets the replacement character in front.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrependScheme {
    /// Only text at the start of the input, not after an added token.
    First,
    Never,
    /// All text between added tokens.
    Always,
}

/// A compiled `Metaspace` pre-tokenizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Metaspace {
    replacement: char,
    prepend_scheme: PrependScheme,
    split: bool,
}

impl Metaspace {
    pub fn new(replacement: char, prepend_scheme: PrependScheme, split: bool) -> Self {
        Self {
            replacement,
            prepend_scheme,
            split,
        }
    }

    /// Build from the fields of `tokenizer.json`, with HF's defaults. As in HF,
    /// the older `add_prefix_space: false` is only valid next to `never`.
    pub fn from_config(
        replacement: char,
        prepend_scheme: Option<String>,
        add_prefix_space: Option<bool>,
        split: Option<bool>,
    ) -> Result<Self, Error> {
        let prepend_scheme = match prepend_scheme {
            Some(scheme) => serde_json::from_value(scheme.into())?,
            None => PrependScheme::Always,
        };
        if add_prefix_space == Some(false) && prepend_scheme != PrependScheme::Never {
            return Err(Error::Json(serde::de::Error::custom(
                "add_prefix_space does not match declared prepend_scheme",
            )));
        }
        Ok(Self::new(
            replacement,
            prepend_scheme,
            split.unwrap_or(true),
        ))
    }

    pub fn prepend_scheme(&self) -> PrependScheme {
        self.prepend_scheme
    }

    /// Rewrite the text splits of `pts`. Added-token splits pass through.
    pub fn pre_tokenize(&self, pts: &mut PreTokenizedString) {
        let mut utf8 = [0; 4];
        let meta: &str = self.replacement.encode_utf8(&mut utf8);
        let spaces = memchr::memchr_iter(b' ', pts.buffer().as_bytes()).count();
        let mut buffer = String::with_capacity(
            pts.buffer().len() + spaces * (meta.len() - 1) + pts.splits().len() * meta.len(),
        );
        let mut splits = Vec::with_capacity(pts.splits().len());
        for (i, split) in pts.splits().iter().enumerate() {
            let mut start = buffer.len();
            if split.token_id.is_some() {
                splits.push(PtSplit {
                    range: start..start,
                    token_id: split.token_id,
                });
                continue;
            }
            let text = pts.split_text(split);
            if text.is_empty() {
                continue;
            }
            let prepend = match self.prepend_scheme {
                // An added token is a split too. An earlier step can drop the
                // start of the input, which leaves its first split further on.
                PrependScheme::First => i == 0 && split.range.start == 0,
                PrependScheme::Never => false,
                PrependScheme::Always => true,
            };
            if prepend && !text.starts_with([' ', self.replacement]) {
                buffer.push_str(meta);
            }
            let mut copied = 0;
            for space in memchr::memchr_iter(b' ', text.as_bytes()) {
                buffer.push_str(&text[copied..space]);
                buffer.push_str(meta);
                copied = space + 1;
            }
            buffer.push_str(&text[copied..]);
            if self.split {
                let base = start;
                for (at, _) in buffer[base..].match_indices(self.replacement) {
                    if base + at > start {
                        splits.push(PtSplit {
                            range: start..base + at,
                            token_id: None,
                        });
                        start = base + at;
                    }
                }
            }
            splits.push(PtSplit {
                range: start..buffer.len(),
                token_id: None,
            });
        }
        pts.set_buffer(buffer, splits);
    }
}
