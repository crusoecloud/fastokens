pub(crate) mod byte_level;
mod digits;
mod metaspace;
pub(crate) mod scan;
pub(crate) mod scan_simd;
mod split;
pub(crate) mod unicode_class;

use crate::{
    json_structs::{PreTokenizerConfig, PreTokenizerKind},
    pre_tokenized::PreTokenizedString,
};

pub use self::{
    byte_level::ByteLevel,
    digits::Digits,
    metaspace::{Metaspace, PrependScheme},
    split::{Pcre2Limits, Split, SplitBehavior, SplitConfig},
};

pub(crate) use self::byte_level::BYTE_TO_CHAR;

/// Errors from constructing or running a pre-tokenizer.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A JSON value could not be deserialized into the expected type (e.g. an
    /// unrecognized pattern format or behavior string).
    #[error("invalid config value: {0}")]
    Json(#[from] serde_json::Error),

    /// The regex pattern failed to compile or exceeded backtracking limits at
    /// runtime.
    #[error("regex error: {0}")]
    Regex(#[from] fancy_regex::Error),

    /// The pre-tokenizer type is not yet implemented.
    #[error("unsupported pre-tokenizer type: {0}")]
    Unsupported(String),
}

/// A compiled pre-tokenizer ready for use.
#[derive(Clone, Debug)]
pub enum PreTokenizer {
    ByteLevel(ByteLevel),
    Split(Split),
    Digits(Digits),
    Metaspace(Metaspace),
    Sequence(Vec<PreTokenizer>),
}

impl PreTokenizer {
    /// Build a pre-tokenizer from its JSON configuration.
    pub fn from_config(config: PreTokenizerConfig) -> Result<Self, Error> {
        Self::from_config_with_limits(config, Pcre2Limits::default())
    }

    pub fn from_config_with_limits(
        config: PreTokenizerConfig,
        limits: Pcre2Limits,
    ) -> Result<Self, Error> {
        match config {
            PreTokenizerConfig::ByteLevel(bl) => Ok(Self::ByteLevel(bl)),
            PreTokenizerConfig::Split(s) => Ok(Self::Split(Split::from_split_config_with_limits(
                s, limits,
            )?)),
            PreTokenizerConfig::Digits { individual_digits } => {
                Ok(Self::Digits(Digits::new(individual_digits)))
            }
            PreTokenizerConfig::Metaspace {
                replacement,
                prepend_scheme,
                add_prefix_space,
                split,
            } => Ok(Self::Metaspace(Metaspace::from_config(
                replacement,
                prepend_scheme,
                add_prefix_space,
                split,
            )?)),
            PreTokenizerConfig::Sequence { pretokenizers } => {
                let steps = pretokenizers
                    .into_iter()
                    .map(|config| Self::from_config_with_limits(config, limits))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Self::Sequence(steps))
            }
            PreTokenizerConfig::Other(v) => {
                let typ = v.get("type").and_then(|t| t.as_str()).unwrap_or("unknown");
                Err(Error::Unsupported(typ.to_string()))
            }
            other => {
                let kind = PreTokenizerKind::from(&other);
                Err(Error::Unsupported(kind.to_string()))
            }
        }
    }

    /// Refine the splits of `pts` in place.
    pub fn pre_tokenize(&self, pts: &mut PreTokenizedString) -> Result<(), Error> {
        match self {
            Self::ByteLevel(bl) => bl.pre_tokenize(pts),
            Self::Split(s) => s.pre_tokenize(pts),
            Self::Digits(d) => d.pre_tokenize(pts),
            Self::Metaspace(m) => {
                m.pre_tokenize(pts);
                Ok(())
            }
            Self::Sequence(steps) => {
                for step in steps {
                    step.pre_tokenize(pts)?;
                }
                Ok(())
            }
        }
    }

    /// Whether the result for a text split depends on where the split is in the
    /// input, and not only on its text.
    pub(crate) fn depends_on_position(&self) -> bool {
        match self {
            Self::Metaspace(m) => m.prepend_scheme() == PrependScheme::First,
            Self::ByteLevel(_) | Self::Split(_) | Self::Digits(_) => false,
            Self::Sequence(steps) => steps.iter().any(Self::depends_on_position),
        }
    }
}
