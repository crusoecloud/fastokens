use std::borrow::Cow;

use fancy_regex::{NoExpand, Regex};
use serde::de::Error as _;
use serde_json::Value;

use super::Error;

#[derive(Clone, Debug)]
enum Pattern {
    /// The literal and its searcher, built once. Boxed: a searcher is large on
    /// x86_64, and `Replace` is a `Normalizer` (and `Decoder`) variant.
    Literal(String, Box<memchr::memmem::Finder<'static>>),
    Regex(Regex),
}

impl Pattern {
    fn from_json(value: Value) -> Result<Self, Error> {
        if let Some(s) = value.as_str() {
            return Ok(Self::literal(s));
        }

        let obj = value.as_object().ok_or_else(|| {
            serde_json::Error::custom("Replace.pattern must be a string or an object")
        })?;

        if let Some(literal) = obj.get("String").and_then(Value::as_str) {
            return Ok(Self::literal(literal));
        }

        if let Some(regex) = obj.get("Regex").and_then(Value::as_str) {
            return Ok(Self::Regex(Regex::new(regex)?));
        }

        Err(serde_json::Error::custom("Replace.pattern object must contain String or Regex").into())
    }

    fn literal(s: &str) -> Self {
        Self::Literal(
            s.to_string(),
            Box::new(memchr::memmem::Finder::new(s.as_bytes()).into_owned()),
        )
    }
}

/// Replace normalizer.
///
/// Replaces each occurrence of a literal string or regex pattern with
/// `content`.
#[derive(Clone, Debug)]
pub struct Replace {
    pattern: Pattern,
    content: String,
}

impl Replace {
    pub fn from_config(pattern: Value, content: String) -> Result<Self, Error> {
        Ok(Self {
            pattern: Pattern::from_json(pattern)?,
            content,
        })
    }

    pub fn normalize<'a>(&self, input: &'a str) -> Cow<'a, str> {
        match &self.pattern {
            Pattern::Literal(needle, finder) => {
                replace_literal(input, needle, finder, &self.content)
            }
            Pattern::Regex(re) => re.replace_all(input, NoExpand(&self.content)),
        }
    }
}

fn replace_literal<'a>(
    input: &'a str,
    needle: &str,
    finder: &memchr::memmem::Finder<'_>,
    replacement: &str,
) -> Cow<'a, str> {
    if needle.is_empty() {
        let mut output = String::new();
        output.push_str(replacement);
        for ch in input.chars() {
            output.push(ch);
            output.push_str(replacement);
        }
        return Cow::Owned(output);
    }

    // A long input with a one-char needle (Gemma's and Llama's " " → "▁") is
    // replaced in chunks on the pool: such a match never straddles a char
    // boundary, so chunks cut at char boundaries are replaced independently.
    let threads = crate::fanout::threads();
    if input.len() >= PARALLEL_MIN && threads > 1 && needle.chars().nth(1).is_none() {
        let chunks = (input.len() / CHUNK_BYTES).min(threads * 4);
        let mut bounds = Vec::with_capacity(chunks + 1);
        bounds.push(0);
        for k in 1..chunks {
            let mut at = k * input.len() / chunks;
            while !input.is_char_boundary(at) {
                at += 1;
            }
            bounds.push(at);
        }
        bounds.push(input.len());
        let parts = crate::fanout::map(chunks, |k| {
            replace_literal_in(
                &input[bounds[k]..bounds[k + 1]],
                needle,
                finder,
                replacement,
            )
        });
        if parts.iter().all(|p| matches!(p, Cow::Borrowed(_))) {
            return Cow::Borrowed(input);
        }
        let mut output = String::with_capacity(parts.iter().map(|p| p.len()).sum());
        for part in &parts {
            output.push_str(part);
        }
        return Cow::Owned(output);
    }
    replace_literal_in(input, needle, finder, replacement)
}

/// An input of at least this many bytes is replaced in chunks on the pool.
const PARALLEL_MIN: usize = 128 * 1024;
/// About how many bytes each chunk replaced on the pool holds.
const CHUNK_BYTES: usize = 64 * 1024;

/// [`replace_literal`] on one thread, for a non-empty `needle`.
fn replace_literal_in<'a>(
    input: &'a str,
    needle: &str,
    finder: &memchr::memmem::Finder<'_>,
    replacement: &str,
) -> Cow<'a, str> {
    if let &[byte] = needle.as_bytes()
        && (1..=4).contains(&replacement.len())
    {
        return replace_byte(input, byte, replacement);
    }

    // One searcher for all of it: `str::find` builds a new one per call, which
    // dominated on inputs with a match every few bytes (Gemma's " " → "▁").
    // A match of a UTF-8 needle in UTF-8 text starts and ends on char boundaries.
    let mut matches = finder.find_iter(input.as_bytes()).peekable();
    if matches.peek().is_none() {
        return Cow::Borrowed(input);
    }

    let grow = replacement.len().saturating_sub(needle.len());
    let mut output = String::with_capacity(input.len() + input.len() / 4 * grow);
    let mut last = 0;
    for at in matches {
        output.push_str(&input[last..at]);
        output.push_str(replacement);
        last = at + needle.len();
    }
    output.push_str(&input[last..]);
    Cow::Owned(output)
}

/// [`replace_literal_in`] for a one-byte (ASCII) needle and a replacement of
/// one to four bytes (Gemma's and Llama's " " → "▁"), in one branch-free pass:
/// a match every few bytes made a search and two copies per match the cost.
fn replace_byte<'a>(input: &'a str, needle: u8, replacement: &str) -> Cow<'a, str> {
    let src = input.as_bytes();
    let count = src.iter().filter(|&&b| b == needle).count();
    if count == 0 {
        return Cow::Borrowed(input);
    }
    let r = replacement.as_bytes();
    let mut word = [0u8; 4];
    word[..r.len()].copy_from_slice(r);
    let len = src.len() + count * (r.len() - 1);
    // Each byte is written as a whole four-byte word, the next one overwriting
    // what it did not keep: room for the last word's three spare bytes.
    let mut out: Vec<u8> = Vec::with_capacity(len + 3);
    let dst = out.as_mut_ptr();
    let mut at = 0;
    let put = |at: &mut usize, b: u8| {
        let hit = b == needle;
        let mut w = word;
        w[0] = if hit { word[0] } else { b };
        // SAFETY: `at` is at most `len - 1` before a byte's write (it ends at
        // `len`), so every word lies within the `len + 3` bytes reserved.
        unsafe { dst.add(*at).cast::<[u8; 4]>().write_unaligned(w) };
        *at += if hit { r.len() } else { 1 };
    };
    // Eight bytes at a time where none matches (most of a text that has few,
    // like Chinese), byte by byte where some do.
    let ones = u64::from_ne_bytes([1; 8]);
    let splat = ones * needle as u64;
    let (chunks, rest) = src.as_chunks::<8>();
    for chunk in chunks {
        let v = u64::from_ne_bytes(*chunk);
        let x = v ^ splat;
        if (x.wrapping_sub(ones) & !x & (ones << 7)) == 0 {
            // SAFETY: no match among these eight bytes: they take the next
            // eight output bytes, all within the `len` being written.
            unsafe { dst.add(at).cast::<u64>().write_unaligned(v) };
            at += 8;
        } else {
            for &b in chunk {
                put(&mut at, b);
            }
        }
    }
    for &b in rest {
        put(&mut at, b);
    }
    debug_assert_eq!(at, len);
    // SAFETY: the first `len` bytes are written: `input` with each `needle`
    // byte, which is ASCII and so a whole char, replaced by `replacement`.
    unsafe {
        out.set_len(len);
        Cow::Owned(String::from_utf8_unchecked(out))
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use serde_json::json;

    use super::*;

    /// The one-byte path against `str::replace`: dense, sparse and no matches,
    /// every replacement length, matches at and across the 8-byte chunk edges,
    /// and multi-byte text around them.
    #[test]
    fn one_byte_needle_matches_str_replace() {
        let mut texts: Vec<String> = [
            "",
            " ",
            "a",
            "a b",
            "   ",
            "        ",
            "abcdefgh",
            "abcdefg h",
            " abcdefgh ",
            "日本語 テキスト と 中文",
            "\u{2581} already  escaped\u{2581}",
            "    indented\n        code\n",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let mut x = 0x9E37_79B9u32;
        for len in 0..40 {
            for density in [2, 5, 13] {
                let mut s = String::new();
                for _ in 0..len {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    s.push(match x % density {
                        0 => ' ',
                        1 => 'é',
                        _ => (b'a' + (x % 26) as u8) as char,
                    });
                }
                texts.push(s);
            }
        }
        for repl in ["\u{2581}", "x", "ab", "€", "𝄞"] {
            let r = Replace::from_config(json!({"String": " "}), repl.to_string()).unwrap();
            for text in &texts {
                let got = r.normalize(text);
                assert_eq!(got, text.replace(' ', repl), "{text:?} -> {repl:?}");
                assert_eq!(matches!(got, Cow::Borrowed(_)), !text.contains(' '));
            }
        }
    }

    #[test]
    fn literal_replace() {
        let repl = Replace::from_config(json!({"String": " "}), "▁".to_string()).unwrap();
        assert_eq!(repl.normalize("a b c"), "a▁b▁c");
    }

    #[test]
    fn literal_no_change_borrowed() {
        let repl = Replace::from_config(json!({"String": "x"}), "y".to_string()).unwrap();
        let out = repl.normalize("abc");
        assert_eq!(out, "abc");
        assert!(matches!(out, Cow::Borrowed(_)));
    }

    #[test]
    fn regex_replace() {
        let repl = Replace::from_config(json!({"Regex": "\\s+"}), " ".to_string()).unwrap();
        assert_eq!(repl.normalize("hello   world"), "hello world");
    }

    #[test]
    fn accepts_plain_string_pattern() {
        let repl = Replace::from_config(json!("."), " ".to_string()).unwrap();
        assert_eq!(repl.normalize("hello.world"), "hello world");
    }

    #[test]
    fn long_inputs_replace_like_str_replace() {
        // Long enough for the chunked path, with multi-byte chars around the
        // chunk boundaries, and matches at both ends.
        let input = " é 中文 a▁b  😀\t".repeat(30_000) + " ";
        assert!(input.len() > 4 * PARALLEL_MIN);
        for (needle, replacement) in [(" ", "▁"), ("é", "e"), ("中", ""), ("▁b", "B")] {
            let repl = Replace::from_config(json!(needle), replacement.to_string()).unwrap();
            assert_eq!(
                repl.normalize(&input),
                input.replace(needle, replacement),
                "{needle:?}"
            );
        }
        let repl = Replace::from_config(json!("x"), "y".to_string()).unwrap();
        assert!(matches!(repl.normalize(&input), Cow::Borrowed(_)));
    }

    #[test]
    fn literal_empty_pattern_is_not_noop() {
        let repl = Replace::from_config(json!(""), "-".to_string()).unwrap();
        assert_eq!(repl.normalize("ab"), "-a-b-");
    }

    #[test]
    fn regex_replacement_content_is_literal() {
        let repl = Replace::from_config(json!({"Regex": "([a-z]+)"}), "$1".to_string()).unwrap();
        assert_eq!(repl.normalize("abc"), "$1");
    }
}
