//! Clones of a tokenizer: they share the model, and nothing that `add_tokens`
//! or a setter changes. Each check is against a tokenizer built apart, on the
//! synthetic tokenizers of `segment_cache_tests`, one per encode path and both
//! from `tokenizer.json` and from tiktoken ranks.

use serde_json::{Value, json};

use crate::{
    NewToken, Tokenizer,
    json_structs::{PaddingConfig, PostProcessorConfig, TruncationConfig},
    normalizers::Normalizer,
    post_processors::PostProcessor,
    segment_cache_tests::{configs, segment_test_json, specials_of},
    test_support::{chat_requests, prose},
};

fn byte_level() -> Value {
    json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true})
}

/// More clones than a thread keeps word caches for models, in turn on one
/// thread and at once on several.
#[test]
fn clones_share_the_model_and_encode_alike() {
    for (name, build) in &configs() {
        let plain = build();
        let requests = chat_requests(21, &specials_of(&plain), 20);
        let want: Vec<Vec<u32>> = requests.iter().map(|r| plain.encode(r).unwrap()).collect();

        let original = build();
        let mut clones: Vec<Tokenizer> = (0..5).map(|_| original.clone()).collect();
        clones.push(clones[4].clone());
        for clone in &clones {
            assert!(std::ptr::eq(original.model(), clone.model()), "{name}");
        }
        assert!(!std::ptr::eq(original.model(), plain.model()), "{name}");
        // The clones outlive the tokenizer they were made from.
        drop(original);
        for (i, (request, want)) in requests.iter().zip(&want).enumerate() {
            let clone = &clones[i % clones.len()];
            assert_eq!(&clone.encode(request).unwrap(), want, "{name}: {i}");
            assert_eq!(
                clone.decode(want, false).unwrap(),
                plain.decode(want, false).unwrap(),
                "{name}: {i}"
            );
        }
        std::thread::scope(|scope| {
            for t in 0..4 {
                let (clones, requests, want) = (&clones, &requests, &want);
                scope.spawn(move || {
                    for (i, (request, want)) in requests.iter().zip(want).enumerate() {
                        let clone = clones[(i + t) % clones.len()].clone();
                        assert_eq!(&clone.encode(request).unwrap(), want, "{name}: {i}");
                    }
                });
            }
        });
    }
}

/// `add_tokens` on a clone, then on the original, is seen by that tokenizer
/// only, with word caches both have filled. The new tokens include one matched
/// on the normalized text and one that is already a token of the model.
#[test]
fn add_tokens_changes_one_clone_only() {
    let tokens = [
        NewToken::new("The User"),
        NewToken::special("<|new|>"),
        NewToken {
            normalized: false,
            ..NewToken::new("ing")
        },
    ];
    let other_tokens = [NewToken::new("<|other|>")];
    for (name, build) in &configs() {
        let mut plain = build();
        let mut specials = specials_of(&plain);
        specials.push("<|new|>");
        let mut texts = chat_requests(22, &specials, 6);
        texts.push("the user, The User: <|new|>testing<|other|> things".into());
        let mut plain_extended = build();
        plain_extended.add_tokens(&tokens).unwrap();
        let mut other = build();
        let mut extended = other.clone();
        let check = |tok: &Tokenizer, reference: &Tokenizer, what: &str| {
            for text in &texts {
                let want = reference.encode(text).unwrap();
                assert_eq!(tok.encode(text).unwrap(), want, "{name}: {what}");
                assert_eq!(
                    tok.decode(&want, true).unwrap(),
                    reference.decode(&want, true).unwrap(),
                    "{name}: {what}"
                );
            }
            assert_eq!(tok.added_token_configs(), reference.added_token_configs());
            assert_eq!(tok.vocab_size(), reference.vocab_size(), "{name}: {what}");
            for id in 0..=reference.vocab_size() as u32 {
                assert_eq!(tok.id_to_token(id), reference.id_to_token(id), "{name}");
            }
            for token in ["The User", "<|new|>", "ing", "<|other|>"] {
                assert_eq!(tok.token_to_id(token), reference.token_to_id(token));
            }
        };
        check(&other, &plain, "before");
        check(&extended, &plain, "before");

        extended.add_tokens(&tokens).unwrap();
        assert!(std::ptr::eq(other.model(), extended.model()), "{name}");
        check(&extended, &plain_extended, "extended");
        check(&other, &plain, "not extended");
        check(&extended.clone(), &plain_extended, "clone of the extended");

        // The same new id stands for another token on the other side.
        other.add_tokens(&other_tokens).unwrap();
        plain.add_tokens(&other_tokens).unwrap();
        check(&other, &plain, "extended otherwise");
        check(&extended, &plain_extended, "extended first");
    }
}

#[test]
fn settings_change_one_clone_only() {
    let original =
        Tokenizer::from_json(segment_test_json(json!({"type": "NFC"}), byte_level())).unwrap();
    let truncation: TruncationConfig = serde_json::from_value(json!({"max_length": 3})).unwrap();
    let padding: PaddingConfig = serde_json::from_value(json!({
        "strategy": {"Fixed": 5}, "direction": "Right", "pad_to_multiple_of": null,
        "pad_id": 7, "pad_type_id": 0, "pad_token": "x",
    }))
    .unwrap();
    let post_processor: PostProcessorConfig = serde_json::from_value(json!({
        "type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": "<|a|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
        "pair": [],
        "special_tokens": {"<|a|>": {"id": "<|a|>", "ids": [1], "tokens": ["<|a|>"]}},
    }))
    .unwrap();
    let normalizer = serde_json::from_value(json!({"type": "Lowercase"})).unwrap();

    let text = "HELLO thing";
    let want = original.encode_with_special_tokens(text, true).unwrap();
    let mut changed = original.clone();
    changed.set_normalizer(Some(Normalizer::from_config(normalizer).unwrap()));
    assert_eq!(
        changed.encode(text).unwrap(),
        original.encode("hello thing").unwrap()
    );
    changed.set_post_processor(Some(PostProcessor::from_config(post_processor).unwrap()));
    changed.set_truncation(Some(truncation.clone()));
    changed.set_padding(Some(padding.clone()));

    assert!(original.truncation().is_none() && original.padding().is_none());
    assert!(original.post_processor().is_none());
    assert_eq!(
        original.encode_with_special_tokens(text, true).unwrap(),
        want
    );
    // A clone takes the settings as they are when it is made.
    let copy = changed.clone();
    changed.set_truncation(None);
    changed.set_padding(None);
    changed.set_post_processor(None);
    changed.set_normalizer(None);
    assert_eq!(copy.truncation(), Some(&truncation));
    assert_eq!(copy.padding(), Some(&padding));
    let lower = original.encode("hello thing").unwrap();
    assert_eq!(
        copy.encode_with_special_tokens(text, true).unwrap(),
        [1, lower[0], lower[1], 7, 7],
        "the template's token, two of the text's, padding"
    );
    assert_eq!(
        changed.encode_with_special_tokens(text, true).unwrap(),
        want
    );
}

#[test]
fn clones_share_the_segment_cache_until_one_changes_it() {
    let build = || Tokenizer::from_json(segment_test_json(Value::Null, byte_level())).unwrap();
    let text = "<|a|>the user said hello<|a|>and then<|a|>";
    let want = build().encode(text).unwrap();
    let mut original = build();
    assert!(original.clone().segment_cache_stats().is_none());

    original.enable_segment_cache(1 << 20);
    assert_eq!(original.encode(text).unwrap(), want);
    let mut clones = [original.clone(), original.clone(), original.clone()];
    for clone in &clones {
        assert_eq!(clone.encode(text).unwrap(), want);
        assert_eq!(clone.segment_cache_stats(), original.segment_cache_stats());
    }
    let stats = original.segment_cache_stats().unwrap();
    assert_eq!((stats.hits, stats.misses, stats.entries), (6, 2, 2));

    clones[0].enable_segment_cache(0);
    clones[1].enable_segment_cache(1 << 16);
    clones[2].add_tokens(&[NewToken::special("user")]).unwrap();
    assert!(clones[0].segment_cache_stats().is_none());
    for (clone, max_bytes) in clones[1..].iter().zip([1 << 16, 1 << 20]) {
        let own = clone.segment_cache_stats().unwrap();
        assert_eq!((own.entries, own.max_bytes), (0, max_bytes));
        clone.encode(text).unwrap();
    }
    assert_ne!(clones[2].encode(text).unwrap(), want);
    assert_eq!(original.segment_cache_stats().unwrap(), stats);
    assert_eq!(original.encode(text).unwrap(), want);
}

/// A clone has a prefix cache of the same capacity, empty and its own.
#[test]
fn clones_do_not_share_the_prefix_cache() {
    let (_, build) = &configs()[0];
    let entries = |tok: &Tokenizer| {
        let cache = tok.input_cache.as_ref().unwrap();
        cache.lock().unwrap().entries.len()
    };
    let mut original = build();
    assert!(original.clone().input_cache.is_none());
    original.enable_input_cache(3);
    let texts: Vec<String> = (0..5)
        .map(|i| format!("{} {i}", prose(&mut crate::test_support::Rng::new(i), 40)))
        .collect();
    let want: Vec<Vec<u32>> = texts.iter().map(|t| original.encode(t).unwrap()).collect();
    assert_eq!(entries(&original), 3);

    let mut clone = original.clone();
    let capacity = clone.input_cache.as_ref().unwrap().lock().unwrap().capacity;
    assert_eq!(capacity, 3);
    assert_eq!(entries(&clone), 0);
    for (text, want) in texts.iter().zip(&want) {
        assert_eq!(&clone.encode(text).unwrap(), want);
    }
    assert_eq!((entries(&clone), entries(&original)), (3, 3));
    clone.add_tokens(&[NewToken::new("<|new|>")]).unwrap();
    assert_eq!((entries(&clone), entries(&original)), (0, 3));
}

/// Dropout 1.0 drops every merge, so its encoding is known; no cache may serve
/// a clone the merged one, nor the clone of a model without dropout the other.
#[test]
fn clones_keep_bpe_dropout() {
    let mut config = segment_test_json(Value::Null, byte_level());
    let merged = Tokenizer::from_json(config.clone()).unwrap().clone();
    config["model"]["dropout"] = json!(1.0);
    let mut clone = Tokenizer::from_json(config).unwrap().clone();
    clone.enable_segment_cache(1 << 20);
    assert!(clone.clone().segment_cache_stats().is_none());
    let text = "the thing in the thing";
    for _ in 0..2 {
        assert!(merged.encode(text).unwrap().len() < text.len());
        assert_eq!(clone.clone().encode(text).unwrap().len(), text.len());
    }
}
