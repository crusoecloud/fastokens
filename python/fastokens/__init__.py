from __future__ import annotations

from fastokens._compat import _TokenizerShim
from fastokens._native import Tokenizer

__all__ = ["Tokenizer", "patch_transformers", "unpatch_transformers"]


_patched = False
_originals: dict = {}
_patch_pcre2_options: dict[str, int | None] = {
    "pcre2_match_limit": None,
    "pcre2_depth_limit": None,
    "pcre2_heap_limit": None,
    "pcre2_max_jit_stack_size": None,
}


class _ConfiguredTokenizerShim(_TokenizerShim):
    def __init__(self, src, **kwargs):
        super().__init__(src, **{**_patch_pcre2_options, **kwargs})


def _swap_backend(tokenizer, shim_cls):
    """Replace the backend ``_tokenizer`` with a fastokens shim if needed."""
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is not None and not isinstance(backend, shim_cls):
        tokenizer._tokenizer = shim_cls(backend)
    return tokenizer


def _patch_fast_loader(base, name):
    original = getattr(base, name).__func__

    @classmethod
    def load(cls, *args, **kwargs):
        tokenizer = original(cls, *args, **kwargs)
        # A subclass may retain this wrapper after unpatch_transformers().
        if not _patched:
            return tokenizer
        return _swap_backend(tokenizer, _ConfiguredTokenizerShim)

    # Preserve the descriptor itself, or its absence for inherited methods.
    previous = vars(base).get(name)
    _originals.setdefault("fast_loaders", []).append((base, name, previous, load))
    setattr(base, name, load)


def _patch_slow_tiktoken_tokenizers() -> None:
    """Wrap ``from_pretrained`` on the slow tokenizer base class (v5 or v4)."""
    from fastokens._tiktoken import accelerate_tiktoken_tokenizer

    try:
        from transformers.tokenization_python import PythonBackend as slow_cls

        key = "PythonBackend.from_pretrained"
    except ImportError:
        try:
            from transformers.tokenization_utils import PreTrainedTokenizer as slow_cls

            key = "PreTrainedTokenizer.from_pretrained"
        except ImportError:
            return

    orig = slow_cls.from_pretrained

    @classmethod
    def _patched_slow_from_pretrained(cls, *args, **kwargs):
        tokenizer = orig.__func__(cls, *args, **kwargs)
        accelerate_tiktoken_tokenizer(tokenizer)
        return tokenizer

    _originals[key] = (slow_cls, orig)
    slow_cls.from_pretrained = _patched_slow_from_pretrained


def patch_transformers(
    pcre2_match_limit: int | None = None,
    pcre2_depth_limit: int | None = None,
    pcre2_heap_limit: int | None = None,
    pcre2_max_jit_stack_size: int | None = None,
    *,
    patch_slow_tokenizers: bool = True,
) -> None:
    """
    Monkey-patch ``tokenizers.Tokenizer`` so that the
    ``transformers`` library uses fastokens for encoding.

    Call this before any ``AutoTokenizer.from_pretrained``
    invocation::

        import fastokens
        fastokens.patch_transformers()

        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            "meta-llama/Llama-3.1-8B"
        )

    Supports both transformers v4 (``tokenization_utils_fast``)
    and v5+ (``tokenization_utils_tokenizers``).

    PCRE2 resource limits can be supplied to guard against tokenizer regexes
    with pathological backtracking on adversarial input.

    Set ``patch_slow_tokenizers=False`` to keep slow tiktoken-backed
    tokenizers' original encoding methods, including any custom splitting
    or chat behavior, while still patching fast tokenizer backends. Set this
    on the first patch call; call ``unpatch_transformers()`` before reconfiguring.
    """
    global _patched
    if _patched:
        print("[fastokens] patch_transformers: already patched.")
        return

    from fastokens._native import DecodeStream

    _patch_pcre2_options.update(
        {
            "pcre2_match_limit": pcre2_match_limit,
            "pcre2_depth_limit": pcre2_depth_limit,
            "pcre2_heap_limit": pcre2_heap_limit,
            "pcre2_max_jit_stack_size": pcre2_max_jit_stack_size,
        }
    )

    import tokenizers.decoders as _td

    # ── v5+: wrap fast tokenizer loaders ─────────────────────────────
    _v5_patched = False
    try:
        from transformers.tokenization_utils_tokenizers import TokenizersBackend

        # Model-specific classes can build their backend in __init__. Swap
        # after loading so the shim sees the fully configured tokenizer.
        # Keep the public hook for subclasses that implement their own loader.
        _patch_fast_loader(TokenizersBackend, "from_pretrained")
        # Integrations such as ModelScope can capture the original public
        # method on a subclass. It still dispatches to cls._from_pretrained.
        # _swap_backend skips an already wrapped backend when both hooks run.
        if hasattr(TokenizersBackend, "_from_pretrained"):
            _patch_fast_loader(TokenizersBackend, "_from_pretrained")
        _v5_patched = True
    except ImportError:
        pass

    # ── v4: replace the module-level TokenizerFast name ───────────────
    # In transformers v4, PreTrainedTokenizerFast.__init__ loads the
    # backend via TokenizerFast.from_file() from this module.
    if not _v5_patched:
        try:
            import transformers.tokenization_utils_fast as _tuf

            _originals["tokenization_utils_fast"] = (_tuf, _tuf.TokenizerFast)
            _tuf.TokenizerFast = _ConfiguredTokenizerShim
        except ImportError:
            pass

    if not _v5_patched and "tokenization_utils_fast" not in _originals:
        raise ImportError(
            "Could not import transformers.tokenization_utils_tokenizers "
            "(v5+) or transformers.tokenization_utils_fast (v4). "
            "Is transformers installed?"
        )

    # ── slow tiktoken tokenizers (e.g. Kimi's TikTokenTokenizer) ──────
    # These never build a tokenizers backend, so the hooks above miss them.
    # Wrap from_pretrained on the slow base class and route tokenizers that
    # encode through ``_encode_text_piece`` over a tiktoken model to fastokens.
    if patch_slow_tokenizers:
        _patch_slow_tiktoken_tokenizers()

    # Replace tokenizers.decoders.DecodeStream so that vLLM's
    # FastIncrementalDetokenizer receives a stream that accepts our
    # _TokenizerShim rather than requiring a tokenizers.Tokenizer.
    _originals["DecodeStream"] = _td.DecodeStream
    _td.DecodeStream = DecodeStream

    _patched = True

    from importlib.metadata import version
    # Assuming transformers is installed.
    # If not, this will raise an error, which is fine since patching won't work without it.
    transformers_version = version("transformers")
    print(f"[fastokens] patch_transformers: successfully patched transformers v{transformers_version}")


def unpatch_transformers() -> None:
    """
    Reverse the monkey-patching applied by :func:`patch_transformers`,
    restoring the ``transformers`` library to its original state.
    """
    global _patched
    if not _patched:
        return

    import tokenizers.decoders as _td

    # Leave any later replacement by another integration in place.
    for base, name, previous, installed in _originals.get("fast_loaders", ()):
        if vars(base).get(name) is not installed:
            continue
        if previous is None:
            delattr(base, name)
        else:
            setattr(base, name, previous)

    for key in ("PythonBackend.from_pretrained", "PreTrainedTokenizer.from_pretrained"):
        if key in _originals:
            slow_cls = _originals[key][0]
            # Same as above: drop our attribute so the inherited classmethod
            # applies again.
            if "from_pretrained" in slow_cls.__dict__:
                del slow_cls.from_pretrained

    # v4 path
    if "tokenization_utils_fast" in _originals:
        mod, original_cls = _originals["tokenization_utils_fast"]
        mod.TokenizerFast = original_cls

    _td.DecodeStream = _originals["DecodeStream"]

    _originals.clear()
    _patch_pcre2_options.update(
        {
            "pcre2_match_limit": None,
            "pcre2_depth_limit": None,
            "pcre2_heap_limit": None,
            "pcre2_max_jit_stack_size": None,
        }
    )
    _patched = False
