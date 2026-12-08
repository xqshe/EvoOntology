"""Pluggable tokenization for the semantic runtime.

The runtime's browse/resolve matching is token-overlap based, so how a text is
cut into tokens decides what an analysis agent can find. The default
:class:`BaselineTokenizer` reproduces the historical ``_tokens`` behaviour
exactly; alternate tokenizers (for example a CJK-aware one) can be selected
without touching the scoring, ranking, or response shapes defined in
``runtime.py``.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Protocol, Tuple, runtime_checkable

DEFAULT_TOKENIZER = "baseline"
TOKENIZER_ENV = "EVO_TOKENIZER"

_SEARCH_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "for",
    "from", "how", "in", "is", "many", "of", "on", "or", "per", "that",
    "the", "to", "was", "were", "what", "when", "where", "which", "who",
    "with",
}

# Categorical qualifier pairs. A concept carrying one half of a pair is dropped
# from results when the query carries the other half, so a query about weekly
# figures does not surface a monthly metric.
_CONTRADICTORY_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("monthly", "weekly"), ("weekly", "monthly"),
    ("male", "female"), ("female", "male"),
    ("before", "after"), ("after", "before"),
)


# Unicode Han plus the CJK punctuation/fullwidth block, so a run interrupted by
# a full-width comma or parenthesis is cut rather than glued into one token.
_CJK_RUN = re.compile(r"[一-鿿]+")

# Function characters that make a bigram a grammatical fragment rather than a
# term (``的注`` in ``企业的注册资本``). Filtering them keeps overlap tokens
# readable as evidence and lifts rank-1 precision on real queries.
_CN_FUNCTION_CHARS = frozenset(
    "的了是在有和与及或等这那些个什么多少如何怎么哪为对把被从之其"
)

# CJK qualifier pairs. Only pairs that no single concept mentions on both sides
# qualify: status enumerations such as 在营 / 注销 are values of one field, so
# declaring them mutually exclusive would suppress the concept that lists them.
_CN_CONTRADICTORY_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("月度", "每周"), ("每周", "月度"),
    ("之前", "之后"), ("之后", "之前"),
    ("境内", "境外"), ("境外", "境内"),
    ("内资", "外资"), ("外资", "内资"),
)


@runtime_checkable
class Tokenizer(Protocol):
    """Text-to-token strategy used by browse and resolve."""

    def name(self) -> str:
        """Stable identifier, surfaced in the manifest for cross-run comparison."""
        ...

    def tokenize(self, text: str) -> set:
        """Return the comparison tokens for one text."""
        ...

    def contradicts(self, query_tokens: set, concept_tokens: set) -> bool:
        """True when the concept contradicts the query on a qualifier."""
        ...


class BaselineTokenizer:
    """The original case-folding, stemming, stopword-filtering behaviour."""

    def name(self) -> str:
        return DEFAULT_TOKENIZER

    def tokenize(self, text: str) -> set:
        tokens = set()
        normalized = str(text).lower().replace("_", " ")
        for token in re.findall(r"\w+", normalized, flags=re.UNICODE):
            if len(token) <= 1 or token in _SEARCH_STOPWORDS:
                continue
            if len(token) > 4 and token.endswith("ies"):
                token = token[:-3] + "y"
            elif len(token) > 3 and token.endswith("s") and not token.endswith(
                ("ss", "us", "is")
            ):
                token = token[:-1]
            tokens.add(token)
        return tokens

    def contradicts(self, query_tokens: set, concept_tokens: set) -> bool:
        return any(
            q in query_tokens and c in concept_tokens
            for q, c in _CONTRADICTORY_PAIRS
        )


class CnBigramTokenizer(BaselineTokenizer):
    """Baseline semantics for ASCII, character bigrams for CJK runs.

    Baseline tokenization keeps an uninterrupted CJK run as one token, so a
    Chinese query never overlaps an ontology whose terms are written differently
    (``行业分布`` is one token, so it cannot match a term unless that exact run
    appears verbatim). Emitting overlapping bigrams for each CJK run makes partial
    coverage matchable while staying dependency-free: a dictionary segmenter would
    make tokenization depend on a dictionary version, so the same text could
    tokenize differently on two machines and break the guarantee that one
    tokenizer instance cuts both indexed and query text.

    Two caveats this class accepts deliberately:

    * A two-character query is a single bigram and ties with every concept whose
      text contains those characters, so a generic alias such as ``公司`` may rank
      a narrower term first. Real queries carry more context than that.
    * CJK contradictory pairs are limited to pairs no single concept mentions on
      both sides. Status enumerations (``在营`` / ``注销``) are synonyms of one
      field, so declaring them exclusive would filter out the very term that
      defines them.
    """

    def name(self) -> str:
        return "cn_bigram"

    def tokenize(self, text: str) -> set:
        tokens = super().tokenize(text)
        for run in _CJK_RUN.findall(str(text)):
            for index in range(len(run) - 1):
                bigram = run[index:index + 2]
                if any(char in _CN_FUNCTION_CHARS for char in bigram):
                    continue
                tokens.add(bigram)
        return tokens

    def contradicts(self, query_tokens: set, concept_tokens: set) -> bool:
        if super().contradicts(query_tokens, concept_tokens):
            return True
        return any(
            query in query_tokens and concept in concept_tokens
            for query, concept in _CN_CONTRADICTORY_PAIRS
        )


_REGISTRY: Dict[str, type] = {
    DEFAULT_TOKENIZER: BaselineTokenizer,
    "cn_bigram": CnBigramTokenizer,
}


def register_tokenizer(name: str):
    """Register a tokenizer class under ``name``.

    Entry points in the ``evo.tokenizers`` group are registered lazily by
    :func:`load_entry_point_tokenizers`, so an alternative implementation can
    ship as a separate package.
    """

    def decorator(cls: type) -> type:
        _REGISTRY[str(name).lower()] = cls
        return cls

    return decorator


def available_tokenizers() -> List[str]:
    """Return known tokenizer names, including discovered entry points."""
    load_entry_point_tokenizers()
    return sorted(_REGISTRY)


def load_entry_point_tokenizers() -> None:
    """Register tokenizers exposed by installed packages.

    Missing or broken entry points must never prevent the runtime from loading,
    so failures are swallowed.
    """
    try:
        from importlib.metadata import entry_points
    except ImportError:  # pragma: no cover - Python < 3.8
        return
    try:
        try:
            discovered = entry_points(group="evo.tokenizers")
        except TypeError:  # pragma: no cover - legacy importlib API
            discovered = entry_points().get("evo.tokenizers", [])
        for entry in discovered:
            name = str(getattr(entry, "name", "")).lower()
            if not name or name in _REGISTRY:
                continue
            try:
                _REGISTRY[name] = entry.load()
            except Exception:  # noqa: BLE001 - a broken plugin cannot break the runtime
                continue
    except Exception:  # noqa: BLE001
        return


def get_tokenizer(name: Optional[str] = None) -> Tokenizer:
    """Resolve a tokenizer by explicit name, ``EVO_TOKENIZER``, or baseline."""
    requested = (name or os.environ.get(TOKENIZER_ENV) or DEFAULT_TOKENIZER).strip().lower()
    if not requested:
        requested = DEFAULT_TOKENIZER
    if requested not in _REGISTRY:
        load_entry_point_tokenizers()
    if requested not in _REGISTRY:
        raise ValueError(
            f"Unknown tokenizer '{requested}'. Available: {', '.join(sorted(_REGISTRY))}"
        )
    implementation = _REGISTRY[requested]
    return implementation() if isinstance(implementation, type) else implementation
