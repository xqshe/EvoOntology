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


_REGISTRY: Dict[str, type] = {DEFAULT_TOKENIZER: BaselineTokenizer}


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
