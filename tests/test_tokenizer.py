"""Tokenizer tests: baseline parity, selection, and runtime integration.

The baseline tokenizer is the compatibility contract for browse/resolve. Its
expected token sets below were captured from the pre-refactor ``_tokens``
implementation and must not change: a difference here silently changes retrieval
results for every existing ontology.
"""

import pytest

from evoontology import SemanticLayer, SemanticStore, ensure_workspace
from evoontology.runtime.tokenizer import (
    DEFAULT_TOKENIZER,
    TOKENIZER_ENV,
    BaselineTokenizer,
    available_tokenizers,
    get_tokenizer,
    register_tokenizer,
)


def _init(tmp_path, records):
    ensure_workspace(str(tmp_path))
    SemanticStore.save_version(str(tmp_path), "ontology_v0", records)
    SemanticStore.set_active(str(tmp_path), "ontology_v0")


# --- baseline parity -------------------------------------------------------

BASELINE_CASES = [
    ("net income", {"net", "income"}),
    ("Sales Regions_2023", {"sale", "region", "2023"}),
    ("drivers and their cars", {"driver", "car", "their"}),
    ("companies", {"company"}),
    ("analysis", {"analysis"}),
    ("The monthly revenue by week", {"monthly", "revenue", "week"}),
    ("企业(市场主体)", {"企业", "市场主体"}),
    ("企业数量统计", {"企业数量统计"}),
    ("ant_company_id", {"ant", "company", "id"}),
    ("is_holo_deleted", {"deleted", "holo"}),
    ("注册资本(万元)", {"万元", "注册资本"}),
    ("inactive companies before 2019", {"2019", "before", "company", "inactive"}),
    ("status", {"status"}),
]


@pytest.mark.parametrize("text, expected", BASELINE_CASES)
def test_baseline_tokenizer_matches_original_behaviour(text, expected):
    assert BaselineTokenizer().tokenize(text) == expected


def test_baseline_drops_single_characters_and_stopwords():
    tokens = BaselineTokenizer().tokenize("a x the and of per")
    assert tokens == set()


def test_baseline_keeps_double_s_and_us_endings():
    tokens = BaselineTokenizer().tokenize("class status bus")
    assert tokens == {"class", "status", "bus"}


def test_baseline_applies_ies_stemming_before_s_stemming():
    tokens = BaselineTokenizer().tokenize("companies categories")
    assert tokens == {"company", "category"}


def test_baseline_contradictions_are_symmetric():
    tokenizer = BaselineTokenizer()
    assert tokenizer.contradicts({"monthly"}, {"weekly"})
    assert tokenizer.contradicts({"weekly"}, {"monthly"})
    assert tokenizer.contradicts({"before"}, {"after"})
    assert not tokenizer.contradicts({"revenue"}, {"weekly"})


# --- selection -------------------------------------------------------------


def test_default_is_baseline_without_configuration(monkeypatch):
    monkeypatch.delenv(TOKENIZER_ENV, raising=False)
    tokenizer = get_tokenizer()
    assert tokenizer.name() == DEFAULT_TOKENIZER
    assert DEFAULT_TOKENIZER in available_tokenizers()


def test_selection_follows_environment(monkeypatch):
    class Uppercaser(BaselineTokenizer):
        def name(self):
            return "uppercase"

    register_tokenizer("uppercase")(Uppercaser)
    monkeypatch.setenv(TOKENIZER_ENV, "UPPERCASE")
    assert get_tokenizer().name() == "uppercase"


def test_explicit_name_beats_environment(monkeypatch):
    class Explicit(BaselineTokenizer):
        def name(self):
            return "explicit"

    register_tokenizer("explicit")(Explicit)
    monkeypatch.setenv(TOKENIZER_ENV, "does-not-exist")
    assert get_tokenizer("explicit").name() == "explicit"


def test_unknown_tokenizer_reports_available_names(monkeypatch):
    monkeypatch.delenv(TOKENIZER_ENV, raising=False)
    with pytest.raises(ValueError) as excinfo:
        get_tokenizer("nope")
    assert "baseline" in str(excinfo.value)


# --- runtime integration ---------------------------------------------------


SAMPLE = {
    "terms": [
        {
            "id": "term_monthly_revenue",
            "name": "monthly revenue",
            "type": "metric",
            "definition": "revenue booked per month",
            "aliases": ["月度收入"],
        },
        {
            "id": "term_weekly_signups",
            "name": "weekly signups",
            "type": "metric",
            "definition": "signups counted per week",
            "aliases": ["每周注册"],
        },
    ],
    "mappings": [],
    "relations": [],
    "constraints": [],
    "evidence": [],
}


class AliasSplittingTokenizer(BaselineTokenizer):
    """Toy alternate tokenizer: also emits each CJK alias as one token pair."""

    def name(self):
        return "alias_splitting"

    def tokenize(self, text):
        tokens = super().tokenize(text)
        for token in list(tokens):
            if any("一" <= char <= "鿿" for char in token) and len(token) > 2:
                tokens.update(token[i:i + 2] for i in range(len(token) - 1))
        return tokens


def test_runtime_uses_injected_tokenizer(tmp_path):
    _init(tmp_path, SAMPLE)
    layer = SemanticLayer.load(str(tmp_path), tokenizer=AliasSplittingTokenizer())
    assert layer.tokenizer.name() == "alias_splitting"


def test_runtime_environment_selection_applies_to_layer(tmp_path, monkeypatch):
    _init(tmp_path, SAMPLE)
    register_tokenizer("alias_splitting")(AliasSplittingTokenizer)
    monkeypatch.setenv(TOKENIZER_ENV, "alias_splitting")
    assert SemanticLayer.load(str(tmp_path)).tokenizer.name() == "alias_splitting"


def test_manifest_reports_tokenizer(tmp_path):
    _init(tmp_path, SAMPLE)
    manifest = SemanticLayer.load(str(tmp_path), tokenizer=AliasSplittingTokenizer()).manifest()
    assert "Tokenizer: alias_splitting" in manifest


def test_swapping_tokenizer_changes_recall(tmp_path):
    """A Chinese sentence misses under baseline and hits under bigrams.

    Baseline tokenization keeps an uninterrupted CJK run (and any surrounding
    CJK text) as one token, so a phrase that only partially covers the run can
    never overlap. The alternate tokenizer emits bigrams and recovers it.
    """
    _init(tmp_path, SAMPLE)
    query = "这些公司的月度收入是多少"

    baseline = SemanticLayer.load(str(tmp_path), tokenizer=BaselineTokenizer())
    assert baseline.browse(query=query, kind="term")["matched_total"] == 0

    split = SemanticLayer.load(str(tmp_path), tokenizer=AliasSplittingTokenizer())
    result = split.browse(query=query, kind="term")
    assert result["matched_total"] == 1
    assert result["items"][0]["id"] == "term_monthly_revenue"


def test_baseline_scores_are_unchanged_by_the_refactor(tmp_path):
    """Same scoring, ordering, and rationale shape as the original runtime."""
    _init(tmp_path, SAMPLE)
    layer = SemanticLayer.load(str(tmp_path), tokenizer=BaselineTokenizer())

    result = layer.browse(query="monthly revenue", kind="term")
    assert [item["id"] for item in result["items"]] == ["term_monthly_revenue"]
    top = result["items"][0]
    assert top["match_rationale"]["phrase_match"] is True
    assert set(top["match_rationale"]["overlap_tokens"]) == {"monthly", "revenue"}
    assert result["catalog_total"] == 2


def test_baseline_contradiction_filter_still_applies(tmp_path):
    _init(tmp_path, SAMPLE)
    layer = SemanticLayer.load(str(tmp_path), tokenizer=BaselineTokenizer())
    result = layer.browse(query="monthly", kind="term")
    ids = [item["id"] for item in result["items"]]
    assert "term_weekly_signups" not in ids
