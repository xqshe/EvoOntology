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
    CnBigramTokenizer,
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


# --- cn_bigram -------------------------------------------------------------


def test_cn_bigram_is_available_but_never_the_default(monkeypatch):
    """Opt-in only: changing the default would alter every existing ontology."""
    assert "cn_bigram" in available_tokenizers()
    assert CnBigramTokenizer().name() != DEFAULT_TOKENIZER
    monkeypatch.delenv(TOKENIZER_ENV, raising=False)
    assert get_tokenizer().name() == DEFAULT_TOKENIZER
    assert get_tokenizer("cn_bigram").name() == "cn_bigram"


@pytest.mark.parametrize("text, expected", [
    ("行业分布", {"行业", "业分", "分布", "行业分布"}),
    ("企业(市场主体)", {"企业", "主体", "场主", "市场", "市场主体"}),
])
def test_cn_bigram_emits_overlapping_bigrams_and_keeps_the_run(text, expected):
    assert CnBigramTokenizer().tokenize(text) == expected


def test_cn_bigram_filters_bigrams_containing_function_characters():
    """``的注`` from 企业的注册资本 is a fragment, not evidence."""
    tokens = CnBigramTokenizer().tokenize("这些企业的注册资本是多少")
    assert {"注册", "册资", "资本"} <= tokens
    assert not any(
        char in tokens for char in ("的注", "业的", "是多", "些企")
    )


@pytest.mark.parametrize("text", [
    "net income", "Sales Regions_2023", "ant_company_id",
    "is_holo_deleted", "companies", "status", "monthly revenue",
])
def test_cn_bigram_leaves_ascii_tokenization_identical_to_baseline(text):
    assert CnBigramTokenizer().tokenize(text) == BaselineTokenizer().tokenize(text)


def test_cn_bigram_contradictions_cover_chinese_qualifiers():
    tokenizer = CnBigramTokenizer()
    assert tokenizer.contradicts(tokenizer.tokenize("月度收入"), tokenizer.tokenize("每周注册"))
    assert tokenizer.contradicts(tokenizer.tokenize("境内企业"), tokenizer.tokenize("境外企业"))
    assert not tokenizer.contradicts(tokenizer.tokenize("注册资本"), tokenizer.tokenize("行业分布"))


def test_cn_bigram_does_not_declare_status_values_contradictory():
    """在营 and 注销 are values of one field, not exclusive qualifiers.

    Treating them as contradictory would filter out the concept that defines
    both, so the pair must stay out of the table.
    """
    tokenizer = CnBigramTokenizer()
    assert not tokenizer.contradicts(tokenizer.tokenize("在营"), tokenizer.tokenize("注销"))


CN_SAMPLE = {
    "terms": [
        {
            "id": "term_reg_capital",
            "name": "注册资本",
            "type": "metric",
            "definition": "企业登记时认缴的资本总额",
            "aliases": ["注册资金"],
        },
        {
            "id": "term_industry",
            "name": "国民经济行业",
            "type": "dimension",
            "definition": "企业所属的行业分类",
            "aliases": ["行业"],
        },
        {
            "id": "term_org_status",
            "name": "登记状态",
            "type": "dimension",
            "definition": "企业当前的登记存续状态",
            "aliases": ["存续", "在营", "注销"],
        },
    ],
    "mappings": [],
    "relations": [],
    "constraints": [],
    "evidence": [],
}

CN_RECALL_CASES = [
    ("这些企业的注册资本是多少", "term_reg_capital"),
    ("行业分布情况", "term_industry"),
    ("企业登记状态是什么", "term_org_status"),
]


@pytest.mark.parametrize("query, expected", CN_RECALL_CASES)
def test_cn_bigram_recovers_queries_baseline_cannot_answer(tmp_path, query, expected):
    """Full-sentence Chinese queries: baseline scores 0, cn_bigram finds the term."""
    _init(tmp_path, CN_SAMPLE)
    baseline = SemanticLayer.load(str(tmp_path), tokenizer=BaselineTokenizer())
    assert baseline.browse(query=query, kind="term")["matched_total"] == 0

    split = SemanticLayer.load(str(tmp_path), tokenizer=CnBigramTokenizer())
    result = split.browse(query=query, kind="term")
    assert result["items"][0]["id"] == expected


def test_cn_bigram_overlap_tokens_are_readable_evidence(tmp_path):
    _init(tmp_path, CN_SAMPLE)
    layer = SemanticLayer.load(str(tmp_path), tokenizer=CnBigramTokenizer())
    top = layer.browse(query="这些企业的注册资本是多少", kind="term")["items"][0]
    assert {"注册", "资本"} <= set(top["match_rationale"]["overlap_tokens"])


def test_cn_bigram_two_character_alias_ties_are_a_known_limit(tmp_path):
    """A two-character query is one bigram and ties with any containing concept.

    Pinned so the limitation is visible rather than mistaken for a regression:
    ranking falls back to id order, which can put a narrow term first.
    """
    _init(tmp_path, CN_SAMPLE)
    layer = SemanticLayer.load(str(tmp_path), tokenizer=CnBigramTokenizer())
    result = layer.browse(query="行业", kind="term")
    assert result["matched_total"] == 1
    assert result["items"][0]["id"] == "term_industry"


def test_layer_accepts_a_registered_tokenizer_name(tmp_path):
    """``tokenizer="cn_bigram"`` must match ``EVO_TOKENIZER=cn_bigram``."""
    _init(tmp_path, CN_SAMPLE)
    layer = SemanticLayer.load(str(tmp_path), tokenizer="cn_bigram")
    assert layer.tokenizer.name() == "cn_bigram"
    assert "Tokenizer: cn_bigram" in layer.manifest()
    assert layer.browse(query="行业分布情况", kind="term")["items"][0]["id"] == "term_industry"


def test_cn_bigram_keeps_english_ranking_identical(tmp_path):
    """English behaviour must not change, or existing ontologies shift."""
    records = {
        "terms": [
            {"id": "t_net", "name": "net_income", "type": "metric", "definition": "net income"},
            {"id": "t_gross", "name": "gross_profit", "type": "metric",
             "definition": "gross profit before costs"},
        ],
        "mappings": [], "relations": [], "constraints": [], "evidence": [],
    }
    _init(tmp_path, records)
    queries = ["net income", "gross profit", "profit"]
    baseline = SemanticLayer.load(str(tmp_path), tokenizer=BaselineTokenizer())
    split = SemanticLayer.load(str(tmp_path), tokenizer=CnBigramTokenizer())
    for query in queries:
        left = [(i["id"], i["match_rationale"]["overlap_tokens"])
                for i in baseline.browse(query=query, kind="term")["items"]]
        right = [(i["id"], i["match_rationale"]["overlap_tokens"])
                 for i in split.browse(query=query, kind="term")["items"]]
        assert left == right, query
