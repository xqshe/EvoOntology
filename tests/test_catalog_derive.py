"""Catalog -> provisional skeleton derivation and its MCP operation.

The deriver is deterministic and stdlib-only, so these tests are fully
offline: they build the catalog payload in memory (or on disk under
``tmp_path``) and assert on the five record families, the guards, and the
"never activates" contract. A final group pins the skill-text contract that
makes the crate visible to the builder/evolver agents.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evoontology import SemanticStore
from evoontology.ontology import catalog
from evoontology.runtime import ops

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_TREES = ("claude-code", "evoontology-codex")


def _leaf(name, datatype="String", description="", enum_values=None):
    field = {"name": name, "datatype": datatype, "description": description}
    if enum_values is not None:
        field["enum_values"] = [{"value": v, "count": c} for v, c in enum_values]
    return field


def _dataset(name, fields, pk=(), source_type="hologres"):
    return {
        "name": name,
        "source_type": source_type,
        "source": f"hologres:db.public.{name}",
        "description": f"{name} 的业务表",
        "primary_key": list(pk),
        "fields": fields,
    }


def _payload(datasets=None, generated_at="2026-12-01T00:00:00Z"):
    if datasets is None:
        org_type = _leaf(
            "org_type", description="主体标识 E-企业/P-个体/O-机构",
            enum_values=[("E", 1992), ("P", 8), ("O", 3)],
        )
        tombstone = _leaf(
            "is_holo_deleted", datatype="Boolean",
            description="软删除标记 TRUE=已删除(墓碑) FALSE=有效",
        )
        datasets = [
            _dataset("t1", [
                _leaf("ant_company_id"),
                org_type,
                tombstone,
                _leaf("biz_revenue", datatype="Numeric", description="主营业务收入（万元）"),
            ], pk=["ant_company_id"]),
            _dataset("t2", [_leaf("ant_company_id"), org_type, tombstone], pk=["ant_company_id"]),
            _dataset("t3", [
                _leaf("ant_company_id"),
                org_type,
                tombstone,
                _leaf("endowment_ins_base", datatype="Numeric", description="养老保险缴费基数（万元）"),
            ], pk=["ant_company_id"]),
            _dataset("t4", [_leaf("_id"), org_type], pk=["_id"], source_type="vdb"),
            _dataset("t5", [org_type, _leaf("embedding", datatype="Vector")], pk=[]),
        ]
    return {"schema_version": 4, "generated_at": generated_at, "datasets": datasets}


def _write_catalog(root: Path, payload) -> Path:
    path = root / "metadata" / "table_meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


# ---- load_catalog ---------------------------------------------------------


def test_load_catalog_uses_workspace_default(tmp_path):
    ws = tmp_path / ".evoontology"
    _write_catalog(ws, _payload())
    assert catalog.load_catalog(ws)["schema_version"] == 4


def test_load_catalog_resolves_explicit_relative_path(tmp_path):
    ws = tmp_path / ".evoontology"
    path = _write_catalog(ws, _payload())
    # relative to the workspace, not the process cwd
    loaded = catalog.load_catalog(ws, "metadata/table_meta.json")
    assert loaded["datasets"][0]["name"] == "t1"
    assert path.is_file()


def test_load_catalog_missing_file_names_the_generator(tmp_path):
    with pytest.raises(FileNotFoundError) as exc:
        catalog.load_catalog(tmp_path)
    assert "build_table_metadata.py" in str(exc.value)


def test_load_catalog_rejects_wrong_schema_version(tmp_path):
    ws = tmp_path / ".evoontology"
    _write_catalog(ws, {"schema_version": 3, "datasets": [{"name": "t"}]})
    with pytest.raises(ValueError, match="schema_version must be 4"):
        catalog.load_catalog(ws)


def test_load_catalog_rejects_empty_datasets(tmp_path):
    ws = tmp_path / ".evoontology"
    _write_catalog(ws, {"schema_version": 4, "datasets": []})
    with pytest.raises(ValueError, match="no datasets"):
        catalog.load_catalog(ws)


def test_load_catalog_rejects_bad_json(tmp_path):
    ws = tmp_path / ".evoontology"
    path = ws / "metadata" / "table_meta.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        catalog.load_catalog(ws)


# ---- derive_skeleton ------------------------------------------------------


def test_every_dataset_gets_term_mapping_and_evidence():
    skeleton = catalog.derive_skeleton(_payload())
    names = {d["name"] for d in _payload()["datasets"]}
    dataset_terms = [t for t in skeleton["terms"] if t["name"] in names]
    assert {t["name"] for t in dataset_terms} == names
    assert len(skeleton["mappings"]) == len(names)
    assert len([e for e in skeleton["evidence"] if e["id"].startswith("ev_cat_t")]) == len(names)
    assert catalog.skeleton_summary(skeleton) == {
        "terms": 6, "mappings": 5, "relations": 3, "constraints": 3, "evidence": 6,
    }


def test_definitions_quote_the_catalog_verbatim():
    skeleton = catalog.derive_skeleton(_payload())
    t1 = next(t for t in skeleton["terms"] if t["name"] == "t1")
    assert t1["definition"] == "t1 的业务表"
    # grain comes from the declared primary key, nothing else
    mapping = next(m for m in skeleton["mappings"] if m["table"] == "t1")
    assert mapping["grain"] == "一行 = (ant_company_id)"
    assert mapping["column"] == "ant_company_id"
    assert mapping["confidence"] == "low"
    t5 = next(m for m in skeleton["mappings"] if m["table"] == "t5")
    assert t5["grain"] == "一行粒度未声明(无主键)"
    assert t5["column"] == "*"


def test_relations_are_associations_from_shared_keys_only():
    skeleton = catalog.derive_skeleton(_payload())
    relations = skeleton["relations"]
    assert relations, "shared primary key should produce relations"
    assert {r["relation_type"] for r in relations} == {"association"}
    key_term = next(t for t in skeleton["terms"] if t["name"] == "ant_company_id")
    assert {r["source"] for r in relations} == {key_term["id"]}
    # _id is an exact PK in only one dataset, so it must not become a key Term
    assert "_id" not in {t["name"] for t in skeleton["terms"]}


def test_all_references_resolve_within_the_skeleton():
    skeleton = catalog.derive_skeleton(_payload())
    term_ids = {t["id"] for t in skeleton["terms"]}
    mapping_ids = {m["id"] for m in skeleton["mappings"]}
    evidence_ids = {e["id"] for e in skeleton["evidence"]}
    all_ids = [t["id"] for t in skeleton["terms"]] + [
        m["id"] for m in skeleton["mappings"]
    ] + [r["id"] for r in skeleton["relations"]] + [
        c["id"] for c in skeleton["constraints"]
    ] + [e["id"] for e in skeleton["evidence"]]
    assert len(all_ids) == len(set(all_ids)), "ids must be unique per family"
    for mapping in skeleton["mappings"]:
        assert mapping["term_id"] in term_ids
        assert set(mapping["evidence_refs"]) <= evidence_ids
    for relation in skeleton["relations"]:
        assert relation["source"] in term_ids
        assert relation["target"] in term_ids
        assert set(relation["evidence"]) <= evidence_ids
    for constraint in skeleton["constraints"]:
        assert constraint["target"] in term_ids | mapping_ids
        assert constraint["trigger_keywords"]
        assert set(constraint["evidence"]) <= evidence_ids


def test_evidence_points_at_the_catalog_snapshot():
    skeleton = catalog.derive_skeleton(_payload())
    for record in skeleton["evidence"]:
        assert "metadata/table_meta.json" in record["query"]
        assert "schema_version 4" in record["validation_method"]


def test_enum_constraint_lists_sampled_values_without_inventing_labels():
    skeleton = catalog.derive_skeleton(_payload())
    enum = next(c for c in skeleton["constraints"] if c["id"] == "con_enum_org_type")
    assert enum["constraint_type"] == "enum_semantics"
    assert "E/P/O" in enum["description"]
    assert "None" not in enum["description"]
    # keys are structural identifiers, never enum glossaries
    assert "ant_company_id" not in enum["description"]


def test_tombstone_constraint_requires_verbatim_description():
    payload = _payload()
    for dataset in payload["datasets"]:
        for field in dataset["fields"]:
            if field["name"] == "is_holo_deleted":
                field["description"] = ""
    skeleton = catalog.derive_skeleton(payload)
    assert "con_tombstone_scope" not in {c["id"] for c in skeleton["constraints"]}


def test_unit_constraint_aggregates_per_dataset():
    skeleton = catalog.derive_skeleton(_payload())
    unit = next(c for c in skeleton["constraints"] if c["id"] == "con_unit_wan")
    assert unit["constraint_type"] == "unit"
    assert "万元" in unit["description"]


def test_derivation_is_deterministic():
    first = catalog.derive_skeleton(_payload())
    second = catalog.derive_skeleton(_payload())
    assert first == second


def test_uncommon_columns_do_not_become_keys():
    datasets = [
        _dataset("a", [_leaf("k")], pk=["k"]),
        _dataset("b", [_leaf("k")], pk=["k"]),
    ]
    # two exact PKs but coverage 2 < KEY_COVERAGE_MIN (3)
    skeleton = catalog.derive_skeleton(_payload(datasets))
    assert not skeleton["relations"]
    assert {t["name"] for t in skeleton["terms"]} == {"a", "b"}


# ---- MCP operation --------------------------------------------------------


def _ws(tmp_path) -> Path:
    return tmp_path / ".evoontology"


def test_dry_run_writes_nothing(tmp_path):
    ws = _ws(tmp_path)
    _write_catalog(ws, _payload())
    result = ops.execute("derive_ontology_from_catalog", {"workspace": str(ws), "dry_run": True})
    assert result["status"] == "ok"
    assert result["dry_run"] is True
    assert result["datasets"] == 5
    assert result["counts"]["mappings"] == 5
    assert result["provisional_basis"]
    assert not (ws / "versions").exists()


def test_derive_writes_an_inactive_version(tmp_path):
    ws = _ws(tmp_path)
    _write_catalog(ws, _payload())
    result = ops.execute("derive_ontology_from_catalog", {"workspace": str(ws)})
    assert result["version"] == "ontology_catalog_v0"
    assert result["active_version"] is None
    assert (ws / "versions" / "ontology_catalog_v0" / "terms.json").is_file()
    assert not (ws / "active.json").exists()
    assert ops.execute(
        "validate_semantics", {"workspace": str(ws), "version": "ontology_catalog_v0"}
    )["passed"] is True


def test_derive_never_replaces_the_active_version(tmp_path):
    ws = _ws(tmp_path)
    _write_catalog(ws, _payload())
    SemanticStore.save_version(str(ws), "ontology_v0", {
        "terms": [{"id": "t", "name": "n", "type": "entity"}],
        "mappings": [], "relations": [], "constraints": [],
        "evidence": [{"id": "e", "source": "s", "query": "q"}],
    })
    SemanticStore.set_active(str(ws), "ontology_v0")
    result = ops.execute("derive_ontology_from_catalog", {"workspace": str(ws)})
    assert result["active_version"] is None
    assert SemanticStore.active_version(str(ws)) == "ontology_v0"


def test_derive_refuses_to_overwrite_a_version_dir(tmp_path):
    ws = _ws(tmp_path)
    _write_catalog(ws, _payload())
    ops.execute("derive_ontology_from_catalog", {"workspace": str(ws), "version": "cand"})
    with pytest.raises(ValueError, match="already exists"):
        ops.execute("derive_ontology_from_catalog", {"workspace": str(ws), "version": "cand"})


def test_derive_accepts_an_explicit_catalog_path(tmp_path):
    ws = _ws(tmp_path)
    ws.mkdir(parents=True)
    external = _write_catalog(tmp_path / "elsewhere", _payload())
    result = ops.execute(
        "derive_ontology_from_catalog", {"workspace": str(ws), "catalog": str(external)}
    )
    assert result["datasets"] == 5


def test_derive_surfaces_missing_catalog_as_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        ops.execute("derive_ontology_from_catalog", {"workspace": str(_ws(tmp_path))})


def test_evolution_status_reports_catalog_fingerprint(tmp_path):
    ws = _ws(tmp_path)
    _write_catalog(ws, _payload())
    status = ops.execute("evolution_status", {"workspace": str(ws)})
    assert status["catalog"]["datasets"] == 5
    assert status["catalog"]["generated_at"] == "2026-12-01T00:00:00Z"
    # the fingerprint is read-only context, not a trigger input
    assert status["check"]["evolution_due"] is False


def test_evolution_status_without_catalog_reports_none(tmp_path):
    status = ops.execute("evolution_status", {"workspace": str(_ws(tmp_path))})
    assert status["catalog"] is None


# ---- skill-text contract --------------------------------------------------


def _skill(tree: str, name: str) -> str:
    return (REPO_ROOT / "plugins" / tree / "skills" / name / "SKILL.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("tree", SKILL_TREES)
def test_build_skill_exposes_catalog_derivation(tree):
    text = _skill(tree, "build-ontology")
    assert "derive_ontology_from_catalog" in text
    assert "candidate pool" in text
    # the old blanket prohibition must not come back
    assert "must not turn physical table structure into unsupported business semantics" not in text
    assert "provisional" in text


@pytest.mark.parametrize("tree", SKILL_TREES)
def test_evolve_skill_consumes_catalog_drift(tree):
    text = _skill(tree, "evolve-ontology")
    for needle in ("missing_table", "missing_column", "drift.json", "catalog"):
        assert needle in text
    # drift is a diagnosis input, not a new trigger threshold
    assert "the trajectory/day trigger\n   thresholds are unchanged" in text.replace("\r\n", "\n")


@pytest.mark.parametrize("tree", SKILL_TREES)
def test_skills_do_not_tell_the_agent_to_build_its_own_snapshot(tree):
    text = _skill(tree, "build-ontology")
    assert "do not hand-maintain a parallel snapshot" in text