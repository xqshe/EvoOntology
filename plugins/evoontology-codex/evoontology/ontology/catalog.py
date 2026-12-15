"""Deterministic catalog -> provisional ontology skeleton.

The builder skill starts from a normalized table catalog
(``.evoontology/metadata/table_meta.json``) rather than from live database
exploration. This module owns the *deterministic* half of that start: it reads
the snapshot and emits a five-family record set that contains only what the
snapshot proves.

Everything emitted here is **provisional**. A dataset becomes one entity Term
because a table exists, not because its business role was established; shared
primary-key columns become entity Terms because they are declared primary keys
in several datasets, not because cross-source equivalence was verified. The
builder skill treats the skeleton as a candidate pool and confirms semantics
against the workload before publishing.

No network, no database driver, no third-party import: the snapshot is the
only input, so a derivation is reproducible from the file alone.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple, Union

PathLike = Union[str, Path]

CATALOG_RELPATH = Path("metadata") / "table_meta.json"
CATALOG_SCHEMA_VERSION = 4
PROVISIONAL_BASIS = (
    "provisional structural skeleton derived from the table catalog; "
    "semantic roles require workload confirmation"
)

# A shared key must be an exact single-column primary key somewhere, appear as
# a primary-key member in at least this many datasets, and cover at least this
# many datasets overall. Flags and vectors never qualify.
KEY_EXACT_MIN = 2
KEY_COVERAGE_MIN = 3
KEY_CAP = 6

# Enum constraints are emitted only for columns shared widely enough that the
# glossary is worth retrieving at query time.
ENUM_COVERAGE_MIN = 5
ENUM_VALUE_MIN = 2
ENUM_VALUE_MAX = 6
ENUM_CAP = 3

_SKIP_DATATYPES = {None, "", "Boolean", "Vector"}
_ENUM_CONSTRAINT_VALUES = {"enum_semantics", "scope", "data_quality", "business_rule", "unit"}
_DATASET_WITHOUT_DESCRIPTION = "无表注释(仅结构性候选，语义待工作负载确认)"


def _safe(value: str) -> str:
    """Collapse a name into an id fragment; non-alphanumerics become ``_``.

    Leading underscores survive (``_id`` -> ``_id``) so a VDB ``_id`` column
    never aliases a plain ``id`` column; only trailing separators are trimmed.
    """
    text = re.sub(r"[^0-9A-Za-z_]+", "_", str(value)).rstrip("_")
    return text or "x"


class _Ids:
    """Deterministic id allocator that never emits a duplicate."""

    def __init__(self) -> None:
        self._seen: Dict[str, int] = {}

    def take(self, candidate: str) -> str:
        count = self._seen.get(candidate, 0) + 1
        self._seen[candidate] = count
        return candidate if count == 1 else f"{candidate}_{count}"


def load_catalog(workspace: PathLike, catalog: Optional[PathLike] = None) -> Dict[str, Any]:
    """Load and check the normalized catalog snapshot.

    An explicit ``catalog`` path wins; a relative one resolves against the
    workspace. The default is ``<workspace>/metadata/table_meta.json``.
    """
    root = Path(workspace).expanduser()
    if catalog is None:
        path = root / CATALOG_RELPATH
    else:
        path = Path(catalog).expanduser()
        if not path.is_absolute():
            path = root / path
    if not path.is_file():
        raise FileNotFoundError(
            f"catalog snapshot not found: {path}; generate it with "
            "`python scripts/build_table_metadata.py --sources hologres,vdb,filesystem`"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"catalog snapshot is not valid JSON: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"catalog snapshot must be a JSON object: {path}")
    version = payload.get("schema_version")
    if version != CATALOG_SCHEMA_VERSION:
        raise ValueError(
            f"catalog schema_version must be {CATALOG_SCHEMA_VERSION}, got {version!r}: {path}"
        )
    datasets = payload.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError(f"catalog snapshot has no datasets: {path}")
    return payload


def catalog_fingerprint(workspace: PathLike) -> Optional[Dict[str, Any]]:
    """Read-only catalog identity for diagnostics; ``None`` when absent.

    The fingerprint is deliberately tiny: it lets a skill notice that the
    physical catalog moved (datasets added/removed, snapshot regenerated)
    without the trigger's thresholds ever depending on it.
    """
    path = Path(workspace).expanduser() / CATALOG_RELPATH
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"path": path.as_posix(), "readable": False}
    datasets = payload.get("datasets") if isinstance(payload, dict) else None
    if not isinstance(datasets, list):
        return {"path": path.as_posix(), "readable": False}
    return {
        "path": path.as_posix(),
        "readable": True,
        "schema_version": payload.get("schema_version"),
        "generated_at": payload.get("generated_at", ""),
        "datasets": len(datasets),
    }


def _iter_leaves(fields: Iterable[dict], prefix: str = "") -> Iterator[Tuple[str, dict]]:
    """Yield ``(dotted_path, leaf_field)`` for every leaf in a fields tree."""
    for item in fields or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "")
        if not name:
            continue
        path = f"{prefix}{name}"
        nested = item.get("fields")
        if isinstance(nested, list) and nested:
            yield from _iter_leaves(nested, f"{path}.")
        else:
            yield path, item


def _dataset_facts(dataset: dict) -> Dict[str, Any]:
    leaves = list(_iter_leaves(dataset.get("fields") or []))
    pk = [str(k) for k in (dataset.get("primary_key") or []) if str(k)]
    return {
        "leaves": leaves,
        "leaf_names": {name for name, _ in leaves},
        "primary_key": pk,
        "source_type": str(dataset.get("source_type") or ""),
        "source": str(dataset.get("source") or ""),
        "indexes": [str(i.get("type") or "") for i in (dataset.get("indexes") or []) if isinstance(i, dict)],
    }


def _fact_line(name: str, facts: Dict[str, Any]) -> str:
    parts = [
        f"source_type={facts['source_type']}",
        f"leaves={len(facts['leaves'])}",
        f"primary_key={facts['primary_key'] or '未声明'}",
    ]
    if facts["indexes"]:
        parts.append("indexes=" + "/".join(facts["indexes"]))
    if name:
        parts.append(f"name={name}")
    return "; ".join(parts)


def _key_stats(datasets: List[dict]) -> Dict[str, Dict[str, Any]]:
    """Per column name: coverage, exact-PK datasets, PK-member datasets, datatype."""
    stats: Dict[str, Dict[str, Any]] = {}
    for dataset in datasets:
        facts = _dataset_facts(dataset)
        pk = facts["primary_key"]
        for name in facts["leaf_names"]:
            entry = stats.setdefault(
                name, {"coverage": 0, "exact": [], "member": [], "datatype": None, "field": None}
            )
            entry["coverage"] += 1
        for name, field in facts["leaves"]:
            entry = stats.setdefault(
                name, {"coverage": 0, "exact": [], "member": [], "datatype": None, "field": None}
            )
            if entry["field"] is None:
                entry["field"] = field
                entry["datatype"] = field.get("datatype")
        for key in pk:
            entry = stats.setdefault(
                key, {"coverage": 0, "exact": [], "member": [], "datatype": None, "field": None}
            )
            entry["member"].append(str(dataset.get("name") or ""))
            if pk == [key]:
                entry["exact"].append(str(dataset.get("name") or ""))
    return stats


def _shared_keys(stats: Dict[str, Dict[str, Any]]) -> List[Tuple[str, Dict[str, Any]]]:
    selected = [
        (name, entry)
        for name, entry in stats.items()
        if len(entry["exact"]) >= KEY_EXACT_MIN
        and entry["coverage"] >= KEY_COVERAGE_MIN
        and entry["datatype"] not in _SKIP_DATATYPES
    ]
    selected.sort(key=lambda item: (-item[1]["coverage"], item[0]))
    return selected[:KEY_CAP]


def _enum_candidates(
    stats: Dict[str, Dict[str, Any]], key_names: set
) -> List[Tuple[str, Dict[str, Any]]]:
    rows = []
    for name, entry in stats.items():
        field = entry["field"] or {}
        gloss = field.get("enum_values") or []
        if (
            name in key_names
            or entry["coverage"] < ENUM_COVERAGE_MIN
            or entry["datatype"] in _SKIP_DATATYPES
            or not (ENUM_VALUE_MIN <= len(gloss) <= ENUM_VALUE_MAX)
        ):
            continue
        rows.append((name, entry))
    rows.sort(key=lambda item: (-item[1]["coverage"], item[0]))
    return rows[:ENUM_CAP]


def _gloss_text(field: dict) -> str:
    """List the sampled values verbatim; labels stay in the column comment."""
    values = [
        str(item.get("value"))
        for item in field.get("enum_values") or []
        if isinstance(item, dict) and item.get("value") is not None
    ]
    return "/".join(values)


def _first_of(names: Iterable[str]) -> str:
    ordered = sorted(name for name in names if name)
    return ordered[0] if ordered else ""


def derive_skeleton(payload: Dict[str, Any]) -> Dict[str, List[dict]]:
    """Derive the five-family provisional skeleton from a catalog payload."""
    datasets = [d for d in payload.get("datasets") or [] if isinstance(d, dict)]
    timestamp = str(payload.get("generated_at") or "")
    ids = _Ids()
    evidence: List[dict] = []
    terms: List[dict] = []
    mappings: List[dict] = []
    relations: List[dict] = []
    constraints: List[dict] = []

    by_name = {str(d.get("name") or ""): d for d in datasets}
    facts_by_name = {name: _dataset_facts(d) for name, d in by_name.items()}
    # dataset name -> the evidence id actually allocated for it, so constraints
    # reference real records instead of re-deriving an id that may have deduped.
    dataset_ev: Dict[str, str] = {}
    # dataset name -> allocated dataset Term id (the allocator may dedupe).
    dataset_term: Dict[str, str] = {}

    # One entity Term + one dataset-grain Mapping + one Evidence per dataset.
    for name in sorted(by_name):
        dataset = by_name[name]
        facts = facts_by_name[name]
        term_id = ids.take(f"term_ds_{_safe(name)}")
        dataset_term[name] = term_id
        mapping_id = ids.take(f"map_ds_{_safe(name)}")
        ev_id = ids.take(f"ev_cat_{_safe(name)}")
        dataset_ev[name] = ev_id
        evidence.append(
            {
                "id": ev_id,
                "source": facts["source"] or facts["source_type"],
                "query": f"read dataset entry {name} from {CATALOG_RELPATH.as_posix()}",
                "result": _fact_line(name, facts),
                "validation_method": f"catalog snapshot read (schema_version {CATALOG_SCHEMA_VERSION})",
                "timestamp": timestamp,
            }
        )
        terms.append(
            {
                "id": term_id,
                "name": name,
                "type": "entity",
                "definition": str(dataset.get("description") or _DATASET_WITHOUT_DESCRIPTION),
                "scope": facts["source"] or facts["source_type"],
                "aliases": [],
                "evidence": [ev_id],
            }
        )
        pk = facts["primary_key"]
        grain = f"一行 = ({', '.join(pk)})" if pk else "一行粒度未声明(无主键)"
        mappings.append(
            {
                "id": mapping_id,
                "term_id": term_id,
                "database_source": facts["source"] or facts["source_type"],
                "table": name,
                "column": ", ".join(pk) if pk else "*",
                "semantic_filter": "",
                "aggregation_semantics": "",
                "grain": grain,
                "validation": _fact_line("", facts),
                "evidence_refs": [ev_id],
                "confidence": "low",
            }
        )

    # Shared primary-key columns become entity Terms; their do-no-harm edge is
    # an `association` to every dataset where the column is the sole PK.
    stats = _key_stats(datasets)
    shared = _shared_keys(stats)
    key_names = {name for name, _ in shared}
    for key, entry in shared:
        term_id = ids.take(f"term_key_{_safe(key)}")
        ev_id = ids.take(f"ev_cat_key_{_safe(key)}")
        exact = sorted(set(entry["exact"]))
        member = sorted(set(entry["member"]))
        evidence.append(
            {
                "id": ev_id,
                "source": "catalog snapshot",
                "query": (
                    f"count datasets declaring {key} in primary_key "
                    f"from {CATALOG_RELPATH.as_posix()}"
                ),
                "result": (
                    f"coverage={entry['coverage']} datasets; "
                    f"exact_single_column_pk={len(exact)} ({', '.join(exact[:6])}); "
                    f"pk_member={len(member)}"
                ),
                "validation_method": f"catalog snapshot read (schema_version {CATALOG_SCHEMA_VERSION})",
                "timestamp": timestamp,
            }
        )
        terms.append(
            {
                "id": term_id,
                "name": key,
                "type": "entity",
                "definition": (
                    f"主键列 {key}：在 {len(exact)} 张数据集中是单列主键，"
                    f"是 {len(member)} 张数据集主键的成员，覆盖 {entry['coverage']} 张数据集。"
                    "跨源是否同一实体未经校验。"
                ),
                "scope": "按列名与主键声明聚合，仅限本目录快照",
                "aliases": [],
                "evidence": [ev_id],
            }
        )
        for dataset_name in exact:
            dataset_facts = facts_by_name[dataset_name]
            relations.append(
                {
                    "id": ids.take(f"rel_{_safe(key)}_{_safe(dataset_name)}"),
                    "source": term_id,
                    "relation_type": "association",
                    "target": dataset_term[dataset_name],
                    "connection_condition": f"{dataset_name}.primary_key = [{key}]",
                    "description": (
                        f"{dataset_name} 以 {key} 为单列主键；"
                        "该关系只声明结构归一，不声明业务等价。"
                    ),
                    "evidence": [ev_id, dataset_ev[dataset_name]],
                }
            )

    # Tombstone scope rule: only when a leaf description states it verbatim.
    tombstone = {
        name: field
        for name, facts in facts_by_name.items()
        for path, field in facts["leaves"]
        if path.split(".")[-1] == "is_holo_deleted"
    }
    tombstone_desc = next(
        (
            str(field.get("description") or "").strip()
            for _name, field in sorted(tombstone.items())
            if str(field.get("description") or "").strip()
        ),
        "",
    )
    if tombstone_desc and len(tombstone) >= 2:
        target_name = _first_of(tombstone)
        constraints.append(
            {
                "id": ids.take("con_tombstone_scope"),
                "target": dataset_term[target_name],
                "constraint_type": "scope",
                "trigger_keywords": ["删除", "墓碑", "有效", "is_holo_deleted", "软删除"],
                "severity": "block",
                "scope": f"{len(tombstone)} 张数据集含 is_holo_deleted 列",
                "confidence": "high",
                "description": f"列注释原文：{tombstone_desc}",
                "evidence": [dataset_ev[target_name]],
            }
        )

    # Enum glossary constraints on widely shared, non-key columns.
    for name, entry in _enum_candidates(stats, key_names):
        field = entry["field"] or {}
        holders = sorted(
            dataset_name
            for dataset_name, facts in facts_by_name.items()
            if name in facts["leaf_names"]
        )
        target_name = _first_of(holders)
        if not target_name:
            continue
        ev_id = dataset_ev[target_name]
        gloss = _gloss_text(field)
        constraints.append(
            {
                "id": ids.take(f"con_enum_{_safe(name)}"),
                "target": dataset_term[target_name],
                "constraint_type": "enum_semantics",
                "trigger_keywords": [name, *[str(i.get("value")) for i in field.get("enum_values") or [] if isinstance(i, dict) and i.get("value") is not None][:3]],
                "severity": "warn",
                "scope": f"{entry['coverage']} 张数据集共享列 {name}",
                "confidence": "medium",
                "description": (
                    f"{name}: {str(field.get('description') or '').strip()}；取值 {gloss}"
                ),
                "evidence": [ev_id],
            }
        )

    # Unit rule: one dataset concentrates the most 万元 columns; record it once.
    unit_counts: Dict[str, List[str]] = {}
    for dataset_name, facts in facts_by_name.items():
        columns = [
            path.split(".")[-1]
            for path, field in facts["leaves"]
            if "万元" in str(field.get("description") or "")
        ]
        if columns:
            unit_counts[dataset_name] = sorted(columns)
    if unit_counts:
        target_name = sorted(unit_counts, key=lambda n: (-len(unit_counts[n]), n))[0]
        columns = unit_counts[target_name]
        samples = [
            str(field.get("description") or "")
            for path, field in facts_by_name[target_name]["leaves"]
            if path.split(".")[-1] in columns[:3]
        ]
        ev_id = dataset_ev[target_name]
        constraints.append(
            {
                "id": ids.take("con_unit_wan"),
                "target": dataset_term[target_name],
                "constraint_type": "unit",
                "trigger_keywords": ["万元", "金额", "单位"],
                "severity": "warn",
                "scope": f"{target_name} 的 {len(columns)} 个金额列标注单位为万元",
                "confidence": "high",
                "description": (
                    f"列注释含「万元」的列: {', '.join(columns[:8])}"
                    + (f" 等 {len(columns)} 列" if len(columns) > 8 else "")
                    + (f"；示例原文: {' | '.join(samples)}" if samples else "")
                ),
                "evidence": [ev_id],
            }
        )

    return {
        "terms": terms,
        "mappings": mappings,
        "relations": relations,
        "constraints": constraints,
        "evidence": evidence,
    }


def skeleton_summary(skeleton: Dict[str, List[dict]]) -> Dict[str, int]:
    """Count each family; used by the MCP operation's response."""
    return {family: len(skeleton.get(family) or []) for family in
            ("terms", "mappings", "relations", "constraints", "evidence")}