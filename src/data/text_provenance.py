"""文本摘要来源指纹与派生版本契约。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

SUMMARY_PROVENANCE_SCHEMA_VERSION = "text-summary-provenance/v1"


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_character_overview(value: object) -> object:
    if not isinstance(value, str):
        return value
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return value
    return parsed


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summary_source_fingerprint(
    *,
    current_line: str,
    dialogue_context: str,
    character_overview: object,
    summarizer_config: dict[str, Any],
    source_files: dict[str, Path] | None = None,
) -> str:
    """计算摘要输入与生产者配置的语义指纹。"""
    file_fingerprints: dict[str, str | None] = {}
    for label, path in sorted((source_files or {}).items()):
        file_fingerprints[label] = _file_sha256(path) if path.is_file() else None
    return _canonical_sha256(
        {
            "current_line": current_line,
            "dialogue_context": dialogue_context,
            "character_overview": _normalize_character_overview(character_overview),
            "summarizer_config": summarizer_config,
            "source_files": file_fingerprints,
        }
    )


def summary_provenance_payload(
    *,
    summary: dict[str, object],
    source_fingerprint: str,
    summary_bytes: bytes,
    source_files: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """生成摘要侧车；派生版本同时绑定来源与产物内容。"""
    summary_fingerprint = hashlib.sha256(summary_bytes).hexdigest()
    derived_version = "sha256:" + _canonical_sha256(
        {
            "schema_version": SUMMARY_PROVENANCE_SCHEMA_VERSION,
            "source_fingerprint": source_fingerprint,
            "summary_fingerprint": summary_fingerprint,
        }
    )
    return {
        "schema_version": SUMMARY_PROVENANCE_SCHEMA_VERSION,
        "source_fingerprint": source_fingerprint,
        "summary_fingerprint": summary_fingerprint,
        "derived_version": derived_version,
        "summary_fields": sorted(summary),
        "source_assets": {
            label: {
                "path": str(path.resolve()),
                "fingerprint": _file_sha256(path) if path.is_file() else None,
            }
            for label, path in sorted((source_files or {}).items())
        },
    }


def summary_is_current(
    *,
    summary_path: Path,
    provenance_path: Path,
    expected_source_fingerprint: str,
) -> bool:
    """摘要存在且来源、产物与派生版本均匹配时返回 True。"""
    if not summary_path.is_file() or not provenance_path.is_file():
        return False
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(provenance, dict):
        return False
    if provenance.get("schema_version") != SUMMARY_PROVENANCE_SCHEMA_VERSION:
        return False
    summary_bytes = summary_path.read_bytes()
    summary_fingerprint = hashlib.sha256(summary_bytes).hexdigest()
    if provenance.get("summary_fingerprint") != summary_fingerprint:
        return False
    if provenance.get("source_fingerprint") != expected_source_fingerprint:
        return False
    expected_derived_version = "sha256:" + _canonical_sha256(
        {
            "schema_version": SUMMARY_PROVENANCE_SCHEMA_VERSION,
            "source_fingerprint": expected_source_fingerprint,
            "summary_fingerprint": summary_fingerprint,
        }
    )
    return provenance.get("derived_version") == expected_derived_version


def summary_provenance_is_self_consistent(
    *, summary_path: Path, provenance_path: Path
) -> bool:
    """验证摘要、派生版本及侧车记录的上游资产仍相互匹配。"""
    if not summary_path.is_file() or not provenance_path.is_file():
        return False
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if (
        not isinstance(provenance, dict)
        or provenance.get("schema_version") != SUMMARY_PROVENANCE_SCHEMA_VERSION
    ):
        return False
    source_fingerprint = provenance.get("source_fingerprint")
    if not isinstance(source_fingerprint, str):
        return False
    summary_fingerprint = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    if provenance.get("summary_fingerprint") != summary_fingerprint:
        return False
    expected_derived_version = "sha256:" + _canonical_sha256(
        {
            "schema_version": SUMMARY_PROVENANCE_SCHEMA_VERSION,
            "source_fingerprint": source_fingerprint,
            "summary_fingerprint": summary_fingerprint,
        }
    )
    if provenance.get("derived_version") != expected_derived_version:
        return False
    source_assets = provenance.get("source_assets")
    if not isinstance(source_assets, dict) or not source_assets:
        return False
    for asset in source_assets.values():
        if (
            not isinstance(asset, dict)
            or not isinstance(asset.get("path"), str)
            or not isinstance(asset.get("fingerprint"), str)
        ):
            return False
        asset_path = Path(asset["path"])
        if not asset_path.is_file() or _file_sha256(asset_path) != asset["fingerprint"]:
            return False
    return True


def write_json_atomic(path: Path, payload: Any) -> None:
    """原子写入 JSON 侧车。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)
