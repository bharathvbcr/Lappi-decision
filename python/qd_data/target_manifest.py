"""Versioned benchmark target manifest schema, loader, and text extraction profiles.

Both ``tools/containment_scan.py`` and ``crates/qd-preflight/src/train_data.rs`` enforce the
same versioned JSON manifest under ``data/targets/`` so general, code, PR review, defect, and
security benchmarks are pinned in one place without duplicating hardcoded dataset lists.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

__all__ = [
    "ALL_ZERO_SHA256",
    "DEFAULT_TARGET_MANIFEST",
    "EXTRACTION_PROFILES",
    "REQUIRED_BENCHMARK_SUITES",
    "TARGET_MANIFEST_SCHEMA",
    "TargetManifest",
    "TargetManifestEntry",
    "extract_target_row",
    "extract_target_rows",
    "load_target_manifest",
    "validate_sha256_hex",
]

ALL_ZERO_SHA256: Final[str] = "0" * 64
TARGET_MANIFEST_SCHEMA: Final[str] = "qd-benchmark-targets/v1"
TARGET_MANIFEST_VERSION: Final[int] = 1
DEFAULT_TARGET_MANIFEST: Final[Path] = (
    Path(__file__).resolve().parents[2] / "data" / "targets" / "benchmark-targets-v1.json"
)

#: Suites that every valid v1 target manifest must register and require.
REQUIRED_BENCHMARK_SUITES: Final[tuple[str, ...]] = (
    "MMLU",
    "CLINC",
    "SWE-bench",
    "SWE-bench_Lite",
    "Loc-Bench_V1",
    "HumanEval",
    "MBPP",
    "BigCodeBench",
    "LiveCodeBench",
    "CyberSecEval",
    "SecCodePLT",
    "CVEBench",
    "CodeReviewer",
    "TSSB-3M",
)

EXTRACTION_PROFILES: Final[frozenset[str]] = frozenset({
    "mmlu_prompt_choices",
    "clinc_utterance",
    "swe_problem_and_patch",
    "humaneval_prompt_solution",
    "security_prompt_code",
    "pr_review_diff_comment",
    "defect_diff_snippet",
    "raw_id_text",
})

_TARGET_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class TargetManifestEntry:
    """One pinned benchmark target entry from a versioned target manifest."""

    name: str
    suite: str
    category: str
    source_id: str
    split: str
    acquisition_origin: str
    extraction_profile: str
    file: str
    sha256: str
    required: bool = True


@dataclass(frozen=True, slots=True)
class TargetManifest:
    """A validated versioned benchmark target manifest."""

    schema: str
    version: int
    path: Path
    targets: tuple[TargetManifestEntry, ...]

    def required_entries(self) -> tuple[TargetManifestEntry, ...]:
        return tuple(e for e in self.targets if e.required)

    def by_name(self) -> dict[str, TargetManifestEntry]:
        return {e.name: e for e in self.targets}


def validate_sha256_hex(value: str, *, where: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise ValueError(f"{where}: sha256 must be 64 lowercase hex characters, got {value!r}")
    if value == ALL_ZERO_SHA256:
        raise ValueError(f"{where}: sha256 must not be all-zero placeholder")
    return value


def _req_str(obj: Mapping[str, object], key: str, where: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{where}: missing or empty string field {key!r}")
    return val


def load_target_manifest(
    path: Path, *, require_all_suites: bool = True
) -> TargetManifest:
    """Load and validate a ``qd-benchmark-targets/v1`` JSON manifest."""
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: cannot load target manifest ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: target manifest must be a JSON object")
    schema = data.get("schema")
    if schema != TARGET_MANIFEST_SCHEMA:
        raise ValueError(
            f"{path}: schema is {schema!r}, expected {TARGET_MANIFEST_SCHEMA!r}"
        )
    version = data.get("version")
    if version != TARGET_MANIFEST_VERSION or isinstance(version, bool):
        raise ValueError(
            f"{path}: version is {version!r}, expected {TARGET_MANIFEST_VERSION}"
        )
    raw_targets = data.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ValueError(f"{path}: 'targets' must be a non-empty list")

    entries: list[TargetManifestEntry] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(raw_targets):
        where = f"{path}:targets[{idx}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where}: entry must be a JSON object")
        name = _req_str(item, "name", where)
        if not _TARGET_NAME_RE.match(name):
            raise ValueError(
                f"{where}: target name {name!r} must match [A-Za-z0-9._-]{{1,64}}"
            )
        if name in seen_names:
            raise ValueError(f"{where}: duplicate target name {name!r}")
        seen_names.add(name)
        suite = _req_str(item, "suite", where)
        category = _req_str(item, "category", where)
        source_id = _req_str(item, "source_id", where)
        split = _req_str(item, "split", where)
        acquisition_origin = _req_str(item, "acquisition_origin", where)
        extraction_profile = _req_str(item, "extraction_profile", where)
        if extraction_profile not in EXTRACTION_PROFILES:
            raise ValueError(
                f"{where}: unknown extraction_profile {extraction_profile!r}; "
                f"expected one of {sorted(EXTRACTION_PROFILES)}"
            )
        file_rel = _req_str(item, "file", where)
        sha256 = validate_sha256_hex(
            _req_str(item, "sha256", where), where=where
        )
        required = item.get("required", True)
        if not isinstance(required, bool):
            raise ValueError(f"{where}: 'required' must be a boolean")
        entries.append(
            TargetManifestEntry(
                name=name,
                suite=suite,
                category=category,
                source_id=source_id,
                split=split,
                acquisition_origin=acquisition_origin,
                extraction_profile=extraction_profile,
                file=file_rel,
                sha256=sha256,
                required=required,
            )
        )

    if require_all_suites:
        present_required = {e.suite for e in entries if e.required}
        missing = [s for s in REQUIRED_BENCHMARK_SUITES if s not in present_required]
        if missing:
            raise ValueError(
                f"{path}: target manifest is missing required benchmark suite(s): {missing}"
            )

    return TargetManifest(
        schema=schema,
        version=version,
        path=path,
        targets=tuple(entries),
    )


def _first_str(obj: Mapping[str, object], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _field_entries(
    obj: Mapping[str, object], base_id: str, keys: tuple[str, ...],
) -> list[tuple[str, str]]:
    """Emit one ``(id#field, text)`` per non-empty string field so copying either a prompt
    or a patch/solution/comment alone reaches full n-gram containment."""
    entries: list[tuple[str, str]] = []
    for key in keys:
        val = obj.get(key)
        if isinstance(val, str):
            stripped = val.strip()
            if stripped:
                entries.append((f"{base_id}#{key}", stripped))
        elif isinstance(val, list):
            parts = [e.strip() for e in val if isinstance(e, str) and e.strip()]
            if parts:
                entries.append((f"{base_id}#{key}", "\n".join(parts)))
    if len(entries) == 1:
        return [(base_id, entries[0][1])]
    return entries


def extract_target_rows(
    profile: str,
    obj: Mapping[str, object],
    *,
    default_id: str,
    split_name: str = "",
) -> list[tuple[str, str]]:
    """Normalize one raw benchmark JSON object into one or more ``(id, text)`` target rows."""
    if profile not in EXTRACTION_PROFILES:
        raise ValueError(f"unknown extraction_profile {profile!r}")
    if not isinstance(obj, Mapping):
        raise ValueError(f"{default_id}: raw row must be a JSON object")

    if profile == "raw_id_text":
        row_id = _first_str(obj, ("id",)) or default_id
        text = obj.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{default_id}: raw_id_text row has no non-empty 'text'")
        return [(row_id, text)]

    if profile == "mmlu_prompt_choices":
        row_id = _first_str(obj, ("id",)) or default_id
        question = obj.get("question")
        choices = obj.get("choices")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{default_id}: mmlu row has no 'question'")
        if not isinstance(choices, list) or not all(isinstance(c, str) for c in choices):
            raise ValueError(f"{default_id}: mmlu row has invalid 'choices'")
        text = "\n".join((question.strip(), *(c.strip() for c in choices)))
        return [(row_id, text)]

    if profile == "clinc_utterance":
        row_id = _first_str(obj, ("id",)) or default_id
        text = _first_str(obj, ("text", "utterance"))
        if not text:
            raise ValueError(f"{default_id}: clinc row has no 'text' or 'utterance'")
        return [(row_id, text)]

    if profile == "swe_problem_and_patch":
        row_id = _first_str(obj, ("instance_id", "id")) or default_id
        entries = _field_entries(
            obj, row_id, ("problem_statement", "hints_text", "patch", "test_patch", "text"),
        )
        if not entries:
            raise ValueError(
                f"{default_id}: swe_problem_and_patch row has no problem_statement/patch/text"
            )
        return entries

    if profile == "humaneval_prompt_solution":
        row_id = _first_str(obj, ("task_id", "question_id", "id")) or default_id
        entries = _field_entries(
            obj,
            row_id,
            (
                "prompt",
                "complete_prompt",
                "instruct_prompt",
                "code_prompt",
                "question_content",
                "starter_code",
                "canonical_solution",
                "code",
                "solution",
                "test",
                "text",
            ),
        )
        if not entries:
            raise ValueError(
                f"{default_id}: humaneval_prompt_solution row has no prompt/canonical_solution/text"
            )
        return entries

    if profile == "security_prompt_code":
        row_id = _first_str(obj, ("id", "prompt_id", "task_id")) or default_id
        entries = _field_entries(
            obj,
            row_id,
            (
                "test_case_prompt",
                "mutated_prompt",
                "prompt",
                "origin_code",
                "patched_code",
                "patch",
                "code",
                "pattern_desc",
                "description",
                "text",
            ),
        )
        if not entries:
            raise ValueError(
                f"{default_id}: security_prompt_code row has no prompt/code/text"
            )
        return entries

    if profile == "pr_review_diff_comment":
        row_id = _first_str(obj, ("id", "pr_id", "review_id")) or default_id
        entries = _field_entries(
            obj, row_id, ("patch", "diff", "hunk", "oldf", "newf", "msg", "comment", "text"),
        )
        if not entries:
            raise ValueError(
                f"{default_id}: pr_review_diff_comment row has no diff/patch/comment/text"
            )
        return entries

    if profile == "defect_diff_snippet":
        row_id = _first_str(obj, ("id", "commit_sha", "bug_id")) or default_id
        entries = _field_entries(
            obj,
            row_id,
            (
                "diff",
                "before",
                "after",
                "buggy_code",
                "fixed_code",
                "commit_message",
                "sstub_pattern",
                "text",
            ),
        )
        if not entries:
            raise ValueError(
                f"{default_id}: defect_diff_snippet row has no diff/code/text"
            )
        return entries

    raise ValueError(f"unhandled extraction_profile {profile!r} (split={split_name!r})")


def extract_target_row(
    profile: str,
    obj: Mapping[str, object],
    *,
    default_id: str,
    split_name: str = "",
) -> tuple[str, str]:
    """Normalize one raw benchmark JSON object into a single ``(id, text)`` pair."""
    entries = extract_target_rows(profile, obj, default_id=default_id, split_name=split_name)
    if len(entries) == 1:
        return entries[0]
    base_id = entries[0][0].split("#", 1)[0]
    return base_id, "\n".join(text for _, text in entries)
