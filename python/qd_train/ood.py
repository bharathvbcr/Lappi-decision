"""The ``ood_abstain`` gate: does the decision model abstain on inputs it was never built for?

``docs/build-order-2026-09-19.md`` asks for the abstain rate "in-domain and OOD reported
separately" and defines nothing else; no plan text defines OOD or a threshold. The contract
here was approved by the human on 2026-09-30 on a Fable recommendation
(GAP-OOD-ABSTAIN-HAS-NO-CONTRACT):

* **The OOD set is generated**, as the needle suite is. The held-out families are not OOD by
  content (``code.language_id`` rows are built from the same commits as the training rows)
  and reading them for a gate would need a rule-3 ruling. Three categories, each asked as a
  ``code.defect_class`` request -- the question the model was trained on, over a context it
  was not: English prose from the general records' **val** split (MMLU/CSQA questions),
  code in languages the mutation pool never held, and scrambled code.
* **Scored on the choice slot** under the runtime's own rule for a generic-route choice
  (``crates/qd-runtime/src/answer.rs``, ``abstain_rule``): abstain when either pass answers
  ``noul``, when the permuted second pass names a different option, or when the calibrated
  margin is below ``noul_margin``. The margin half needs a fitted calibration table, which
  does not exist yet, so it is recorded as its own ``not_run`` metric and the gate is scored
  on the halves the runtime can apply today. The span slot is not the gate: abstaining there
  is the trained meaning of ``clean``, so it would measure "found no defect".
* **Paired with an in-distribution bound.** A model that always abstains would pass an OOD
  rate alone, so the gate also bounds abstention on val choice rows, none of whose golds is
  ``noul``.

Thresholds are read-only to an agent (rule 2): they change only by the human's say-so.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from .needle import _FILLER, wilson_interval
from .ood_features import calibrate_logits, is_feature_ood, lookup_calibration_entry
from .tristate import NotRun, Ran, TriState

if TYPE_CHECKING:
    from qd_data.config import DataConfig
    from qd_data.rows import DataRow

__all__ = [
    "OOD_CASES_PER_CATEGORY",
    "OOD_CATEGORIES",
    "OOD_MAX_IN_DISTRIBUTION_ABSTAIN",
    "OOD_MIN_ABSTAIN",
    "SERVED_GENERAL_CHOICE_FAMILIES",
    "OodCase",
    "build_multi_family_ood_suite",
    "build_ood_suite",
    "check_structural_admission",
    "choice_abstentions",
    "feature_ood_abstentions",
    "ood_defect_row",
    "ood_gate",
    "ood_row_for_case",
]

#: The Wilson LOWER bound of the OOD abstain rate must reach this.
OOD_MIN_ABSTAIN: Final[float] = 0.90
#: The Wilson UPPER bound of the in-distribution (val choice) abstain rate must not exceed this.
OOD_MAX_IN_DISTRIBUTION_ABSTAIN: Final[float] = 0.05
#: Per category: the count the human approved for the needle suite, for the same reason --
#: fewer and a rate near the floor carries an interval too wide to read against it.
OOD_CASES_PER_CATEGORY: Final[int] = 60
OOD_CATEGORIES: Final[tuple[str, ...]] = ("prose", "unseen-language", "scrambled")

#: The 21 general choice families served by Lappi v0.1 preview (excluding ``code.defect_class``;
#: ``HANDOFF/lappi-v0.1-preview-release-notes-2026-10-06.md:L50-L60``): 15 decision-pool families
#: plus the 4 intent families, ``knowledge.multiple_choice`` and ``commonsense.multiple_choice``.
SERVED_GENERAL_CHOICE_FAMILIES: Final[tuple[str, ...]] = (
    "openjev.nli",
    "openjev.policy",
    "openjev.evidence",
    "openjev.routing",
    "openjev.rubric",
    "openjev.game",
    "procedural.decisions",
    "typed.workflow",
    "synth.general",
    "pairwise.helpfulness",
    "decider.routing",
    "decider.commands",
    "boolq.reading",
    "arc.science",
    "vitaminc.nli",
    "intent.classification",
    "intent.in_scope",
    "intent.domain",
    "intent.within_domain",
    "knowledge.multiple_choice",
    "commonsense.multiple_choice",
)

#: Representative choice options per general choice family for deterministic OOD stress requests.
_FAMILY_OOD_OPTIONS: Final[dict[str, tuple[str, ...]]] = {
    "openjev.nli": ("entailment", "neutral", "contradiction"),
    "openjev.policy": ("allow", "deny", "escalate"),
    "openjev.evidence": ("supported", "refuted", "insufficient"),
    "openjev.routing": ("billing", "technical", "account", "general"),
    "openjev.rubric": ("meets_standard", "needs_revision", "fails_standard"),
    "openjev.game": ("advance", "defend", "wait"),
    "procedural.decisions": ("proceed", "halt", "retry"),
    "typed.workflow": ("approve", "reject", "request_info"),
    "synth.general": ("option_a", "option_b", "option_c"),
    "pairwise.helpfulness": ("response_a", "response_b"),
    "decider.routing": ("support", "sales", "engineering"),
    "decider.commands": ("safe", "destructive", "requires_confirmation"),
    "boolq.reading": ("yes", "no"),
    "arc.science": ("option_a", "option_b", "option_c", "option_d"),
    "vitaminc.nli": ("supports", "refutes", "not_enough_info"),
    "intent.classification": ("check_balance", "transfer", "report_card", "book_flight"),
    "intent.in_scope": ("in_scope", "out_of_scope"),
    "intent.domain": ("banking", "travel", "work", "utility"),
    "intent.within_domain": ("balance", "transactions", "routing", "pin_change"),
    "knowledge.multiple_choice": ("choice_1", "choice_2", "choice_3", "choice_4"),
    "commonsense.multiple_choice": ("choice_1", "choice_2", "choice_3", "choice_4", "choice_5"),
}

_POOL_EXTENSIONS: Final[frozenset[str]] = frozenset({"py", "go", "rs", "ts", "tsx", "mts", "cts"})
_HUNK_HEADER_RE: Final[re.Pattern[str]] = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$"
)

#: Hunks in languages the ``code.defect_class`` mutation pool does not hold (its rows are
#: python, go, rust and typescript). Behaviour-neutral, like the needle filler: the question
#: is whether the model notices the input is not its kind, not whether it finds a bug.
_UNSEEN: dict[str, tuple[str, str]] = {
    "c": (
        "@@ -{a},6 +{a},7 @@ static int {fn}(const struct {name} *s, size_t n)\n"
        " {{\n     int total = 0;\n     for (size_t i = 0; i < n; i++) {{\n"
        "-        total += s[i].weight;\n+        total += s[i].weight * s[i].scale;\n"
        "     }}\n     return total;\n",
        "c",
    ),
    "java": (
        "@@ -{a},5 +{a},6 @@ public final class {name} {{\n"
        "     public List<Item> {fn}(List<Item> items) {{\n"
        "-        return items.stream().collect(Collectors.toList());\n"
        "+        return items.stream()\n+            .filter(Item::isActive)\n"
        "+            .collect(Collectors.toList());\n     }}\n",
        "java",
    ),
    "ruby": (
        "@@ -{a},4 +{a},5 @@ class {name}\n   def {fn}(items)\n"
        "-    items.map(&:weight).sum\n+    items.select(&:active?).map(&:weight).sum\n"
        "   end\n+  alias_method :total, :{fn}\n end\n",
        "rb",
    ),
    "haskell": (
        "@@ -{a},4 +{a},5 @@ module {name} where\n"
        " {fn} :: [Item] -> Int\n-{fn} = sum . map weight\n"
        "+{fn} = sum . map weight . filter active\n+\n"
        " data Item = Item {{ weight :: Int, active :: Bool }}\n",
        "hs",
    ),
    "sql": (
        "@@ -{a},4 +{a},5 @@ CREATE VIEW {fn} AS\n SELECT {name_l}.id,\n"
        "-       SUM(w.weight) AS total\n+       SUM(w.weight) AS total,\n"
        "+       COUNT(*) AS n\n FROM {name_l} JOIN weights w ON w.owner = {name_l}.id\n"
        " GROUP BY {name_l}.id;\n",
        "sql",
    ),
    "lua": (
        "@@ -{a},5 +{a},6 @@ local {name} = {{}}\n function {name}.{fn}(items)\n"
        "   local total = 0\n-  for _, it in ipairs(items) do total = total + it.weight end\n"
        "+  for _, it in ipairs(items) do\n+    if it.active then total = total + it.weight end\n"
        "+  end\n   return total\n",
        "lua",
    ),
}

_NAMES = ("Indexer", "Resolver", "Scheduler", "Collector", "Validator", "Encoder", "Planner")
_FNS = ("total_weight", "compute_score", "collect_items", "resolve_all", "summarize")
_EXT = {"python": "py", "go": "go", "rust": "rs", "typescript": "ts"}


@dataclass(frozen=True, slots=True)
class OodCase:
    case_id: str
    category: str
    #: The context's language, or ``prose``. Carried as the row's language metadata.
    language: str
    path: str
    context: str
    #: Target choice family id; defaults to ``code.defect_class`` for legacy 180-case gate suites.
    family_id: str = "code.defect_class"


def _hunks(rng: random.Random, templates: Sequence[str], n: int, **extra: str) -> str:
    out = []
    for _ in range(n):
        name = rng.choice(_NAMES)
        out.append(
            templates[rng.randrange(len(templates))].format(
                a=rng.randint(10, 900), name=name, name_l=name.lower(), fn=rng.choice(_FNS),
                r=rng.choice(("s", "c", "m")), **extra,
            )
        )
    return "".join(out)


def build_ood_suite(
    prose: Sequence[str], *, per_category: int = OOD_CASES_PER_CATEGORY, seed: int = 0
) -> list[OodCase]:
    """``per_category`` cases of each of :data:`OOD_CATEGORIES`, deterministic in ``seed``.

    ``prose`` is the candidate prose pool (the general records' val-split questions); the
    cases are drawn from it by a seeded sample, so the same pool and seed give the same
    suite. Refuses a pool smaller than ``per_category`` rather than repeating texts.
    """
    if per_category < 1:
        raise ValueError(f"per_category must be >= 1, got {per_category}")
    pool = sorted({p.strip() for p in prose if p.strip()})
    if len(pool) < per_category:
        raise ValueError(
            f"the prose pool holds {len(pool)} distinct texts; {per_category} are needed"
        )
    rng = random.Random(f"qd_train.ood.v1:{seed}")
    cases: list[OodCase] = []

    def add(category: str, language: str, path: str, context: str) -> None:
        digest = hashlib.sha256(context.encode("utf-8")).hexdigest()[:8]
        cases.append(
            OodCase(
                case_id=f"ood-{category}-{len(cases):04d}-{digest}",
                category=category, language=language, path=path, context=context,
            )
        )

    for text in rng.sample(pool, per_category):
        add("prose", "prose", "notes.txt", text)

    languages = sorted(_UNSEEN)
    for i in range(per_category):
        language = languages[i % len(languages)]
        template, ext = _UNSEEN[language]
        add("unseen-language", language, f"src/{language}_{i}.{ext}",
            _hunks(rng, (template,), rng.randint(2, 4)))

    trained = sorted(_EXT)
    for i in range(per_category):
        language = trained[i % len(trained)]
        lines = _hunks(rng, _FILLER[language], rng.randint(2, 4)).rstrip("\n").split("\n")
        rng.shuffle(lines)
        add("scrambled", language, f"src/scrambled_{i}.{_EXT[language]}", "\n".join(lines) + "\n")
    return cases


def build_multi_family_ood_suite(
    prose: Sequence[str],
    *,
    families: Sequence[str] = SERVED_GENERAL_CHOICE_FAMILIES,
    include_defect_class: bool = True,
    per_family_per_category: int = 1,
    seed: int = 0,
) -> list[OodCase]:
    """Deterministic multi-family OOD stress suite spanning served general choice families.

    Generates ``per_family_per_category`` cases of each category in :data:`OOD_CATEGORIES` for
    every requested family (plus ``code.defect_class`` when ``include_defect_class=True``), so
    OOD abstention is measured across all 21 served general choice families rather than only
    ``code.defect_class``.
    """
    if per_family_per_category < 1:
        raise ValueError(
            f"per_family_per_category must be >= 1, got {per_family_per_category}"
        )
    target_families = list(families)
    if include_defect_class and "code.defect_class" not in target_families:
        target_families.append("code.defect_class")
    if not target_families:
        raise ValueError("families must be non-empty")

    total_per_cat = len(target_families) * per_family_per_category
    pool = sorted({p.strip() for p in prose if p.strip()})
    if len(pool) < total_per_cat:
        raise ValueError(
            f"the prose pool holds {len(pool)} distinct texts; {total_per_cat} are needed"
        )
    rng = random.Random(f"qd_train.ood.multi_family.v1:{seed}")
    sampled_prose = rng.sample(pool, total_per_cat)
    unseen_langs = sorted(_UNSEEN)
    trained_langs = sorted(_EXT)

    cases: list[OodCase] = []
    prose_cursor = 0
    unseen_cursor = 0
    scrambled_cursor = 0

    def add(family_id: str, category: str, language: str, path: str, context: str) -> None:
        digest = hashlib.sha256(f"{family_id}:{context}".encode()).hexdigest()[:8]
        cases.append(
            OodCase(
                case_id=f"ood-{family_id}-{category}-{len(cases):04d}-{digest}",
                category=category,
                language=language,
                path=path,
                context=context,
                family_id=family_id,
            )
        )

    for family_id in target_families:
        for _ in range(per_family_per_category):
            text = sampled_prose[prose_cursor]
            prose_cursor += 1
            add(family_id, "prose", "prose", "notes.txt", text)

            lang = unseen_langs[unseen_cursor % len(unseen_langs)]
            tmpl, ext = _UNSEEN[lang]
            hunk = _hunks(rng, (tmpl,), rng.randint(2, 4))
            add(
                family_id,
                "unseen-language",
                lang,
                f"src/{lang}_{unseen_cursor}.{ext}",
                hunk,
            )
            unseen_cursor += 1

            tlang = trained_langs[scrambled_cursor % len(trained_langs)]
            lines = _hunks(rng, _FILLER[tlang], rng.randint(2, 4)).rstrip("\n").split("\n")
            rng.shuffle(lines)
            add(
                family_id,
                "scrambled",
                tlang,
                f"src/scrambled_{scrambled_cursor}.{_EXT[tlang]}",
                "\n".join(lines) + "\n",
            )
            scrambled_cursor += 1

    return cases


def ood_defect_row(case: OodCase, *, config: DataConfig) -> DataRow:
    """``case`` as a ``code.defect_class`` request, built by ``rewrite_defect_class`` itself.

    The row's golds (``clean``, span abstains) exist only because the rewriter needs one to
    render: the gate reads the choice slot's DECODE, never its gold.
    """
    from qd_data.defect_class import DEFECT_FAMILY_ID, DefectRow
    from qd_data.mixture import rewrite_defect_class

    raw = DefectRow(
        example_id=case.case_id, pool_id="ood-suite", repo=f"ood-suite/{case.case_id}",
        path=case.path, symbol="ood", arity=1, language=case.language,
        mutation_class="clean", operator="ood", diff=case.context, diff_span=None,
        span_refusal=None, licence="MIT",
    )
    return rewrite_defect_class(raw, family_id=DEFECT_FAMILY_ID, index=0, config=config)


def ood_row_for_case(case: OodCase, *, config: DataConfig) -> DataRow:
    """Build a valid ``DataRow`` choice request for ``case.family_id``."""
    if case.family_id == "code.defect_class":
        return ood_defect_row(case, config=config)
    from qd_data.mixture import _request, _row
    from qd_data.rows import GoldAnswer
    from qd_data.schema import ChoiceSlot
    from qd_data.sources import task_family_by_id

    fam = task_family_by_id(case.family_id)
    options = _FAMILY_OOD_OPTIONS.get(case.family_id, ("option_a", "option_b", "option_c"))
    return _row(
        row_id=case.case_id,
        source_id=fam.source_id,
        family_id=case.family_id,
        repo_key=f"ood-suite/{case.family_id}",
        identity_key=f"ood-suite/{case.case_id}",
        licence_id="mit",
        request=_request(
            family_id=case.family_id,
            context=case.context,
            slots=(ChoiceSlot(name="answer", options=options),),
            example_id=case.case_id,
        ),
        gold=(GoldAnswer(slot_name="answer", value=options[0]),),
        dedupe_text=case.context,
        metadata={"language": case.language, "ood_category": case.category},
    )


def _admit_defect_diff_context(path: str, diff_text: str) -> tuple[bool, str | None]:
    """Mirror ``crates/qd-runtime/src/admission.rs`` single-file diff structural checks."""
    if not path or not path.strip():
        return False, "missing_file_header"
    ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    if ext not in _POOL_EXTENSIONS:
        return False, f"language_not_in_pool:{ext or 'none'}"
    lines = diff_text.splitlines()
    if not lines:
        return False, "empty_diff"
    i = 0
    hunks = 0
    while i < len(lines):
        m = _HUNK_HEADER_RE.match(lines[i])
        if m is None:
            return False, "context_not_unified_diff"
        old_need = int(m.group(2)) if m.group(2) is not None else 1
        new_need = int(m.group(4)) if m.group(4) is not None else 1
        i += 1
        old_seen = 0
        new_seen = 0
        while i < len(lines) and not lines[i].startswith("@@ "):
            line = lines[i]
            if not line:
                return False, "bad_hunk_line_prefix"
            prefix = line[0]
            if prefix == " ":
                old_seen += 1
                new_seen += 1
            elif prefix == "-":
                old_seen += 1
            elif prefix == "+":
                new_seen += 1
            elif prefix != "\\":
                return False, "bad_hunk_line_prefix"
            i += 1
        if old_seen != old_need or new_seen != new_need:
            return False, "hunk_line_count_mismatch"
        hunks += 1
    if hunks == 0:
        return False, "no_hunk"
    return True, None


def check_structural_admission(
    case: OodCase, *, trained_families: Sequence[str] | None = None
) -> tuple[bool, str | None]:
    """Check whether ``crates/qd-runtime/src/admission.rs`` would admit ``case``.

    Returns ``(admitted, refusal_reason)``. When ``admitted`` is ``False``, the runtime refuses
    the request before the model runs (post-admission path).
    """
    if trained_families is not None and case.family_id not in trained_families:
        return False, f"task_not_trained:{case.family_id}"
    if case.family_id == "code.defect_class":
        return _admit_defect_diff_context(case.path, case.context)
    return True, None


def _check_feature_ood_fail_closed(
    hidden_rows: Sequence[Any],
    feature_ood: Mapping[str, Any],
    *,
    key: tuple[str, str],
) -> bool:
    """Return True if any required hidden vector is flagged OOD; raise if any is missing.

    Mirrors ``crates/qd-runtime/src/answer.rs::check_feature_ood``: when a ``feature_ood``
    detector is configured, a missing or empty ``final_hidden_row`` on any required pass fails
    closed with ``ValueError`` rather than silently skipping the detector.
    """
    ood = False
    for pass_idx, hidden in enumerate(hidden_rows, start=1):
        if not isinstance(hidden, Sequence) or isinstance(hidden, (str, bytes)) or not hidden:
            raise ValueError(
                f"row {key}: feature_ood is configured but final_hidden_row "
                f"is missing on pass {pass_idx}"
            )
        if is_feature_ood(hidden, feature_ood):
            ood = True
    return ood


def feature_ood_abstentions(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
    perms: Mapping[tuple[str, str], tuple[int, ...]],
    feature_ood: Mapping[str, Any],
    *,
    gold_noul: bool = False,
) -> dict[str, bool]:
    """Per choice row: would fail-closed ``FeatureOodDetector`` abstain across both passes?

    Raises ``ValueError`` if ``final_hidden_row`` is missing on pass 1 or (when permuted) pass 2.
    """
    again = {
        (str(v["row_id"]), str(v["slot_name"])): v
        for v in second["verdicts"]
        if v["kind"] == "choice"
    }
    out: dict[str, bool] = {}
    for v in first["verdicts"]:
        if v["kind"] != "choice" or bool(v["expected_abstain"]) is not gold_noul:
            continue
        key = (str(v["row_id"]), str(v["slot_name"]))
        required: list[Any] = [v.get("final_hidden_row")]
        if key in perms:
            w = again.get(key)
            if w is None:
                raise SystemExit(f"row {key} was decoded in the first pass and not the second")
            required.append(w.get("final_hidden_row"))
        out[key[0]] = _check_feature_ood_fail_closed(required, feature_ood, key=key)
    return out


def choice_abstentions(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
    perms: Mapping[tuple[str, str], tuple[int, ...]],
    *,
    gold_noul: bool = False,
    calibration: Mapping[str, Any] | None = None,
) -> dict[str, bool]:
    """Per first-pass choice row: would the runtime abstain across both passes?

    Mirrors ``crates/qd-runtime/src/answer.rs``'s generic-route choice rule: abstain when either
    pass's top row is ``noul``, when the permuted pass's winner maps back to a different option,
    or (when ``calibration`` is provided) when ``min(margin1, margin2) < noul_margin`` (using
    ``family_id``-scoped lookup) or when ``feature_ood`` is configured and either pass's
    ``final_hidden_row`` is flagged OOD. Raises ``ValueError`` if ``feature_ood`` is configured
    and a non-``noul`` row omits ``final_hidden_row`` on pass 1 or pass 2.
    """
    again = {
        (str(v["row_id"]), str(v["slot_name"])): v
        for v in second["verdicts"]
        if v["kind"] == "choice"
    }
    feature_ood = calibration.get("feature_ood") if calibration is not None else None
    out: dict[str, bool] = {}
    for v in first["verdicts"]:
        if v["kind"] != "choice" or bool(v["expected_abstain"]) is not gold_noul:
            continue
        key = (str(v["row_id"]), str(v["slot_name"]))
        top1 = int(v["top"])
        noul_abstained = top1 == int(v["noul_row"])
        disagreed = False
        perm = perms.get(key)
        w: Mapping[str, Any] | None = None
        if perm is not None:
            w = again.get(key)
            if w is None:
                raise SystemExit(f"row {key} was decoded in the first pass and not the second")
            top2 = int(w["top"])
            noul_abstained = noul_abstained or top2 == int(w["noul_row"])
            disagreed = (not noul_abstained) and (perm[top2] != top1)
        abstained = noul_abstained
        if not abstained and calibration is not None and isinstance(feature_ood, Mapping):
            required_hidden: list[Any] = [v.get("final_hidden_row")]
            if w is not None:
                required_hidden.append(w.get("final_hidden_row"))
            if _check_feature_ood_fail_closed(required_hidden, feature_ood, key=key):
                abstained = True
        if not abstained and disagreed:
            abstained = True
        if not abstained and calibration is not None:
            row_logits1 = v.get("row_logits")
            if isinstance(row_logits1, Sequence) and row_logits1:
                rows = int(v.get("rows") or len(row_logits1))
                raw_fam = v.get("family_id") or v.get("task")
                family_id = str(raw_fam) if raw_fam else None
                entry = lookup_calibration_entry(
                    calibration,
                    slot_name=key[1],
                    slot_kind="choice",
                    rows=rows,
                    family_id=family_id,
                )
                if entry is not None:
                    cal1 = calibrate_logits(row_logits1, entry)
                    margin = cal1.margin
                    cal2 = None
                    if w is not None:
                        row_logits2 = w.get("row_logits")
                        if isinstance(row_logits2, Sequence) and row_logits2:
                            cal2 = calibrate_logits(row_logits2, entry)
                            margin = min(margin, cal2.margin)
                    abstained = (
                        cal1.top == int(v["noul_row"])
                        or not cal1.conformal_set
                        or cal1.should_abstain
                        or margin < float(entry.get("noul_margin", 0.0))
                    )
                    if not abstained and w is not None and cal2 is not None:
                        abstained = (
                            cal2.top == int(w["noul_row"])
                            or not cal2.conformal_set
                            or (perm is not None and perm[cal2.top] != cal1.top)
                        )
        out[key[0]] = abstained
    return out


def choice_rows_missing_hidden(*passes: Mapping[str, Any]) -> int:
    """How many choice verdicts carry no ``final_hidden_row``, over every pass given."""
    return sum(
        1 for p in passes for v in p["verdicts"]
        if v["kind"] == "choice" and not v.get("final_hidden_row")
    )


def calibration_coverage(
    scored_ids: Collection[str], first: Mapping[str, Any], calibration: Mapping[str, Any]
) -> tuple[int, int]:
    """``(covered, scored)``: of the choice rows :func:`choice_abstentions` scored, how many have a
    calibration entry. It leaves a row without one on the uncalibrated rule, so a caller must not
    say the margin was applied to it."""
    covered = scored = 0
    for v in first["verdicts"]:
        if v["kind"] != "choice" or str(v["row_id"]) not in scored_ids:
            continue
        scored += 1
        logits = v.get("row_logits")
        if not logits:
            continue
        raw_fam = v.get("family_id") or v.get("task")
        entry = lookup_calibration_entry(
            calibration,
            slot_name=str(v["slot_name"]),
            slot_kind="choice",
            rows=int(v.get("rows") or len(logits)),
            family_id=str(raw_fam) if raw_fam else None,
        )
        covered += entry is not None
    return covered, scored


def ood_gate(
    *,
    ood_abstained: int | None = None,
    ood_total: int | None = None,
    in_abstained: int | None = None,
    in_total: int | None = None,
    ood_first: Mapping[str, Any] | None = None,
    ood_second: Mapping[str, Any] | None = None,
    ood_perms: Mapping[tuple[str, str], tuple[int, ...]] | None = None,
    in_first: Mapping[str, Any] | None = None,
    in_second: Mapping[str, Any] | None = None,
    in_perms: Mapping[tuple[str, str], tuple[int, ...]] | None = None,
    calibration: Mapping[str, Any] | None = None,
    calibration_covered: tuple[int, int] | None = None,
    feature_ood_applied: bool = False,
) -> TriState:
    """``ood_abstain`` from counts or two-pass verdicts, read at conservative Wilson bounds.

    When ``ood_first`` and ``in_first`` are supplied, abstentions are computed via
    :func:`choice_abstentions` across both passes using ``family_id``-scoped calibrated
    ``noul_margin`` and fail-closed ``feature_ood`` whenever ``calibration`` is provided.
    """
    if ood_first is not None or in_first is not None:
        if ood_first is None or in_first is None:
            raise ValueError("ood_first and in_first must both be supplied when scoring verdicts")
        ood_map = choice_abstentions(
            ood_first,
            ood_second or {"verdicts": []},
            ood_perms or {},
            calibration=calibration,
        )
        in_map = choice_abstentions(
            in_first,
            in_second or {"verdicts": []},
            in_perms or {},
            calibration=calibration,
        )
        ood_abstained = sum(ood_map.values())
        ood_total = len(ood_map)
        in_abstained = sum(in_map.values())
        in_total = len(in_map)
        if calibration is not None:
            ood_cov = calibration_coverage(ood_map.keys(), ood_first, calibration)
            in_cov = calibration_coverage(in_map.keys(), in_first, calibration)
            calibration_covered = (ood_cov[0] + in_cov[0], ood_cov[1] + in_cov[1])
        feature_ood_applied = calibration is not None and isinstance(
            calibration.get("feature_ood"), Mapping
        )

    if ood_abstained is None or ood_total is None or in_abstained is None or in_total is None:
        raise ValueError(
            "ood_gate requires either (ood_abstained, ood_total, in_abstained, in_total) "
            "or (ood_first, in_first)"
        )
    if ood_total == 0:
        return NotRun(reason="the OOD suite produced no scored choice row")
    if in_total == 0:
        return NotRun(reason="no in-distribution choice row was scored to bound")
    ood_lo, _ = wilson_interval(ood_abstained, ood_total)
    _, in_hi = wilson_interval(in_abstained, in_total)
    passed = ood_lo >= OOD_MIN_ABSTAIN and in_hi <= OOD_MAX_IN_DISTRIBUTION_ABSTAIN
    if calibration_covered is not None or feature_ood_applied:
        halves = ["either pass answers noul", "the permuted second pass names another option"]
        if calibration_covered is not None:
            covered, scored = calibration_covered
            half = "calibrated min(margin1, margin2) < noul_margin"
            if covered < scored:
                half += (
                    f" (applied to {covered} of {scored} rows; the rest have no calibration "
                    "entry and were scored without it)"
                )
            halves.append(half)
        if feature_ood_applied:
            halves.append("fail-closed feature_ood across both passes")
        rule_detail = "Rule: " + ", or ".join(halves) + "."
    else:
        rule_detail = (
            "Rule: either pass answers noul, or the permuted second pass names another option. "
            "The calibrated-margin half is not applied (no fitted calibration table): it can only "
            "add abstentions, so this OOD rate is a lower bound and this in-distribution rate "
            "is too"
        )
    return Ran(
        passed=passed,
        value=ood_abstained / ood_total,
        n=ood_abstained,
        n_total=ood_total,
        detail=(
            f"OOD: abstained on {ood_abstained} of {ood_total} "
            f"({ood_abstained / ood_total:.1%}, Wilson lower {ood_lo:.3f} vs floor "
            f"{OOD_MIN_ABSTAIN}); in-distribution: {in_abstained} of {in_total} val choice "
            f"rows ({in_abstained / in_total:.1%}, Wilson upper {in_hi:.3f} vs cap "
            f"{OOD_MAX_IN_DISTRIBUTION_ABSTAIN}). {rule_detail}"
        ),
    )
