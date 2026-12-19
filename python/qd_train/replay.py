"""Replay toward the base model's own answers, and the decontamination replay must pass.

Two ported pieces, both from RSI-Jev (MIT licence, Copyright (c) 2026 Shanghua Gao, at
commit 8f34a4f), and both adapted to a trainer that sees token rows rather than text:

**1. ``prior_kl`` on replay rows** -- ``rsijev/train.py:61-93``. A decision fine-tune on a
narrow corpus overwrites a prior it never sees in its loss; RSI measured the head pulled
BELOW the zero-shot control out of distribution. Their fix puts the prior in the loss: on
replay rows, ``KL(base || model)`` over the options. Direction matters and theirs is kept:
``KL(model || base)``'s gradient vanishes exactly when the model has drifted confidently away,
while ``KL(base || model)``'s gradient with respect to the logits is ``p - q``, largest when the
drift is. Here the "options" are the letter tokens at a row's answer position, the base
distribution is **the model's own at step 0, cached once** ("self-distilled replay" --
``docs/train-plan-2026-09-28.md``), and the term is added on a separate replay micro-batch
every ``every`` training micro-batches. It never enters the returned loss or the letter/span
logs, which the floor claims in ``tools/real_ft_run.py`` read.

What differs from the source: the KL is computed in **float32** (the real tower's logits are
bf16; RSI casts the base logits *to* the model's dtype, which would round the target here),
and it is over a fixed set of letter ids rather than a per-question option mask, because a
replay row arrives without its label and so without its own alphabet.

**2. 8-gram replay decontamination** -- ``scripts/build_specialist_replay_corpus.py:44-86,
158-172`` (``_grams``, ``Containment``, the refuse-on-hit re-check). A replay row is
contaminated when it contains at least ``threshold`` of some target row's word 8-grams. What
differs: the n-gram hash is blake2b rather than Python's ``hash()``, which is salted per
process and so gives a different index every run (RSI's ``_grams`` uses it; within one
process it is consistent, across an attestation file and a later check it is not). And the
result is an **attestation** -- a file naming the replay shard set, every target set's row
digest, the counts, and ``clean`` -- which ``tools/real_ft_run.py`` requires before it will
read a replay shard set. Refuse-on-hit, as RSI's final re-check does: a contaminated replay
set is rebuilt, not trained on with the hits quietly dropped.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np

from .artifacts import SLOT_SPAN, Batch

__all__ = [
    "ATTESTATION_VERSION",
    "DecontamPair",
    "DecontamReport",
    "PriorCache",
    "PriorKLReplay",
    "ReplayRefusal",
    "check_attestation",
    "decontaminate",
    "prior_kl",
    "prompt_content",
    "target_digest",
    "word_ngrams",
    "write_text_atomic",
]

#: RSI's n and threshold.
DEFAULT_N: Final[int] = 8
DEFAULT_CODE_K: Final[int] = 3
DEFAULT_THRESHOLD: Final[float] = 0.5
ATTESTATION_VERSION: Final[int] = 1
_QDPCTIN_MAGIC: Final[bytes] = b"QDPCTIN2"
_PREP_BIN_ENV: Final[str] = "QD_PREP_BIN"
_DEFAULT_TIMEOUT_S: Final[float] = 3600.0
#: Bounds on what one decontamination compares, so a mis-pointed target cannot run for ever.
MAX_ROWS_PER_SIDE: Final[int] = 2_000_000
#: How many hits the attestation spells out; the count is always complete.
MAX_HIT_EXAMPLES: Final[int] = 50


class ReplayRefusal(ValueError):
    """Replay data, its cache or its attestation does not describe this run."""


# --- decontamination ---------------------------------------------------------------------


def prompt_content(prompt: str) -> str:
    """The row-specific text of one rendered slot prompt: question, context, option values.

    RSI compares ``state + instructions + criteria`` (``case_text``), never the prompt
    template; this is the same cut through ``qd_data.render``'s layout. Markers, the task
    and route lines and the ``noul`` line are template, identical across rows, and would
    make every row of a family overlap every other.
    """
    from qd_data.render import M_CTX_BEGIN, M_CTX_END, M_OPT_BEGIN, M_OPT_END, M_QUESTION
    from qd_data.schema import NOUL, NOUL_LETTER

    parts: list[str] = []
    q = prompt.find(M_QUESTION)
    if q >= 0:
        start = q + len(M_QUESTION)
        parts.append(prompt[start : prompt.find("\n", start)])
    c0 = prompt.find(M_CTX_BEGIN + "\n")
    c1 = prompt.rfind("\n" + M_CTX_END)
    if c0 >= 0 and c1 > c0:
        parts.append(prompt[c0 + len(M_CTX_BEGIN) + 1 : c1])
    o0 = prompt.rfind(M_OPT_BEGIN + "\n")
    o1 = prompt.rfind(M_OPT_END)
    if o0 >= 0 and o1 > o0:
        for line in prompt[o0 + len(M_OPT_BEGIN) + 1 : o1].splitlines():
            if line == f"{NOUL_LETTER}. {NOUL}":
                continue
            parts.append(line.split(". ", 1)[1] if ". " in line else line)
    if not parts:
        raise ReplayRefusal(
            "no question, context or option block found: this is not a qd_data.render prompt"
        )
    return "\n".join(parts)


def word_ngrams(text: str, n: int = DEFAULT_N) -> frozenset[bytes]:
    """Lower-cased ``\\w+`` word n-grams, as RSI's ``_grams``, hashed with blake2b-64."""
    words = re.findall(r"\w+", text.lower())
    return frozenset(
        hashlib.blake2b(" ".join(words[i : i + n]).encode("utf-8"), digest_size=8).digest()
        for i in range(len(words) - n + 1)
    )


def target_digest(texts: Mapping[str, str]) -> str:
    """One digest over a target set's ``(id, content)`` pairs, order-independent."""
    h = hashlib.sha256()
    for key in sorted(texts):
        h.update(key.encode("utf-8") + b"\x1f" + texts[key].encode("utf-8") + b"\x1e")
    return h.hexdigest()


@dataclass(frozen=True)
class DecontamPair:
    """One (replay row, target row) whose containment is at or over the threshold.

    ``containment`` is ``shared / target_ngrams``: the share of the target row's n-grams the
    replay row contains. Both counts are kept so the ratio is exact on disk.
    """

    replay_row: str
    target: str
    target_row: str
    shared: int
    target_ngrams: int

    @property
    def containment(self) -> float:
        if self.target_ngrams == 0:
            return 1.0
        return self.shared / self.target_ngrams


@dataclass(frozen=True)
class DecontamReport:
    """What one decontamination compared and found. Counts are complete; examples capped.

    ``pairs`` is complete as well: EVERY (replay row, target set, target row) at or over the
    threshold, not only each row's best target (Fable's J6(a) ruling, Q5) -- a val row that
    is some replay row's second-best target is a contaminated val row too. It is not part of
    :meth:`to_json`, so the attestation stays version 1, byte for byte, and a reader of that
    format (``real_ft_run``'s ``check_attestation``) is unaffected; a caller that needs it
    writes it on its own (``tools/replay_decontam.py --hits-out``).
    """

    n: int
    threshold: float
    replay_rows_total: int
    replay_rows_checked: int
    #: Replay rows with fewer than ``n`` words: they have no n-gram, so this check cannot
    #: say anything about them. Counted separately rather than as clean.
    replay_rows_too_short: int
    targets: dict[str, dict[str, Any]]
    hits: dict[str, int]
    hit_examples: list[dict[str, Any]] = field(default_factory=list)
    pairs: tuple[DecontamPair, ...] = ()

    @property
    def clean(self) -> bool:
        return self.replay_rows_checked > 0 and not any(self.hits.values())

    def to_json(self) -> dict[str, Any]:
        return {
            "version": ATTESTATION_VERSION,
            "n": self.n,
            "threshold": self.threshold,
            "replay_rows_total": self.replay_rows_total,
            "replay_rows_checked": self.replay_rows_checked,
            "replay_rows_too_short": self.replay_rows_too_short,
            "targets": self.targets,
            "hits": self.hits,
            "hit_examples": self.hit_examples,
            "clean": self.clean,
        }


def _resolve_qd_prep_bin(explicit: Path | None = None) -> Path:
    """Locate the ``qd-prep`` binary, failing closed if unavailable."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_bin = os.environ.get(_PREP_BIN_ENV)
    if env_bin:
        candidates.append(Path(env_bin))
    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / "target" / "release" / "qd-prep")
    candidates.append(repo_root / "target" / "debug" / "qd-prep")
    on_path = shutil.which("qd-prep")
    if on_path:
        candidates.append(Path(on_path))
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    raise ReplayRefusal(
        "qd-prep binary not found; build it with `cargo build -p qd-prep` or set "
        f"{_PREP_BIN_ENV}"
    )


def _pack_str(fh: io.BufferedWriter, value: str) -> None:
    raw = value.encode("utf-8")
    fh.write(struct.pack("<I", len(raw)))
    fh.write(raw)


def decontaminate(
    replay: Mapping[str, str],
    targets: Mapping[str, Mapping[str, str]],
    *,
    n: int = DEFAULT_N,
    code_k: int = DEFAULT_CODE_K,
    threshold: float = DEFAULT_THRESHOLD,
    qd_prep_bin: Path | None = None,
    families: Mapping[str, str] | None = None,
    target_families: Mapping[str, Mapping[str, str]] | None = None,
) -> DecontamReport:
    """Compare every replay row against every row of every target set using ``qd-prep``.

    Delegates directly to ``qd-prep containment`` so replay decontamination uses the exact
    same code-aware tokenizer, short code k-grams, and line-level short-target matching as
    pool builders and preflight.

    ``families`` (replay row id -> family id) and ``target_families`` (target set -> row id ->
    family id) give ``qd-prep`` each row's real family. A row without one is sent as family
    ``replay`` (replay rows) or its set name (target rows), as before. The family matters:
    ``qd-prep``'s lexical-normalized tier (``lex-norm-v1``) scans ``code.*`` source rows only,
    so a caller that knows its rows are code must say so to get that tier.
    """
    if n < 1 or not (0.0 < threshold <= 1.0):
        raise ReplayRefusal(f"n={n} threshold={threshold} is not a containment test")
    if not targets:
        raise ReplayRefusal("no target set: decontamination against nothing is not a check")
    if len(replay) > MAX_ROWS_PER_SIDE:
        raise ReplayRefusal(f"{len(replay)} replay rows exceeds {MAX_ROWS_PER_SIDE}")
    for name, rows in targets.items():
        if len(rows) > MAX_ROWS_PER_SIDE:
            raise ReplayRefusal(f"target {name!r}: {len(rows)} rows exceeds {MAX_ROWS_PER_SIDE}")
        if not rows:
            raise ReplayRefusal(f"target {name!r}: empty target set is not a check")

    target_names = list(targets.keys())
    if not replay:
        report_targets = {
            name: {
                "rows": len(rows),
                "rows_indexed": 0,
                "rows_too_short": len(rows),
                "digest": target_digest(rows),
            }
            for name, rows in targets.items()
        }
        return DecontamReport(
            n=n,
            threshold=threshold,
            replay_rows_total=0,
            replay_rows_checked=0,
            replay_rows_too_short=0,
            targets=report_targets,
            hits={name: 0 for name in target_names},
            hit_examples=[],
            pairs=(),
        )

    binary = _resolve_qd_prep_bin(qd_prep_bin)
    eff_code_k = min(max(1, code_k), max(1, n))
    # Avoid set name collisions if a target set happens to be called "replay".
    replay_set = "__replay__" if "replay" in targets else "replay"
    set_names = [replay_set, *target_names]

    with tempfile.TemporaryDirectory(prefix="qd-replay-decontam-") as tmp:
        tmp_dir = Path(tmp)
        req_path = tmp_dir / "request.bin"
        out_dir = tmp_dir / "out"
        with req_path.open("wb") as fh:
            fh.write(_QDPCTIN_MAGIC)
            fh.write(struct.pack("<II", n, eff_code_k))
            fh.write(struct.pack("<d", threshold))
            _pack_str(fh, json.dumps({"tool": "qd_train.replay.decontaminate"}, sort_keys=True))
            _pack_str(fh, "{}")
            fh.write(struct.pack("<I", 0))  # n_checks
            fh.write(struct.pack("<I", len(set_names)))
            for sname in set_names:
                _pack_str(fh, sname)
            fh.write(struct.pack("<I", len(target_names)))
            for ti in range(len(target_names)):
                fh.write(struct.pack("<IIB", 0, ti + 1, 1))
            total_rows = len(replay) + sum(len(rows) for rows in targets.values())
            fh.write(struct.pack("<Q", total_rows))
            for rid, text in replay.items():
                fh.write(struct.pack("<I", 0))
                _pack_str(fh, rid)
                _pack_str(fh, rid)
                _pack_str(fh, (families or {}).get(rid, "replay"))
                _pack_str(fh, text)
            for ti, name in enumerate(target_names, start=1):
                for tid, text in targets[name].items():
                    fh.write(struct.pack("<I", ti))
                    _pack_str(fh, tid)
                    _pack_str(fh, tid)
                    _pack_str(fh, ((target_families or {}).get(name) or {}).get(tid, name))
                    _pack_str(fh, text)

        try:
            done = subprocess.run(
                [str(binary), "containment", "--input", str(req_path), "--out-dir", str(out_dir)],
                capture_output=True,
                text=True,
                timeout=_DEFAULT_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ReplayRefusal(f"{binary} containment failed to execute: {exc}") from exc
        if done.returncode != 0:
            raise ReplayRefusal(
                f"{binary} containment exited {done.returncode}: {done.stderr.strip()[-2000:]}"
            )

        att = json.loads((out_dir / "attestation.json").read_text(encoding="utf-8"))
        pairs_lines = (out_dir / "pairs.tsv").read_text(encoding="utf-8").splitlines()[1:]

    pairs: list[DecontamPair] = []
    hit_rows_by_target: dict[str, set[str]] = {name: set() for name in target_names}
    best_by_row_target: dict[tuple[str, str], tuple[str, float]] = {}
    for line in pairs_lines:
        if not line:
            continue
        _src_set, src_key, _src_id, _src_fam, tgt_set, tgt_key, _tgt_fam, shared_s, total_s = (
            line.split("\t")
        )
        shared = int(shared_s)
        target_ngrams = int(total_s)
        pair = DecontamPair(src_key, tgt_set, tgt_key, shared, target_ngrams)
        pairs.append(pair)
        hit_rows_by_target[tgt_set].add(src_key)
        score = pair.containment
        prev = best_by_row_target.get((src_key, tgt_set))
        if prev is None or score > prev[1]:
            best_by_row_target[(src_key, tgt_set)] = (tgt_key, score)

    examples: list[dict[str, Any]] = []
    for (rid, tname), (tid, score) in best_by_row_target.items():
        if len(examples) >= MAX_HIT_EXAMPLES:
            break
        examples.append(
            {
                "replay_row": rid,
                "target": tname,
                "target_row": tid,
                "containment": round(score, 4),
            }
        )

    att_sets = att["sets"]
    replay_info = att_sets[replay_set]
    report_targets: dict[str, dict[str, Any]] = {}
    for name in target_names:
        info = att_sets[name]
        report_targets[name] = {
            "rows": int(info["rows"]),
            "rows_indexed": int(info["indexed"]),
            "rows_too_short": int(info["too_short"]),
            "digest": str(info["digest"]),
        }

    return DecontamReport(
        n=n,
        threshold=threshold,
        replay_rows_total=int(replay_info["rows"]),
        replay_rows_checked=int(replay_info["indexed"]),
        replay_rows_too_short=int(replay_info["too_short"]),
        targets=report_targets,
        hits={name: len(hit_rows_by_target[name]) for name in target_names},
        hit_examples=examples,
        pairs=tuple(pairs),
    )


def check_attestation(
    raw: Mapping[str, Any],
    *,
    replay_shard_hash: str,
    verify_targets: Mapping[str, Mapping[str, str]],
    required_targets: Sequence[str],
) -> None:
    """Refuse unless ``raw`` attests THIS replay shard set clean against the target sets.

    ``required_targets`` must all have been checked. ``verify_targets`` are the ones the
    caller can recompute, and they are compared by row digest, so an attestation made against
    a different split, corpus revision or subset is refused. A caller that may not read a
    target (a training process and the ``heldout`` split -- rule 3) names it in
    ``required_targets`` only, and pins the corpus identity instead.
    """
    if raw.get("version") != ATTESTATION_VERSION:
        raise ReplayRefusal(f"attestation version {raw.get('version')!r}, expected 1")
    if raw.get("replay_shard_hash") != replay_shard_hash:
        raise ReplayRefusal(
            f"the attestation is for replay shard set {raw.get('replay_shard_hash')!r}, not "
            f"{replay_shard_hash!r}"
        )
    attested = raw.get("targets") or {}
    missing = sorted(set(required_targets) - set(attested))
    if missing:
        raise ReplayRefusal(f"the attestation never checked target set(s) {missing}")
    for name, rows in verify_targets.items():
        if name not in attested or attested[name].get("digest") != target_digest(rows):
            raise ReplayRefusal(
                f"target set {name!r} is not the one the attestation checked: its row digest "
                "differs (a different corpus revision, split or row count)"
            )
    if not raw.get("clean") or any(int(v) for v in (raw.get("hits") or {}).values()):
        raise ReplayRefusal(
            f"the attestation records contamination {raw.get('hits')}: rebuild the replay set "
            "without those rows rather than training on it"
        )
    if int(raw.get("replay_rows_checked", 0)) < 1:
        raise ReplayRefusal("the attestation checked no replay row")


def write_text_atomic(path: Path, body: str) -> None:
    """``body`` to ``path`` through ``run_control``'s atomic write; refuse to overwrite."""
    from .run_control import _atomic_write_bytes

    if path.exists():
        raise ReplayRefusal(f"{path} already exists; refusing to overwrite it")
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_bytes(path, body.encode("utf-8"))


# --- prior_kl -----------------------------------------------------------------------------


def prior_kl(logits: Any, base_logits: Any, direction: str = "base_to_model") -> Any:
    """``KL(base || model)`` (default) or ``KL(model || base)``, mean over rows, in float32.

    Ported from RSI-Jev ``rsijev/train.py:61-93`` including its NaN guard: masked options
    are ``-inf`` in both, ``(-inf) - (-inf)`` is NaN, and ``torch.where`` still
    backpropagates from the branch it did not take, so the operands are neutralised before
    the subtraction. Differs in casting both sides UP to float32 rather than the base down.
    """
    import torch
    import torch.nn.functional as F

    if direction not in ("base_to_model", "model_to_base"):
        raise ReplayRefusal(f"unknown prior_kl direction {direction!r}")
    lp = F.log_softmax(logits.to(torch.float32), dim=-1)
    lq = F.log_softmax(base_logits.to(device=logits.device, dtype=torch.float32), dim=-1)
    finite = torch.isfinite(lp) & torch.isfinite(lq)
    zero = torch.zeros_like(lp)
    lp_s = torch.where(finite, lp, zero)
    lq_s = torch.where(finite, lq, zero)
    if direction == "model_to_base":
        w = torch.where(finite, lp_s.exp(), zero)
        return (w * (lp_s - lq_s)).sum(-1).mean()
    q = torch.where(finite, lq_s.exp(), zero)
    return (q * (lq_s - lp_s)).sum(-1).mean()


def _answer_rows(batch: Batch) -> np.ndarray:
    """Rows of a replay batch the KL is taken over: every letter-answered row (not span)."""
    if batch.slot_kind is None or batch.target_index is None:
        raise ReplayRefusal("a replay batch must be an FT batch: it names no answer position")
    return np.flatnonzero(np.asarray(batch.slot_kind) != SLOT_SPAN)


def _letter_logits(step: Any, batch: Batch, rows: np.ndarray, letter_ids: Sequence[int]) -> Any:
    """``[len(rows), K]`` letter logits at each row's answer position, from ``step``."""
    import torch

    if batch.target_index is None:
        raise ReplayRefusal('a replay batch must be an FT batch: it names no answer position')
    hidden = step.hidden(batch)
    r = torch.as_tensor(rows.astype(np.int64), device=hidden.device)
    t = torch.as_tensor(np.asarray(batch.target_index)[rows].astype(np.int64), device=hidden.device)
    logits = step.lm_head(hidden[r, t])
    ids = torch.as_tensor(list(letter_ids), dtype=torch.int64, device=logits.device)
    return logits.index_select(-1, ids)


def _modules(step: Any) -> list[Any]:
    from torch import nn

    found = [v for v in vars(step).values() if isinstance(v, nn.Module)]
    tower = getattr(step, "tower", None)
    model = getattr(tower, "model", None)
    if isinstance(model, nn.Module):
        found.append(model)
    return found


@dataclass(frozen=True)
class PriorCache:
    """The base model's letter logits on every replay row, and what they were taken from.

    ``key`` names the backbone, the replay plan (by a digest over its tokens) and the letter
    ids; a cache is only ever used against an identical key. ``logits[i]`` is batch
    ``batch_index[i]`` row ``row[i]``.
    """

    key: dict[str, Any]
    batch_index: np.ndarray
    row: np.ndarray
    logits: np.ndarray

    @staticmethod
    def plan_digest(batches: Sequence[Batch]) -> str:
        h = hashlib.sha256()
        for b in batches:
            h.update(int(b.index).to_bytes(8, "little"))
            h.update(np.ascontiguousarray(b.tokens).tobytes())
            h.update(np.ascontiguousarray(b.lengths).astype(np.int64).tobytes())
        return h.hexdigest()

    @classmethod
    def build(
        cls, step: Any, batches: Sequence[Batch], *, letter_ids: Sequence[int],
        key: Mapping[str, Any],
    ) -> PriorCache:
        """Run ``step`` (which must still be the base) over every replay row, no grad.

        Every torch module the step holds is put in eval mode for the pass and restored
        after, so a dropout layer cannot make "the base's answer" a draw.
        """
        import torch

        if not batches:
            raise ReplayRefusal("no replay batch to cache")
        modules = _modules(step)
        was_training = [m.training for m in modules]
        idx: list[int] = []
        rows_out: list[int] = []
        out: list[np.ndarray] = []
        try:
            for m in modules:
                m.eval()
            with torch.no_grad():
                for b in batches:
                    rows = _answer_rows(b)
                    if rows.size == 0:
                        continue
                    lg = _letter_logits(step, b, rows, letter_ids).to(torch.float32)
                    out.append(lg.cpu().numpy())
                    idx.extend([int(b.index)] * int(rows.size))
                    rows_out.extend(int(r) for r in rows)
        finally:
            for m, flag in zip(modules, was_training, strict=True):
                m.train(flag)
        if not out:
            raise ReplayRefusal("the replay plan has no letter-answered row to anchor")
        logits = np.concatenate(out).astype(np.float32)
        if not np.isfinite(logits).all():
            raise ReplayRefusal("the base produced non-finite letter logits on a replay row")
        full_key = {**dict(key), "letter_ids": [int(i) for i in letter_ids],
                    "plan_digest": cls.plan_digest(batches)}
        return cls(full_key, np.asarray(idx, np.int64), np.asarray(rows_out, np.int64), logits)

    def save(self, path: Path) -> None:
        from .run_control import _atomic_write_bytes

        if path.exists():
            raise ReplayRefusal(f"{path} already exists; refusing to overwrite a prior cache")
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        np.savez(buf, key=np.asarray(json.dumps(self.key, sort_keys=True)),
                 batch_index=self.batch_index, row=self.row, logits=self.logits)
        _atomic_write_bytes(path, buf.getvalue())

    @classmethod
    def load(cls, path: Path, *, expect_key: Mapping[str, Any]) -> PriorCache:
        with np.load(path, allow_pickle=False) as z:
            key = json.loads(str(z["key"]))
            cache = cls(key, z["batch_index"], z["row"], z["logits"])
        if key != json.loads(json.dumps(dict(expect_key), sort_keys=True)):
            differ = sorted(
                k for k in set(key) | set(expect_key) if key.get(k) != expect_key.get(k)
            )
            raise ReplayRefusal(
                f"{path} was cached for a different base or replay plan (differs in {differ}); "
                "it would distil toward a model this run does not start from"
            )
        return cache

    def for_batch(self, batch_index: int) -> tuple[np.ndarray, np.ndarray]:
        sel = self.batch_index == int(batch_index)
        return self.row[sel], self.logits[sel]


class PriorKLReplay:
    """A training step plus ``weight * prior_kl`` on a replay micro-batch every ``every``.

    Wraps an inner [`qd_train.trainer.SpanScoringStep`] and delegates the whole protocol to
    it; the replay term is backpropagated into the same accumulated gradient the next
    ``apply`` steps on. ``train_ft`` is not changed and cannot tell this from the inner step.

    Resume: the micro-batch counter, and so the replay cursor, is in ``state()["replay"]``
    together with a digest of the cache key, and ``load_state`` refuses a checkpoint taken
    under a different replay configuration.
    """

    def __init__(
        self, inner: Any, *, batches: Sequence[Batch], cache: PriorCache, weight: float,
        every: int, direction: str = "base_to_model",
    ) -> None:
        if not (math.isfinite(weight) and weight > 0.0):
            raise ReplayRefusal(f"replay weight must be finite and positive, got {weight}")
        if every < 1:
            raise ReplayRefusal(f"replay every must be at least 1, got {every}")
        if cache.key.get("plan_digest") != PriorCache.plan_digest(batches):
            raise ReplayRefusal("the prior cache was built over a different replay plan")
        self.inner = inner
        self.batches = [b for b in batches if _answer_rows(b).size]
        if not self.batches:
            raise ReplayRefusal("no replay batch carries a letter-answered row")
        self.cache = cache
        self.weight = float(weight)
        self.every = int(every)
        self.direction = direction
        self.letter_ids = [int(i) for i in cache.key["letter_ids"]]
        self.micro_batches = 0
        self.replayed = 0
        self.replay_log: list[float] = []
        self._key_digest = hashlib.sha256(
            json.dumps(cache.key, sort_keys=True).encode()
        ).hexdigest()

    def _maybe_replay(self) -> None:
        import torch

        self.micro_batches += 1
        if self.micro_batches % self.every:
            return
        batch = self.batches[self.replayed % len(self.batches)]
        rows, base = self.cache.for_batch(batch.index)
        mine = _answer_rows(batch)
        if not np.array_equal(rows, mine):
            raise ReplayRefusal(f"replay batch {batch.index}: cached rows {rows} != {mine}")
        logits = _letter_logits(self.inner, batch, mine, self.letter_ids)
        loss = self.weight * prior_kl(
            logits, torch.as_tensor(base), direction=self.direction
        )
        loss.backward()
        self.replay_log.append(float(loss.detach()) / self.weight)
        self.replayed += 1

    # -- the delegated protocol --------------------------------------------------------------

    def accumulate(self, batch: Batch, supervision: Any) -> float:
        value = self.inner.accumulate(batch, supervision)
        self._maybe_replay()
        return value

    def accumulate_span(self, batch: Batch, supervision: Any) -> float:
        value = self.inner.accumulate_span(batch, supervision)
        self._maybe_replay()
        return value

    def apply(self, *, lr: float) -> None:
        self.inner.apply(lr=lr)

    def state(self) -> dict[str, Any]:
        return {
            **self.inner.state(),
            "replay": {
                "micro_batches": self.micro_batches,
                "replayed": self.replayed,
                "key_digest": self._key_digest,
                "weight": self.weight,
                "every": self.every,
                "direction": self.direction,
            },
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        replay = state.get("replay")
        if not isinstance(replay, Mapping):
            raise ReplayRefusal(
                "this checkpoint was taken without replay; resuming it with replay on would "
                "train a run that is neither the one checkpointed nor a fresh one"
            )
        mine = {"key_digest": self._key_digest, "weight": self.weight, "every": self.every,
                "direction": self.direction}
        theirs = {k: replay.get(k) for k in mine}
        if theirs != mine:
            raise ReplayRefusal(f"replay configuration {theirs} in the checkpoint, {mine} here")
        self.inner.load_state({k: v for k, v in state.items() if k != "replay"})
        self.micro_batches = int(replay["micro_batches"])
        self.replayed = int(replay["replayed"])