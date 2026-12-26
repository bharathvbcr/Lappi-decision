"""The only door into training data, and the check that refuses held-out data.

``CLAUDE.md`` rule 3, verbatim:

    **Held-out data and the two task-holdout families are never read by a training
    process.** A path check in ``qd-train`` refuses them; removing that check is a
    refused change.

``docs/hardening.md`` section 2 says the same thing and adds the test:

    Held-out paths are refused by the training process **at the path level**, not by
    convention. ... A test asserts that pointing the trainer at a held-out manifest
    raises rather than trains.

Both are implemented here, and both are enforced on the way *in* rather than
audited afterwards: :func:`open_training_data` is the only function in ``qd_train``
that turns a path into rows, so there is no second door to remember to guard.

The check has four independent layers, because each one alone has a way to be
wrong, and a rename or a symlink should not be enough to defeat a rule this
important:

1. **Configured roots.** A path at or under any ``DataConfig.held_out_roots`` entry
   is refused. Compared on resolved, absolute paths, so ``train/../heldout/x.json``
   and a symlink into the held-out tree are both caught.
2. **Path markers.** Any path *segment* equal to ``heldout`` / ``held_out`` /
   ``held-out`` is refused wherever it sits. Segment-exact, not substring: a
   directory called ``withheld_outputs`` is not a holdout, and a check that thought
   so would train on nothing and look fine.
3. **The manifest's own declaration.** A manifest says which split it is. A file
   moved out of the held-out directory still declares ``split: "heldout"``, so
   renaming the directory does not launder it.
4. **The family holdout.** Even a manifest that says ``train`` is refused if any of
   its entries names a held-out task family. This is the layer that catches a
   corpus built with the wrong config rather than a file in the wrong place.

The refusal is :class:`~qd_data.errors.HeldOutViolation`, a typed error. It is
raised, not returned, and it has no ``value``, no ``noul`` and no ``score`` -- a
caller cannot mistake it for an abstention or for an empty dataset.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from qd_data.config import DataConfig
from qd_data.errors import HeldOutViolation
from qd_data.manifest import Manifest
from qd_data.split import TRAINING_SPLITS

from .pool_rule import RunTarget, check_mac_only
from .tristate import NotRun, Ran, TriState

if TYPE_CHECKING:
    from .artifacts import ShardHeader

__all__ = [
    "MAX_HELD_OUT_WALK_FILES",
    "PREFLIGHT_BIN_ENV",
    "PREREG_BIND_BIN_ENV",
    "TRAIN_DATA_BIN_ENV",
    "VALID_HARDWARE_TARGETS",
    "HeldOutLinkScan",
    "MemberLinks",
    "PreflightRefusal",
    "PreflightResult",
    "TrainingData",
    "admit_shard_directory",
    "assert_manifest_trainable",
    "assert_path_not_held_out",
    "check_held_out_links",
    "check_training_path",
    "held_out_check_report",
    "open_training_data",
    "run_training_preflight",
]

#: Environment variables that locate the Rust preflight binaries when not passed explicitly.
TRAIN_DATA_BIN_ENV: Final[str] = "QD_TRAIN_DATA_BIN"
PREFLIGHT_BIN_ENV: Final[str] = "QD_PREFLIGHT_BIN"
PREREG_BIND_BIN_ENV: Final[str] = "QD_PREREG_BIND_BIN"
DEFAULT_PREFLIGHT_TIMEOUT_S: Final[float] = 300.0
#: Hardware targets accepted by ``qd-preflight --hardware-target`` (parity with Rust
#: ``qd_train::run_files::PreflightGate``).
VALID_HARDWARE_TARGETS: Final[frozenset[str]] = frozenset({"cuda", "mac", "cpu"})

#: The most files the held-out walk will list. A held-out tree larger than this is refused (the
#: hardlink check could not finish), never read as if it had been walked.
MAX_HELD_OUT_WALK_FILES: Final[int] = 1_000_000


def _resolve(path: Path) -> Path:
    """Absolute and symlink-free where possible.

    ``strict=False`` so a path that does not exist yet still normalises; the check
    must fire on the *intent* to read a held-out path, not only on a successful read.
    """
    return Path(path).expanduser().resolve(strict=False)


def _is_within(candidate: Path, root: Path) -> bool:
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class MemberLinks:
    """What the hardlink check found for one training member."""

    #: The member's ``st_nlink`` (``1`` for anything that is not a multiply-linked regular file).
    count: int
    #: Configured held-out roots that do not exist, when the walk ran. An absent root holds no
    #: file to alias, so it is admitted, but it is reported, never silent.
    absent_roots: tuple[Path, ...] = ()


def check_held_out_links(*, config: DataConfig, repo_root: Path) -> tuple[Path, ...]:
    """Walk every configured held-out root; refuse any held-out file with ``st_nlink > 1``.

    The hardlink half of rule 3 (card ft-c5ea3e71, item 8; Fable's ruling). A training path that
    is another name for a held-out file raises that file's link count to at least two, so "no
    held-out file has more than one name" is exactly "no training path aliases held-out data":
    there is no separate inode membership test, because it could never fire first. Symlinks are
    not followed. Refused, loudly, never skipped: a held-out file with ``st_nlink > 1``; a root
    that cannot be examined (anything but "does not exist": EACCES, ELOOP, ENOTDIR, I/O) or that
    is not a directory; a walk that fails; and more than :data:`MAX_HELD_OUT_WALK_FILES` files.
    Returns the roots that do not exist (ENOENT only), so the caller can say so. Nothing is
    relinked or removed.
    """
    root_abs = _resolve(repo_root)
    absent: list[Path] = []
    seen = 0

    def refuse(expected: str, actual: str, detail: str) -> HeldOutViolation:
        return HeldOutViolation(
            expected=expected, actual=actual, detail=f"CLAUDE.md rule 3: {detail}"
        )

    def walk_failed(exc: OSError) -> None:
        raise refuse(
            "a held-out tree the hardlink check can list completely",
            f"{exc.filename}: {exc.strerror}",
            "a walk that could not finish is refused, not passed.",
        )

    for root in config.held_out_roots:
        root_path = Path(root)
        absolute = _resolve(root_path if root_path.is_absolute() else root_abs / root_path)
        try:
            root_stat = absolute.stat()
        except FileNotFoundError:
            absent.append(absolute)
            continue
        except OSError as exc:
            raise refuse(
                "a held-out root the hardlink check can examine",
                f"{absolute}: {exc.strerror}",
                "a held-out root that cannot be examined is not an absent one; refused, not "
                "passed.",
            ) from exc
        if not stat.S_ISDIR(root_stat.st_mode):
            raise refuse(
                "a held-out root that is a directory",
                f"{absolute} is not a directory",
                "refused, not passed.",
            )
        for directory, _dirs, names in os.walk(absolute, followlinks=False, onerror=walk_failed):
            for name in names:
                member = os.path.join(directory, name)  # noqa: PTH118
                st = os.lstat(member)
                if not stat.S_ISREG(st.st_mode):
                    continue
                if st.st_nlink > 1:
                    raise refuse(
                        "held-out files with one name (st_nlink == 1)",
                        f"st_nlink = {st.st_nlink}: {member}",
                        "a held-out file with another hard link has a name outside the held-out "
                        "tree (possibly a training member), which no path check can see. "
                        "Refused, not relinked.",
                    )
                seen += 1
                if seen > MAX_HELD_OUT_WALK_FILES:
                    raise refuse(
                        f"at most {MAX_HELD_OUT_WALK_FILES} held-out files to list",
                        f"more than {MAX_HELD_OUT_WALK_FILES} under {absolute}",
                        "a walk that could not finish is refused, not passed.",
                    )
    return tuple(absent)


class HeldOutLinkScan:
    """One walk of the held-out roots, run at most once and reused for a whole check.

    A multiply-linked training member needs the walk (:func:`check_held_out_links`); on 200,000
    held-out files it costs ~0.6 s, so N twins must not pay it N times. A scan lives for ONE
    sweep or ONE report (the caller creates it, so it is never stale across runs): the first
    member that needs it runs the walk, every later one reuses the result, and a refusal is
    remembered and raised again. :attr:`walks` counts the walks, for the test that pins "N twins,
    one walk".
    """

    __slots__ = ("_absent", "_config", "_error", "_repo_root", "walks")

    def __init__(self, *, config: DataConfig, repo_root: Path) -> None:
        self._config = config
        self._repo_root = repo_root
        self._absent: tuple[Path, ...] | None = None
        self._error: HeldOutViolation | None = None
        self.walks = 0

    def absent_roots(self) -> tuple[Path, ...]:
        """Walk on first use; raise the refusal (every time) if the walk refused."""
        if self._error is not None:
            raise self._error
        if self._absent is None:
            self.walks += 1
            try:
                self._absent = check_held_out_links(config=self._config, repo_root=self._repo_root)
            except HeldOutViolation as exc:
                self._error = exc
                raise
        return self._absent


def check_training_path(
    path: Path, *, config: DataConfig, repo_root: Path, scan: HeldOutLinkScan | None = None
) -> MemberLinks:
    """:func:`assert_path_not_held_out`, returning what the hardlink check found.

    A training member with ``st_nlink > 1`` is ADMITTED when no held-out file has another name
    (a pool twin pair is legitimate) and its count is returned so the caller can record it.
    Pass one ``scan`` to a loop over members so the held-out walk runs once.
    """
    return _check_path(path, config=config, repo_root=repo_root, scan=scan)


def assert_path_not_held_out(
    path: Path, *, config: DataConfig, repo_root: Path, scan: HeldOutLinkScan | None = None
) -> None:
    """Layers 1 and 2, and the hardlink check. Raises :class:`HeldOutViolation`.

    ``repo_root`` is needed because ``DataConfig.held_out_roots`` are relative by
    design -- a config carrying absolute paths would be unusable on another machine,
    and a check that silently skipped a relative root would be no check at all.
    """
    _check_path(path, config=config, repo_root=repo_root, scan=scan)


def _check_path(
    path: Path, *, config: DataConfig, repo_root: Path, scan: HeldOutLinkScan | None
) -> MemberLinks:
    if not config.held_out_roots:
        raise HeldOutViolation(
            expected="at least one configured held-out root",
            actual=0,
            detail=(
                "held_out_roots is empty, so the path check has nothing to refuse. "
                "That is the check disabled, not the check passing."
            ),
        )
    resolved = _resolve(path)
    root_abs = _resolve(repo_root)

    # Both forms are checked: a symlink can hide a marker the given path spells out
    # (``heldout/ -> clean/``), and the given path can hide the target resolution finds.
    # abspath, not resolve: it normalises ``..`` lexically and follows no symlink.
    given = Path(os.path.abspath(Path(path).expanduser()))  # noqa: PTH100

    for root in config.held_out_roots:
        root_path = Path(root)
        absolute_root = _resolve(root_path if root_path.is_absolute() else root_abs / root_path)
        for candidate in (resolved, given):
            if candidate == absolute_root or _is_within(candidate, absolute_root):
                raise HeldOutViolation(
                    expected=f"a path outside the held-out root {absolute_root}",
                    actual=str(candidate),
                    detail=(
                        "CLAUDE.md rule 3: held-out data is never read by a training process. "
                        "Removing this check is a refused change."
                    ),
                )

    markers = {m.casefold() for m in config.held_out_path_markers}
    for candidate in (resolved, given, Path(path).expanduser()):
        for segment in candidate.parts:
            if segment.casefold() in markers:
                raise HeldOutViolation(
                    expected=f"no path segment in {sorted(markers)}",
                    actual=str(candidate),
                    detail=(
                        f"path segment {segment!r} marks this as held-out data wherever it "
                        "sits. CLAUDE.md rule 3."
                    ),
                )

    # Layer 6: a hardlink into held-out data. The walk runs only for a regular file with more than
    # one name, so the common (single-name) path costs one stat. A symlink is followed.
    try:
        st = resolved.stat()
    except OSError:
        return MemberLinks(1)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink <= 1:
        return MemberLinks(1)
    scan = scan or HeldOutLinkScan(config=config, repo_root=repo_root)
    return MemberLinks(int(st.st_nlink), scan.absent_roots())


def assert_manifest_trainable(manifest: Manifest, *, config: DataConfig, path: Path) -> None:
    """Layers 3 and 4. The file's own declaration, and its families."""
    if manifest.split not in TRAINING_SPLITS:
        raise HeldOutViolation(
            expected=f"a manifest whose split is one of {sorted(TRAINING_SPLITS)}",
            actual=manifest.split,
            detail=(
                f"{path}: the manifest declares itself split {manifest.split!r}. Moving or "
                "renaming the file does not change what it says it is. CLAUDE.md rule 3."
            ),
        )
    held = set(config.held_out_families)
    offending = sorted({e.family_id for e in manifest.entries if e.family_id in held})
    if offending:
        raise HeldOutViolation(
            expected=f"no entry from a held-out task family {sorted(held)}",
            actual=offending,
            detail=(
                f"{path}: a manifest declaring split {manifest.split!r} carries "
                f"{len(offending)} held-out task family identifier(s). The shard was built "
                "with a different holdout than this config names. CLAUDE.md rule 3."
            ),
        )
    # A manifest whose recorded holdout disagrees with the config is not a shard this
    # run may train on: one of the two is stale, and guessing which would let a
    # holdout silently shrink.
    recorded = tuple(sorted(manifest.held_out_families))
    expected = tuple(sorted(config.held_out_families))
    if recorded and recorded != expected:
        raise HeldOutViolation(
            expected=f"a shard built with held-out families {list(expected)}",
            actual=list(recorded),
            detail=(
                f"{path}: the shard records a different holdout than this run configures. "
                "Rule 2: an agent may report that a gate failed; it may not shrink a "
                "held-out set to make one pass."
            ),
        )


@dataclass(frozen=True, slots=True)
class TrainingData:
    """A manifest a training process is allowed to read, and the checks that cleared it."""

    manifest: Manifest
    path: Path
    data_snapshot_hash: str
    checks: dict[str, TriState]
    #: sha256 of the manifest file's bytes as :func:`open_training_data` read them -- what a
    #: ledger row records as ``train_manifest_sha256``. ``data_snapshot_hash`` hashes the
    #: manifest's re-derived content, so it cannot say which file was read.
    manifest_file_sha256: str

    @property
    def n_rows(self) -> int:
        return len(self.manifest.entries)

    def to_json(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "split": self.manifest.split,
            "data_snapshot_hash": self.data_snapshot_hash,
            "manifest_file_sha256": self.manifest_file_sha256,
            "n_rows": self.n_rows,
            "checks": {k: v.to_json() for k, v in sorted(self.checks.items())},
        }


def _file_sha256(path: Path) -> str:
    """sha256 of a file's bytes, read in bounded chunks (a v4 train manifest is ~150 MB)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def open_training_data(
    path: Path,
    *,
    config: DataConfig,
    repo_root: Path,
    run_target: RunTarget,
    allow_not_run_snapshot: bool = False,
) -> TrainingData:
    """The one way a training process opens data. Refuses held-out input, loudly.

    ``run_target`` is where this process trains, with no default: production callers pass
    :func:`qd_train.pool_rule.this_host`. A manifest holding any ``vani-agreed`` entry is refused
    unless the target is the Mac and the manifest states ``adapter_visibility: "private"``
    (:func:`qd_train.pool_rule.check_mac_only`; owner ruling 12, the Rust door's rule).

    ``allow_not_run_snapshot`` must be passed explicitly to train on a snapshot whose
    own status is ``NotRun`` (for example, one whose dedupe pass hit its bound). The
    default is to refuse: a run built on an unverified snapshot that later reports a
    clean gate is the failure ``docs/hardening.md`` opens with.
    """
    path = Path(path)
    links = check_training_path(path, config=config, repo_root=repo_root)
    file_sha256 = _file_sha256(path)
    manifest = Manifest.read(path)  # re-derives and checks data_snapshot_hash
    if _file_sha256(path) != file_sha256:
        raise HeldOutViolation(
            expected="a manifest file unchanged while it was opened",
            actual="its bytes changed between the hash and the read",
            detail=f"{path}: refusing, so a recorded train_manifest_sha256 is the file read",
        )
    assert_manifest_trainable(manifest, config=config, path=path)
    _assert_mac_only(path, file_sha256, run_target)

    if isinstance(manifest.status, NotRun):
        if not allow_not_run_snapshot:
            raise HeldOutViolation(
                expected="a data snapshot whose pipeline status is 'ran'",
                actual="not_run",
                detail=(
                    f"{path}: {manifest.status.reason}. Training on an unverified snapshot "
                    "and then reporting a clean gate is the exact failure the tri-state "
                    "exists to prevent. Pass allow_not_run_snapshot=True to proceed "
                    "deliberately; the reason stays in the ledger row."
                ),
            )
    elif not manifest.status.passed:
        # Refusing `not_run` while admitting `ran, passed=false` stops the weaker signal
        # and waves the stronger one through: "could not be checked" is turned away,
        # "was checked and is bad" is not. There is deliberately no override -- the
        # `allow_not_run_snapshot` escape hatch answers "the check could not run", and
        # widening it to cover a gate that ran and failed would be a rule 2 change made
        # from the reading side.
        detail = f"{path}: the snapshot's own pipeline ran and failed"
        if manifest.status.detail:
            detail += f" -- {manifest.status.detail}"
        raise HeldOutViolation(
            expected="a data snapshot whose pipeline status is 'ran' and passed",
            actual="ran, passed=false",
            detail=(
                detail + ". Rebuild the snapshot or fix the gate it failed; there is no "
                "flag that admits it, and allow_not_run_snapshot does not."
            ),
        )
    snapshot_status: TriState = manifest.status

    return TrainingData(
        manifest=manifest,
        path=path,
        data_snapshot_hash=manifest.snapshot_hash(),
        manifest_file_sha256=file_sha256,
        checks={
            "path_not_held_out": Ran(
                passed=True, value=str(path),
                detail=(
                    "no configured held-out root and no held-out path marker matched"
                    + _links_note(links)
                ),
            ),
            "manifest_split_trainable": Ran(passed=True, value=manifest.split),
            "no_held_out_families": Ran(
                passed=True, n=len(manifest.entries), n_total=len(manifest.entries),
                detail=f"held-out families: {sorted(config.held_out_families)}",
            ),
            "snapshot_status": snapshot_status,
        },
    )


def _assert_mac_only(path: Path, file_sha256: str, run_target: RunTarget) -> None:
    """The Mac-only rule over the manifest file just admitted. Read from the raw entries, since
    the optional ``source`` is not a :class:`~qd_data.manifest.ManifestEntry` field, and from the
    same bytes the door hashed (a changed file is refused, as above)."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != file_sha256:
        raise HeldOutViolation(
            expected="a manifest file unchanged while it was opened",
            actual="its bytes changed between the hash and the Mac-only read",
            detail=f"{path}: refusing, so the rule is applied to the file admitted",
        )
    raw = json.loads(data)
    entries = [
        (str(e["source_id"]), str(e["licence_id"]), e.get("source"))
        for e in raw.get("entries", ())
    ]
    refusal = check_mac_only(entries, raw.get("adapter_visibility"), run_target)
    if refusal is not None:
        raise HeldOutViolation(
            expected="real Vani rows opened only on the Mac into a private adapter",
            actual=run_target.value,
            detail=f"{path}: {refusal}",
        )


def _links_note(links: MemberLinks) -> str:
    """What the check detail says about a multiply-linked member (empty for a single name)."""
    if links.count <= 1:
        return ""
    absent = "".join(f"; held-out root absent: {r}" for r in links.absent_roots)
    return (
        f"; st_nlink = {links.count} and no held-out file has another name (admitted, counted)"
        + absent
    )


def held_out_check_report(
    paths: list[Path] | tuple[Path, ...], *, config: DataConfig, repo_root: Path
) -> TriState:
    """Run the path check over several paths and report one tri-state.

    Over an empty list this is ``NotRun``, never a pass: ``aggregate([])`` returns
    ``NotRun`` for the same reason, and "we checked no paths" must not read as "no
    path was held out".
    """
    paths = tuple(paths)
    if not paths:
        return NotRun(
            reason=(
                "held-out path check ran over zero paths; nothing was inspected, so "
                "nothing was cleared"
            )
        )
    violations: list[str] = []
    linked = 0
    absent: set[Path] = set()
    scan = HeldOutLinkScan(config=config, repo_root=repo_root)  # one walk for the whole report
    for p in paths:
        try:
            found = check_training_path(p, config=config, repo_root=repo_root, scan=scan)
        except HeldOutViolation as exc:
            violations.append(f"{p}: {exc.detail}")
        else:
            linked += found.count > 1
            absent.update(found.absent_roots)
    detail = "; ".join(violations[:5])
    if linked and not violations:
        detail = (
            f"{linked} of {len(paths)} path(s) have st_nlink > 1 and no held-out file has another "
            "name (admitted, counted)"
        ) + "".join(f"; held-out root absent: {r}" for r in sorted(absent))
    return Ran(
        passed=not violations,
        value=len(violations),
        n=len(paths),
        n_total=len(paths),
        detail=detail,
    )


class PreflightRefusal(ValueError):
    """Raised when the shared training preflight gate refuses to admit a run.

    Covers missing binaries, missing target sets, FAILED verdicts, NOT_RUN verdicts,
    timeouts, and malformed tool output. Never swallowed as a pass.
    """


@dataclass(frozen=True, slots=True)
class PreflightResult:
    """Recorded exit codes and outputs from a passing shared preflight gate run."""

    train_data_exit: int
    preflight_exit: int
    prereg_bind_exit: int | None
    train_data_stdout: str
    preflight_stdout: str
    prereg_bind_stdout: str | None


def _resolve_preflight_binary(
    name: str,
    *,
    explicit: Path | None,
    env_var: str,
    repo_root: Path,
) -> Path:
    """Locate an executable preflight binary, failing closed (NOT_RUN) when absent."""
    if explicit is not None:
        candidate = Path(explicit)
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise PreflightRefusal(f"NOT_RUN: {name} binary is not executable: {candidate}")
        return candidate
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        candidate = Path(env_val)
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise PreflightRefusal(
                f"NOT_RUN: {env_var}={candidate} is not an executable file for {name}"
            )
        return candidate
    for rel in (Path("target") / "release" / name, Path("target") / "debug" / name):
        candidate = repo_root / rel
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    on_path = shutil.which(name)
    if on_path:
        return Path(on_path)
    raise PreflightRefusal(
        f"NOT_RUN: {name} binary not found (checked explicit override, ${env_var}, "
        f"{repo_root / 'target' / 'release' / name}, {repo_root / 'target' / 'debug' / name}, "
        "and PATH)"
    )


def _run_preflight_subprocess(
    name: str,
    argv: list[str],
    *,
    timeout_s: float,
    require_result_pass: bool,
    not_run_codes: frozenset[int],
) -> subprocess.CompletedProcess[str]:
    try:
        done = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PreflightRefusal(
            f"NOT_RUN: {name} timed out after {timeout_s:g}s"
        ) from exc
    except OSError as exc:
        raise PreflightRefusal(f"NOT_RUN: {name} could not be launched: {exc}") from exc

    lines = [line.strip() for line in done.stdout.splitlines() if line.strip()]
    last = lines[-1] if lines else ""
    if done.returncode == 0 and (not require_result_pass or last == "RESULT: PASS"):
        return done
    if done.returncode in not_run_codes:
        verdict = "NOT_RUN"
    elif done.returncode == 1:
        verdict = "FAILED"
    elif done.returncode == 2:
        verdict = "usage error"
    else:
        verdict = "unexpected exit"
    detail = f"{verdict}: {name} exit {done.returncode}"
    if require_result_pass:
        detail += f", last line {last!r} (RESULT: PASS is required)"
    output = "\n".join(part for part in (done.stdout.strip(), done.stderr.strip()) if part)
    if output:
        detail += f"\n{output}"
    raise PreflightRefusal(detail)


def _preflight_args_specify_hardware_target(preflight_args: Sequence[str]) -> bool:
    return any(
        arg == "--hardware-target" or arg.startswith("--hardware-target=")
        for arg in preflight_args
    )


def run_training_preflight(
    *,
    train_shards: Path,
    benchmark_targets: Sequence[str],
    repo_root: Path,
    run_target: RunTarget | str | None = None,
    manifest: Path | None = None,
    examples: Path | None = None,
    prereg: Path | None = None,
    shard_dir: Path | None = None,
    require_prereg: bool = False,
    require_all_preflight: bool = True,
    hardware_target: str | None = None,
    artifacts: Path | None = None,
    model_config: Path | None = None,
    preflight_args: Sequence[str] = (),
    train_data_bin: Path | None = None,
    preflight_bin: Path | None = None,
    prereg_bind_bin: Path | None = None,
    timeout_s: float = DEFAULT_PREFLIGHT_TIMEOUT_S,
) -> PreflightResult:
    """Run ``qd-train-data``, ``qd-preflight``, and (when configured) ``qd-prereg-bind``.

    Fails closed via :class:`PreflightRefusal` on any missing binary, empty/malformed
    ``benchmark_targets``, unknown ``hardware_target``, ``FAILED`` verdict, ``NOT_RUN``
    verdict, timeout, or missing ``RESULT: PASS`` marker. Call this before opening training
    shards or initializing any model or GPU device.
    """
    if hardware_target is not None:
        if not isinstance(hardware_target, str) or hardware_target not in VALID_HARDWARE_TARGETS:
            raise PreflightRefusal(
                f"NOT_RUN: unknown hardware_target {hardware_target!r} "
                "(expected cuda, mac, or cpu)"
            )
        resolved_hardware_target: str | None = hardware_target
    elif (
        not _preflight_args_specify_hardware_target(preflight_args)
        and (
            run_target is RunTarget.MAC
            or (isinstance(run_target, str) and run_target == RunTarget.MAC.value)
        )
    ):
        resolved_hardware_target = RunTarget.MAC.value
    else:
        resolved_hardware_target = None

    targets = tuple(benchmark_targets)
    if not targets:
        raise PreflightRefusal(
            "NOT_RUN: benchmark_targets is empty; qd-train-data requires at least one "
            "--target NAME=FILE benchmark set"
        )
    for item in targets:
        name, sep, path_str = item.partition("=")
        if not sep or not name.strip() or not path_str.strip():
            raise PreflightRefusal(
                f"NOT_RUN: malformed benchmark target {item!r}; expected NAME=FILE"
            )

    td_bin = _resolve_preflight_binary(
        "qd-train-data",
        explicit=train_data_bin,
        env_var=TRAIN_DATA_BIN_ENV,
        repo_root=repo_root,
    )
    td_argv = [str(td_bin), "--train", str(train_shards)]
    if examples is not None:
        td_argv.extend(["--examples", str(examples)])
    if manifest is not None:
        td_argv.extend(["--manifest", str(manifest)])
    if run_target is not None:
        target_str = run_target.value if isinstance(run_target, RunTarget) else str(run_target)
        td_argv.extend(["--run-target", target_str])
    for item in targets:
        td_argv.extend(["--target", item])
    td_done = _run_preflight_subprocess(
        "qd-train-data",
        td_argv,
        timeout_s=timeout_s,
        require_result_pass=True,
        not_run_codes=frozenset({3}),
    )

    pf_bin = _resolve_preflight_binary(
        "qd-preflight",
        explicit=preflight_bin,
        env_var=PREFLIGHT_BIN_ENV,
        repo_root=repo_root,
    )
    pf_argv = [str(pf_bin)]
    if require_all_preflight:
        pf_argv.append("--require-all")
    if resolved_hardware_target is not None:
        pf_argv.extend(["--hardware-target", resolved_hardware_target])
    if artifacts is not None:
        pf_argv.extend(["--artifacts", str(artifacts), "--root", str(repo_root)])
    if model_config is not None:
        pf_argv.extend(["--model-config", str(model_config)])
    pf_argv.extend(preflight_args)
    pf_done = _run_preflight_subprocess(
        "qd-preflight",
        pf_argv,
        timeout_s=timeout_s,
        require_result_pass=False,
        not_run_codes=frozenset({2, 3}),
    )

    if require_prereg and prereg is None:
        raise PreflightRefusal(
            "NOT_RUN: prereg path is required for qd-prereg-bind; refusing to train unbound"
        )
    pb_exit: int | None = None
    pb_stdout: str | None = None
    if prereg is not None:
        pb_bin = _resolve_preflight_binary(
            "qd-prereg-bind",
            explicit=prereg_bind_bin,
            env_var=PREREG_BIND_BIN_ENV,
            repo_root=repo_root,
        )
        pb_argv = [
            str(pb_bin),
            "--prereg",
            str(prereg),
            "--shard-dir",
            str(shard_dir if shard_dir is not None else train_shards),
            "--repo",
            str(repo_root),
        ]
        pb_done = _run_preflight_subprocess(
            "qd-prereg-bind",
            pb_argv,
            timeout_s=timeout_s,
            require_result_pass=True,
            not_run_codes=frozenset({3}),
        )
        pb_exit = pb_done.returncode
        pb_stdout = pb_done.stdout

    return PreflightResult(
        train_data_exit=td_done.returncode,
        preflight_exit=pf_done.returncode,
        prereg_bind_exit=pb_exit,
        train_data_stdout=td_done.stdout,
        preflight_stdout=pf_done.stdout,
        prereg_bind_stdout=pb_stdout,
    )


def admit_shard_directory(
    shard_dir: Path,
    *,
    manifest: Path | None,
    config: DataConfig,
    repo_root: Path,
    run_target: RunTarget,
    allow_not_run_snapshot: bool = False,
    allow_stale_code: bool = False,
    expect_rev: str | None = None,
    admit_purpose: str | None = None,
) -> tuple[TrainingData, ShardHeader]:
    """Admit a shard directory through both ``open_training_data`` and ``assert_shard_trainable``.

    Fails closed on manifest-less shard paths, held-out paths/splits/families, snapshot hash
    mismatches, or tampered shard header/payload files.
    """
    from .artifacts import ShardContractViolation, ShardHeader, assert_shard_trainable

    shard_dir = Path(shard_dir)
    assert_path_not_held_out(shard_dir, config=config, repo_root=repo_root)
    if manifest is None:
        raise HeldOutViolation(
            expected="a train manifest path alongside the shard directory",
            actual="None",
            detail=(
                f"{shard_dir}: manifest-less shard paths are refused; every shard set must be "
                "admitted through open_training_data and assert_shard_trainable."
            ),
        )
    data = open_training_data(
        manifest,
        config=config,
        repo_root=repo_root,
        run_target=run_target,
        allow_not_run_snapshot=allow_not_run_snapshot,
    )
    header_path = shard_dir / "header.json"
    if not header_path.is_file():
        raise ShardContractViolation(
            f"{shard_dir}: missing header.json; raw shard files may not be read directly"
        )
    try:
        raw_header = json.loads(header_path.read_text(encoding="utf-8"))
        header = ShardHeader.from_json(raw_header)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ShardContractViolation(f"{header_path}: invalid shard header: {exc}") from exc

    if header.data_snapshot_hash != data.data_snapshot_hash:
        raise ShardContractViolation(
            f"{shard_dir}: header data_snapshot_hash {header.data_snapshot_hash!r} does not "
            f"match manifest {manifest} ({data.data_snapshot_hash!r})"
        )
    recorded_shard_hash = raw_header.get("shard_hash")
    if isinstance(recorded_shard_hash, str) and recorded_shard_hash != header.shard_hash():
        raise ShardContractViolation(
            f"{shard_dir}: recorded shard_hash {recorded_shard_hash!r} does not match "
            f"re-derived {header.shard_hash()!r} (tampered header.json)"
        )
    assert_shard_trainable(
        header,
        config=config,
        path=shard_dir,
        repo_root=repo_root,
        allow_stale_code=allow_stale_code,
        expect_rev=expect_rev,
        admit_purpose=admit_purpose,
    )
    # Verify payload files referenced by sequence_index.json when present so tampered shard
    # payloads fail closed before training reads any tensor.
    seq_index_path = shard_dir / "sequence_index.json"
    if seq_index_path.is_file():
        try:
            seq_index = json.loads(seq_index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ShardContractViolation(
                f"{seq_index_path}: unreadable sequence_index.json: {exc}"
            ) from exc
        if isinstance(seq_index, dict):
            for bucket_name, entry in seq_index.items():
                if not isinstance(entry, dict):
                    continue
                for key, expected_sha in entry.items():
                    if not (key.endswith("_sha256") and isinstance(expected_sha, str)):
                        continue
                    stem = key.removesuffix("_sha256")
                    member = shard_dir / f"{bucket_name}_{stem}.npy"
                    if not member.is_file():
                        member = shard_dir / f"{stem}.npy"
                    if member.is_file() and _file_sha256(member) != expected_sha:
                        raise ShardContractViolation(
                            f"{member}: sha256 mismatch against {seq_index_path} "
                            "(tampered shard payload)"
                        )
    return data, header
