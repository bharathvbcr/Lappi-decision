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
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from qd_data.config import DataConfig
from qd_data.errors import HeldOutViolation
from qd_data.manifest import Manifest
from qd_data.split import TRAINING_SPLITS

from .tristate import NotRun, Ran, TriState

__all__ = [
    "MAX_HELD_OUT_WALK_FILES",
    "TrainingData",
    "assert_manifest_trainable",
    "assert_path_not_held_out",
    "check_training_path",
    "held_out_check_report",
    "held_out_identities",
    "open_training_data",
]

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


def held_out_identities(*, config: DataConfig, repo_root: Path) -> frozenset[tuple[int, int]]:
    """``(st_dev, st_ino)`` of every regular file under every configured held-out root.

    The hardlink half of rule 3 (card ft-c5ea3e71, item 8; Fable's ruling): a hardlink into
    held-out data is a second name no path layer sees, but it IS the same inode. Symlinks are
    not followed. Refused, loudly, never skipped:

    * a held-out file with ``st_nlink > 1`` (it has another name somewhere this check cannot
      know is not a training member), and
    * a walk that fails or lists more than :data:`MAX_HELD_OUT_WALK_FILES` files (a check that
      could not finish is not a check that passed).

    A root that does not exist holds no file. Nothing is relinked or removed.
    """
    root_abs = _resolve(repo_root)
    found: set[tuple[int, int]] = set()

    def walk_failed(exc: OSError) -> None:
        raise HeldOutViolation(
            expected="a held-out tree the hardlink check can list completely",
            actual=f"{exc.filename}: {exc.strerror}",
            detail="CLAUDE.md rule 3: a walk that could not finish is refused, not passed.",
        )

    for root in config.held_out_roots:
        root_path = Path(root)
        absolute = _resolve(root_path if root_path.is_absolute() else root_abs / root_path)
        if not absolute.is_dir():
            continue
        for directory, _dirs, names in os.walk(absolute, followlinks=False, onerror=walk_failed):
            for name in names:
                member = os.path.join(directory, name)  # noqa: PTH118
                st = os.lstat(member)
                if not stat.S_ISREG(st.st_mode):
                    continue
                if st.st_nlink > 1:
                    raise HeldOutViolation(
                        expected="held-out files with one name (st_nlink == 1)",
                        actual=f"st_nlink = {st.st_nlink}: {member}",
                        detail=(
                            "CLAUDE.md rule 3: a held-out file with another hard link has a name "
                            "outside the held-out tree, which no path check can see. Refused, "
                            "not relinked."
                        ),
                    )
                found.add((st.st_dev, st.st_ino))
                if len(found) > MAX_HELD_OUT_WALK_FILES:
                    raise HeldOutViolation(
                        expected=f"at most {MAX_HELD_OUT_WALK_FILES} held-out files to list",
                        actual=f"more than {MAX_HELD_OUT_WALK_FILES} under {absolute}",
                        detail="CLAUDE.md rule 3: a walk that could not finish is refused.",
                    )
    return frozenset(found)


def check_training_path(path: Path, *, config: DataConfig, repo_root: Path) -> int:
    """:func:`assert_path_not_held_out`, returning the member's link count.

    ``1`` for anything that is not a regular file with more than one name. A training member
    with ``st_nlink > 1`` that shares no inode with held-out data is ADMITTED and its count
    returned, so the caller can record it (a pool twin pair is legitimate); one that shares an
    inode with a held-out file is refused.
    """
    return _check_path(path, config=config, repo_root=repo_root)


def assert_path_not_held_out(path: Path, *, config: DataConfig, repo_root: Path) -> None:
    """Layers 1 and 2, and the hardlink check. Raises :class:`HeldOutViolation`.

    ``repo_root`` is needed because ``DataConfig.held_out_roots`` are relative by
    design -- a config carrying absolute paths would be unusable on another machine,
    and a check that silently skipped a relative root would be no check at all.
    """
    _check_path(path, config=config, repo_root=repo_root)


def _check_path(path: Path, *, config: DataConfig, repo_root: Path) -> int:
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

    # Layer 6: a hardlink into held-out data. The walk runs only for a regular file with more
    # than one name, so the common (single-name) path costs one stat. A symlink is followed.
    try:
        st = resolved.stat()
    except OSError:
        return 1
    if not stat.S_ISREG(st.st_mode) or st.st_nlink <= 1:
        return 1
    if (st.st_dev, st.st_ino) in held_out_identities(config=config, repo_root=repo_root):
        raise HeldOutViolation(
            expected="a training member that is not another name for a held-out file",
            actual=f"(st_dev, st_ino) = {(st.st_dev, st.st_ino)} is held-out data: {path}",
            detail=(
                "CLAUDE.md rule 3: this file is a hard link to a file under a held-out root, so "
                "the path check cannot see that it is held-out data. Refused, not relinked."
            ),
        )
    return int(st.st_nlink)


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
    path: Path, *, config: DataConfig, repo_root: Path, allow_not_run_snapshot: bool = False
) -> TrainingData:
    """The one way a training process opens data. Refuses held-out input, loudly.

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
                    + (
                        f"; st_nlink = {links} and no inode shared with held-out data "
                        "(admitted, counted)"
                        if links > 1
                        else ""
                    )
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
    for p in paths:
        try:
            linked += check_training_path(p, config=config, repo_root=repo_root) > 1
        except HeldOutViolation as exc:
            violations.append(f"{p}: {exc.detail}")
    detail = "; ".join(violations[:5])
    if linked and not violations:
        detail = (
            f"{linked} of {len(paths)} path(s) have st_nlink > 1 and share no inode with held-out "
            "data (admitted, counted)"
        )
    return Ran(
        passed=not violations,
        value=len(violations),
        n=len(paths),
        n_total=len(paths),
        detail=detail,
    )
