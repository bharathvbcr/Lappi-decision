"""The rule that real Vani rows train only on the Mac, and only into a private adapter (owner
ruling 12): the Python twin of ``qd_train::pool_rule`` (Rust), its one owner.

The training door (:func:`qd_train.data_access.open_training_data`) applies it with no exception
path: a manifest holding any ``vani-agreed`` entry opens only for :attr:`RunTarget.MAC` and only
when it states ``adapter_visibility: "private"``. Every production caller passes
:func:`this_host`, so no flag or literal can claim the Mac on another host.

``crates/qd-train/tests/fixtures/pool_rule_cases.json`` is the one table of cases both sides read
(``python/tests/test_pool_rule.py``, ``crates/qd-train/tests/pool_rule.rs``); the visibility
parse is :func:`qd_data.licences.parse_visibility`, pinned by the same table.

Security impact: narrows only. A trainer opened on real rows off the Mac, which nothing at the
door refused before, is refused; nothing refused before is admitted.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from enum import Enum
from typing import Final

from qd_data.licences import AdapterVisibility, parse_visibility

__all__ = [
    "VANI_AGREED_SOURCE",
    "RunTarget",
    "check_mac_only",
    "entry_is_vani_agreed",
    "is_vani_agreed",
    "this_host",
]

#: The source id of a row both Vani teachers agreed on (``qd_prep::vani_pool`` writes it).
VANI_AGREED_SOURCE: Final[str] = "vani-agreed"

#: What may follow the agreed source in a sub-source id (``vani-agreed/role_fit``).
_SUB_SOURCE_SEPARATORS: Final[tuple[str, ...]] = ("/", ":", ".", "-", "_", " ")


class RunTarget(Enum):
    """Where the process asking trains. The door has no exception path, so a cloud-train-rows
    exception is not a target here: every target but the Mac is refused real rows alike."""

    MAC = "mac"
    CLOUD = "cloud"


def this_host(platform: str = sys.platform) -> RunTarget:
    """:attr:`RunTarget.MAC` on macOS (``sys.platform == "darwin"``), :attr:`RunTarget.CLOUD`
    anywhere else. ``platform`` is a parameter only so the shared table can pin the mapping."""
    return RunTarget.MAC if platform == "darwin" else RunTarget.CLOUD


def is_vani_agreed(source: str) -> bool:
    """A source id (or ``source``, or licence id) naming the real-Vani row source: the agreed
    source itself or a sub-source under it (``vani-agreed/role_fit``, ``vani-agreed:seniority``)."""
    key = source.strip().lower()
    if not key.startswith(VANI_AGREED_SOURCE):
        return False
    rest = key[len(VANI_AGREED_SOURCE):]
    return rest == "" or rest.startswith(_SUB_SOURCE_SEPARATORS)


def entry_is_vani_agreed(source_id: str, licence_id: str, source: object = None) -> bool:
    """One manifest entry, read from its ``source_id``, its ``licence_id`` and its optional
    ``source``. A non-string ``source`` is ignored, as the Rust reading ignores it."""
    return (
        is_vani_agreed(source_id)
        or is_vani_agreed(licence_id)
        or (isinstance(source, str) and is_vani_agreed(source))
    )


def check_mac_only(
    entries: Iterable[tuple[str, str, object]], visibility: object, target: RunTarget
) -> str | None:
    """``None`` when the manifest holds no ``vani-agreed`` entry, or holds some and the target is
    the Mac and ``adapter_visibility`` is ``"private"``; otherwise the refusal. Absent reads as
    public. Raises ``TypeError`` for a target that is not a :class:`RunTarget`."""
    if not isinstance(target, RunTarget):
        raise TypeError(f"run_target must be a RunTarget, got {target!r}")
    n = sum(entry_is_vani_agreed(s, lic, src) for s, lic, src in entries)
    if n == 0:
        return None
    if target is not RunTarget.MAC:
        return (
            f"{n} {VANI_AGREED_SOURCE} rows and the run target is {target.value}: real Vani rows "
            "train only on the Mac (ruling 12), and the training door has no exception path"
        )
    try:
        parsed = parse_visibility(visibility)
    except ValueError as exc:
        return f"{n} {VANI_AGREED_SOURCE} rows and {exc}"
    if parsed is not AdapterVisibility.PRIVATE:
        return (
            f"{n} {VANI_AGREED_SOURCE} rows and the manifest's adapter_visibility is public or "
            "absent (absent reads as public): such rows train only a private adapter"
        )
    return None
