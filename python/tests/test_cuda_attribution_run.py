"""tools/cuda_attribution_run.py: the stand-alone CUDA attribution diagnostic (tiny model, CPU).

Pins the registration door (one file, exactly the registered arms), row admission by sha256 pin,
the TF32 flags read back, the kernel rebinding and its read-back check, the per-arm ledger rows,
the cap's not_run arms and the Mac-side comparison. The A100 itself is not exercised here: the
fla arms are reported as not run on a host without fla.

Torch-gated; run under the Mac lock with the ml venv::

    bash tools/mac_heavy.sh attribution-tests /Users/bharath/.venvs/ml/bin/python -m pytest \\
        python/tests/test_cuda_attribution_run.py -o addopts= -q
"""

from __future__ import annotations

import functools
import hashlib
import json
import random
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="torch is an optional 'mac' extra, not in .venv")
pytest.importorskip("transformers", reason="transformers is an optional 'mac' extra")
pytest.importorskip("safetensors.torch")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "python"))

import cuda_attribution_run as att  # noqa: E402
import job_lora_run as drv  # noqa: E402
import test_backbone as tb  # noqa: E402

REAL_REGISTRATION = REPO / att.REGISTRATION_REL
VOCAB, HIDDEN = tb.TINY_VOCAB, tb.TINY_HIDDEN
TINY_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("attribution-tiny") / "snapshot"
    tb._write_tiny_snapshot(path, vocab=VOCAB, hidden=HIDDEN)
    return path


@pytest.fixture(autouse=True)
def keep_tf32():
    state = att.tf32_state()
    yield
    torch.backends.cuda.matmul.allow_tf32 = state["cuda_matmul_allow_tf32"]
    torch.backends.cudnn.allow_tf32 = state["cudnn_allow_tf32"]
    torch.set_float32_matmul_precision(state["float32_matmul_precision"])


def write_rows(d: Path, n: int, *, source: str = "synthetic") -> Path:
    rng = random.Random(0)
    d.mkdir(parents=True)
    lines = []
    for i in range(n):
        k = rng.choice([2, 3, 4])
        ids = [rng.randrange(9, VOCAB) for _ in range(rng.randrange(3, 12))]
        row = {"i": i, "slot": drv.SLOTS[i % 4], "source": source, "ids": ids,
               "label": ids[-1] % k, "k": k, "letters": rng.sample(range(1, 9), k)}
        lines.append(json.dumps(row, separators=(",", ":")))
    (d / "rows.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d


def bind_registration(tmp: Path, monkeypatch: pytest.MonkeyPatch, rows_dir: Path, n: int,
                      base_sha: str, **edit) -> Path:
    """The real registration with the rows and base pins swapped for the tiny ones, repointed as
    THE registration (the one seam tests use); ``edit`` replaces top-level keys."""
    data = json.loads(REAL_REGISTRATION.read_text(encoding="utf-8"))
    data["rows"]["rows_jsonl_sha256"] = sha(rows_dir / "rows.jsonl")
    data["rows"]["rows"] = n
    data["base"]["safetensors_sha256"] = base_sha
    data.update(edit)
    path = tmp / "registration.json"
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    monkeypatch.setattr(att, "REGISTRATION_PATH", path)
    return path


def test_the_registration_binds_one_file_and_exactly_the_registered_arms(tmp_path, monkeypatch):
    reg = att.load_registration(REAL_REGISTRATION)
    assert reg.rows_n == 4041 and reg.rows_sha256.startswith("84952b06")
    assert reg.label.startswith("quick; diagnostic; no pass bar")
    data = json.loads(REAL_REGISTRATION.read_text(encoding="utf-8"))
    copy = tmp_path / "copy.json"
    copy.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(att.AttributionRefusal, match="exactly"):
        att.load_registration(copy)
    draft = tmp_path / "x.draft.json"
    draft.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(att.AttributionRefusal, match="draft"):
        att.load_registration(draft)
    for edit, why in (
        ({"arms": data["arms"][:-1]}, "arms"),
        ({"arms": [data["arms"][1], data["arms"][0], *data["arms"][2:]]}, "arms"),
        ({"exception": "EXC-2026-11-19-J5-COLAB-TRAIN-ROWS"}, "exception"),
        ({"name": "job-model-j5-lora-quick-2026-11-19"}, "name"),
        ({"status": "Draft: later"}, "draft"),
    ):
        path = tmp_path / "r.json"
        path.write_text(json.dumps({**data, **edit}), encoding="utf-8")
        monkeypatch.setattr(att, "REGISTRATION_PATH", path)
        with pytest.raises(att.AttributionRefusal, match=why):
            att.load_registration(path)


def test_rows_are_admitted_by_their_pin_and_count_and_must_all_be_synthetic(
    tmp_path, monkeypatch, snapshot
):
    rows = write_rows(tmp_path / "rows", 8)
    reg = att.load_registration(bind_registration(tmp_path, monkeypatch, rows, 8, "ab" * 32))
    assert len(att.admit_rows(rows, reg)) == 8
    with pytest.raises(att.AttributionRefusal, match="pin"):
        att.admit_rows(rows, dataclass_replace(reg, rows_sha256="cd" * 32))
    with pytest.raises(att.AttributionRefusal, match="not 9"):
        att.admit_rows(rows, dataclass_replace(reg, rows_n=9))
    real = write_rows(tmp_path / "real", 8, source="real")
    with pytest.raises(att.AttributionRefusal, match="synthetic"):
        att.admit_rows(real, dataclass_replace(reg, rows_sha256=sha(real / "rows.jsonl")))


def dataclass_replace(obj, **kw):
    import dataclasses

    return dataclasses.replace(obj, **kw)


def test_tf32_flags_are_set_and_read_back():
    assert att.set_tf32("off") == {
        "cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False,
        "float32_matmul_precision": "highest",
    }
    assert att.set_tf32("on") == {
        "cuda_matmul_allow_tf32": True, "cudnn_allow_tf32": True,
        "float32_matmul_precision": "high",
    }
    assert att.set_tf32("as-found") == att.tf32_state()
    with pytest.raises(att.AttributionRefusal):
        att.set_tf32("maybe")


def test_bind_kernels_rebinds_each_global_to_its_unwrapped_reference_and_back():
    def make(name):
        def torch_ref(*a, **k):
            return name

        @functools.wraps(torch_ref)
        def wrapped(*a, **k):
            return "fast-" + name

        return wrapped

    table = att.module_functions()
    module = types.SimpleNamespace(**{g: make(g) for g in table.values()})
    originals = {g: getattr(module, g) for g in table.values()}
    att.bind_kernels(module, originals, frozenset({"chunk_gated_delta_rule"}))
    chunk = table["chunk_gated_delta_rule"]
    assert getattr(module, chunk) is originals[chunk].__wrapped__
    assert getattr(module, chunk)() == chunk
    for kernel, g in table.items():
        if kernel != "chunk_gated_delta_rule":
            assert getattr(module, g) is originals[g]
    att.bind_kernels(module, originals, frozenset())
    assert all(getattr(module, g) is originals[g] for g in table.values())


def test_check_binding_refuses_a_read_back_that_is_not_the_arm_s():
    ref = "transformers.models.qwen3_5.modeling_qwen3_5.x"
    fla = "fla.ops.gated_delta_rule.chunk.chunk_gated_delta_rule"
    all_fla = {k: fla for k in att.KERNELS}
    att.check_binding(all_fla, frozenset())
    one_ref = {**all_fla, "chunk_gated_delta_rule": ref}
    att.check_binding(one_ref, frozenset({"chunk_gated_delta_rule"}))
    with pytest.raises(att.AttributionRefusal, match="read-back"):
        att.check_binding(one_ref, frozenset())
    with pytest.raises(att.AttributionRefusal, match="read-back"):
        att.check_binding(all_fla, frozenset({"causal_conv1d_fn"}))
    with pytest.raises(att.AttributionRefusal, match="read-back"):
        att.check_binding({**all_fla, "causal_conv1d_fn": "unreadable: x"}, frozenset())


def run_world(tmp_path, monkeypatch, snapshot, cap):
    rows = write_rows(tmp_path / "rows", 12)
    reg = bind_registration(tmp_path, monkeypatch, rows, 12, sha(snapshot / "model.safetensors"))
    spec = tb._tiny_spec(VOCAB, HIDDEN)
    cfg = att.RunConfig(reg, rows, snapshot, TINY_DEVICE, tmp_path / "out", cap)
    return cfg, att.run(cfg, spec_from_checkpoint=lambda _p: spec)


def test_a_run_writes_a_row_per_arm_and_fails_every_arm_whose_binding_the_host_cannot_give(
    tmp_path, monkeypatch, snapshot
):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    before = {g: getattr(mq, g) for g in att.module_functions().values()}
    cfg, end = run_world(tmp_path, monkeypatch, snapshot, 600.0)
    assert all(getattr(mq, g) is fn for g, fn in before.items()), "globals restored"
    rows = [json.loads(x) for x in (cfg.out / "ledger.jsonl").read_text().splitlines()]
    kinds = [r["kind"] for r in rows]
    assert kinds == ["cuda-attribution-started", *["cuda-attribution-arm"] * 7,
                     "cuda-attribution-ended"]
    arms = {r["arm"]: r for r in rows[1:8]}
    assert list(arms) == [a.id for a in att.ARMS]
    load = json.loads(arms["a1-as-found-fla"]["load_kernels"])
    host_reference = frozenset(k for k, v in load.items() if v.startswith(
        "transformers.models.qwen3_5.modeling_qwen3_5."))
    for arm in att.ARMS:
        r = arms[arm.id]
        # an arm runs exactly when its binding is reachable: its reference set covers what the
        # host could not give fast
        reachable = host_reference <= arm.reference
        assert r["status"] == ("completed" if reachable else "failed"), (arm.id, r)
        if reachable:
            assert r["vec_sha256"] == sha(cfg.out / f"vec-{arm.id}.f32")
            assert set(json.loads(r["kernels"])) == set(att.KERNELS)
        else:
            assert "read-back" in r["reason"]
    assert arms["a5-reference-all-tf32-off"]["status"] == "completed"
    assert arms["a5-reference-all-tf32-off"]["tf32"]["float32_matmul_precision"] == "highest"
    index = json.loads((cfg.out / "index.json").read_text())
    assert end["arms"] == index["arms"] and index["ordinals"] == list(range(12))
    ref = cfg.out / "vec-a5-reference-all-tf32-off.f32"
    report = att.compare(cfg.out, ref)
    assert report["vs_reference"]["a5-reference-all-tf32-off"]["top1_flips"] == 0
    assert report["vs_reference"]["a5-reference-all-tf32-off"]["max_row_rel_l2"] == 0.0
    with pytest.raises(att.AttributionRefusal, match="already"):
        att.run(cfg)


def test_the_cap_marks_every_arm_it_reaches_not_run(tmp_path, monkeypatch, snapshot):
    cfg, end = run_world(tmp_path, monkeypatch, snapshot, 1e-9)
    assert {a["status"] for a in end["arms"].values()} == {"not_run"}
    assert not list(cfg.out.glob("vec-*.f32"))
