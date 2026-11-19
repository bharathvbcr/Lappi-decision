"""tools/job_lora_run.py: the J5 quick arm's CUDA LoRA driver (tiny model, CPU, no download).

Pins the doors (registration, rows export, base), the readout (the K option letters' tied
embedding rows, masked softmax over K), deterministic batching, the adapter-only checkpoint, the
loss going down, the cap's killed row, the smoke modes and J3's fixed probe. CUDA and MPS are not
exercised here: reported as not run.

Torch-gated; run under the Mac lock with the ml venv::

    bash tools/mac_heavy.sh j5-driver-tests /Users/bharath/.venvs/ml/bin/python -m pytest \
        python/tests/test_job_lora_run.py -o addopts= -q
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="torch is an optional 'mac' extra, not in .venv")
pytest.importorskip("transformers", reason="transformers is an optional 'mac' extra")
safetensors_torch = pytest.importorskip("safetensors.torch")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "python"))

import job_lora_run as drv  # noqa: E402
import numpy as np  # noqa: E402
import test_backbone as tb  # noqa: E402

from qd_train import lora  # noqa: E402

REAL_REGISTRATION = REPO / drv.REGISTRATION_REL
VOCAB, HIDDEN = tb.TINY_VOCAB, tb.TINY_HIDDEN
HEX = "ab" * 32

# Where the tiny model runs. Where causal-conv1d's CUDA extension is installed (stack/train.lock,
# the Colab VM) transformers routes Qwen3.5's short conv through it for every device, and it refuses
# CPU tensors ("Expected x.is_cuda() to be true", 8 tests, Colab A100 2026-11-19). So the tiny model
# runs on CUDA when a GPU is present and on CPU otherwise (the Mac ml venv has no causal-conv1d).
TINY_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- fixtures ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("j5-tiny") / "snapshot"
    tb._write_tiny_snapshot(path, vocab=VOCAB, hidden=HIDDEN)
    return path


@pytest.fixture(autouse=True)
def tiny_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = tb._tiny_spec(VOCAB, HIDDEN)
    real = drv.load_base
    monkeypatch.setattr(
        drv, "load_base", lambda *a, **k: real(*a, **{**k, "spec_from_checkpoint": lambda _p: spec})
    )


def make_rows(n: int, *, seed: int = 0, source: str = "synthetic") -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        k = rng.choice([2, 3, 4])
        ids = [rng.randrange(9, VOCAB) for _ in range(rng.randrange(3, 12))]
        rows.append(
            {
                "i": i,
                "slot": drv.SLOTS[i % 4],
                "source": source,
                "ids": ids,
                "label": ids[-1] % k,
                "k": k,
                "letters": rng.sample(range(1, 9), k),
            }
        )
    return rows


def fake_registration(tmp: Path, monkeypatch: pytest.MonkeyPatch, base_sha: str, **edit) -> Path:
    """The real registration with the base pin swapped for the tiny snapshot's sha, repointed as THE
    registration (the one seam tests use); ``edit`` replaces top-level keys."""
    data = json.loads(REAL_REGISTRATION.read_text(encoding="utf-8"))
    data["base"]["safetensors_sha256"] = base_sha
    data.update(edit)
    path = tmp / "registration.json"
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    monkeypatch.setattr(drv, "REGISTRATION_PATH", path)
    return path


def write_export(
    tmp: Path,
    rows: list[dict],
    reg: Path,
    base_sha: str,
    *,
    scope: str = "train",
    manifest_edit=None,
    rows_edit=None,
    name: str = "export",
) -> Path:
    d = tmp / name
    d.mkdir()
    lines = [json.dumps(r, separators=(",", ":")) for r in rows]
    if rows_edit:
        lines = rows_edit(lines)
    (d / "rows.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pins = {
        "agreed_rows_sha256": "4168c44e386ac3c4cd5c218d37193ecd9dc1c9866770a48868b0d525e31b0148",
        "pool_report_sha256": "c146051022d5b05305ffb673cc1e4f5cb6ba15aa5aabc2316f4839d39f81988d",
        "floor_rows_sha256": "8c8a8472bdd9f54c27662b7b24c339ec9cc933729653adcc39e6d694d4b51311",
        "base_safetensors_sha256": base_sha,
        "tokenizer_json_sha256": HEX,
    }
    manifest = {
        "format": drv.ROWS_FORMAT,
        "exception": drv.EXCEPTION_ID,
        "registration": drv.REGISTRATION_REL,
        "registration_sha256": sha(reg),
        "split": "train",
        "redacted": True,
        "run_target": drv.RUN_TARGET,
        "rows_scope": scope,
        "pins": pins,
        "counts": {
            "rows": len(rows),
            "by_slot": {
                s: sum(r["slot"] == s for r in rows)
                for s in drv.SLOTS
                if any(r["slot"] == s for r in rows)
            },
            "by_source": {s: sum(r["source"] == s for r in rows) for s in drv.SOURCES},
            "max_len": max(len(r["ids"]) for r in rows),
        },
        "files": [
            {
                "name": "rows.jsonl",
                "sha256": sha(d / "rows.jsonl"),
                "bytes": (d / "rows.jsonl").stat().st_size,
            }
        ],
        "code_commit": "0" * 40,
    }
    if manifest_edit:
        manifest_edit(manifest)
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return d


@pytest.fixture
def world(tmp_path, monkeypatch, snapshot):
    base_sha = sha(snapshot / "model.safetensors")
    reg = fake_registration(tmp_path, monkeypatch, base_sha)
    return tmp_path, reg, base_sha


def cfg_for(rows_dir: Path, snapshot: Path, out: Path, reg: Path, **over) -> drv.RunConfig:
    base = dict(
        mode="train",
        registration=reg,
        rows_dir=rows_dir,
        base=snapshot,
        device=TINY_DEVICE,
        dtype="fp32",
        seed=0,
        epochs=1,
        max_batch_tokens=64,
        out=out,
        wall_clock_cap_s=600.0,
    )
    base.update(over)
    return drv.RunConfig(**base)


def ledger_rows(out: Path) -> list[dict]:
    return [
        json.loads(line) for line in (out / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    ]


# --- the doors -----------------------------------------------------------------------------------


def test_the_registration_s_fields_load_and_a_draft_a_copy_and_a_wrong_exception_do_not(
    tmp_path, monkeypatch
):
    # The committed file is stopped (test below); its fields are read through a repointed copy.
    bound = tmp_path / "registration.json"
    bound.write_text(REAL_REGISTRATION.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(drv, "REGISTRATION_PATH", bound)
    reg = drv.load_registration(bound)
    assert (reg.epochs, reg.batch_tokens, reg.seeds) == (
        3,
        16384,
        (0, 1, 2),
    ) and reg.label.startswith("quick; exploratory")
    draft = tmp_path / "job-model-j5-lora-quick-preregistered.draft.json"
    draft.write_text(REAL_REGISTRATION.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(drv.JobLoraRefusal, match="draft"):
        drv.load_registration(draft)
    copy = tmp_path / "copy.json"
    copy.write_text(REAL_REGISTRATION.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(drv.JobLoraRefusal, match="exactly"):
        drv.load_registration(copy)
    data = json.loads(REAL_REGISTRATION.read_text(encoding="utf-8"))
    for edit, why in (
        ({"status": "Draft: proposal"}, "draft"),
        ({"exception": "EXC-other"}, "exception"),
    ):
        (tmp_path / "r.json").write_text(json.dumps({**data, **edit}), encoding="utf-8")
        monkeypatch.setattr(drv, "REGISTRATION_PATH", tmp_path / "r.json")
        with pytest.raises(drv.JobLoraRefusal, match=why):
            drv.load_registration(tmp_path / "r.json")


@pytest.mark.parametrize("mode", ["train", "smoke-parity", "smoke-logits"])
def test_the_stopped_j5_registration_is_refused_by_every_model_mode(tmp_path, snapshot, mode):
    """J5 stopped at its smoke step 2 (ledger kind job-model-j5-quick-smoke-verdict). Rule 2: a stop
    is reported, not worked around, so no model mode runs on the committed file again."""
    with pytest.raises(drv.JobLoraRefusal, match="stopped"):
        drv.load_registration(REAL_REGISTRATION)
    out = tmp_path / "out"
    cfg = cfg_for(tmp_path / "rows", snapshot, out, REAL_REGISTRATION, mode=mode)
    with pytest.raises(drv.JobLoraRefusal, match="stopped"):
        drv.run(cfg)
    assert not out.exists()


def test_a_good_export_is_admitted(world):
    tmp, reg, base_sha = world
    d = write_export(tmp, make_rows(12), reg, base_sha)
    adm = drv.admit_rows(d, drv.load_registration(reg))
    assert (
        len(adm.rows) == 12
        and adm.scope == "train"
        and adm.manifest_sha256 == sha(d / "manifest.json")
    )


@pytest.mark.parametrize(
    "why,match,manifest_edit,rows_edit",
    [
        ("wrong format", "format", lambda m: m.update(format="qd-j5-colab-rows.v0"), None),
        ("missing exception", "exception", lambda m: m.pop("exception"), None),
        ("wrong exception", "exception", lambda m: m.update(exception="EXC-x"), None),
        ("bad scope", "rows_scope", lambda m: m.update(rows_scope="val"), None),
        ("not redacted", "redacted", lambda m: m.update(redacted=False), None),
        ("val split", "split", lambda m: m.update(split="val"), None),
        ("plain cloud target", "run_target", lambda m: m.update(run_target="cloud"), None),
        (
            "pin moved",
            "pin agreed_rows_sha256",
            lambda m: m["pins"].update(agreed_rows_sha256=HEX),
            None,
        ),
        (
            "registration sha",
            "registration_sha256",
            lambda m: m.update(registration_sha256=HEX),
            None,
        ),
        ("counts lie", "counts", lambda m: m["counts"].update(rows=99), None),
        (
            "extra listed file",
            "exactly rows.jsonl",
            lambda m: m["files"].append({"name": "x"}),
            None,
        ),
        ("bad file sha", "sha256", lambda m: m["files"][0].update(sha256=HEX), None),
        (
            "row with a posting key",
            "keys",
            None,
            lambda ls: [json.dumps({**json.loads(ls[0]), "posting_key": "p"}), *ls[1:]],
        ),
        (
            "row with a reading",
            "keys",
            None,
            lambda ls: [json.dumps({**json.loads(ls[0]), "reading": "x"}), *ls[1:]],
        ),
    ],
)
def test_a_bad_export_is_refused(world, why, match, manifest_edit, rows_edit):
    tmp, reg, base_sha = world
    rows = make_rows(8)
    d = write_export(tmp, rows, reg, base_sha, manifest_edit=manifest_edit, rows_edit=rows_edit)
    if (
        rows_edit
    ):  # the manifest must still describe the (altered) bytes so the row check is what refuses
        m = json.loads((d / "manifest.json").read_text())
        m["files"][0].update(sha256=sha(d / "rows.jsonl"), bytes=(d / "rows.jsonl").stat().st_size)
        (d / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(drv.JobLoraRefusal, match=match):
        drv.admit_rows(d, drv.load_registration(reg))


def test_a_file_changed_after_the_manifest_is_refused_and_so_is_an_extra_file(world):
    tmp, reg, base_sha = world
    d = write_export(tmp, make_rows(8), reg, base_sha)
    (d / "notes.txt").write_text("x")
    with pytest.raises(drv.JobLoraRefusal, match="not exactly"):
        drv.admit_rows(d, drv.load_registration(reg))
    (d / "notes.txt").unlink()
    (d / "rows.jsonl").write_text((d / "rows.jsonl").read_text().replace("0", "1", 1))
    with pytest.raises(drv.JobLoraRefusal, match="sha256"):
        drv.admit_rows(d, drv.load_registration(reg))


@pytest.mark.parametrize(
    "edit,match",
    [
        (lambda r: r.update(label=r["k"]), "label"),
        (lambda r: r.update(i=5), "ordinal"),
        (lambda r: r.update(slot="career.kb_match"), "slot"),
        (lambda r: r.update(letters=[1, 1]), "letters"),
        (lambda r: r.update(ids=[]), "ids"),
        (lambda r: r.update(source="teacher"), "source"),
    ],
)
def test_a_malformed_row_is_refused(edit, match):
    row = make_rows(1)[0]
    edit(row)
    with pytest.raises(drv.JobLoraRefusal, match=match):
        drv.parse_row(row, 0, "t")


@pytest.mark.parametrize("scope", ["synthetic-only", "parity-floor"])
def test_a_synthetic_scope_refuses_a_real_row(world, scope):
    tmp, reg, base_sha = world
    d = write_export(tmp, make_rows(6, source="real"), reg, base_sha, scope=scope)
    with pytest.raises(drv.JobLoraRefusal, match="synthetic"):
        drv.admit_rows(d, drv.load_registration(reg))


def test_parity_floor_is_read_by_smoke_parity_only_and_smoke_parity_reads_nothing_else(world):
    import dataclasses as dc

    tmp, reg_path, base_sha = world
    reg = drv.load_registration(reg_path)
    par = drv.admit_rows(
        write_export(tmp, make_rows(8), reg_path, base_sha, scope="parity-floor", name="p"), reg
    )
    syn = drv.admit_rows(
        write_export(tmp, make_rows(8), reg_path, base_sha, scope="synthetic-only", name="s"), reg
    )
    full = drv.admit_rows(write_export(tmp, make_rows(8), reg_path, base_sha, name="f"), reg)
    base = cfg_for(Path("rows"), Path("base"), tmp / "o", reg_path)
    parity = dc.replace(base, mode="smoke-parity")
    assert drv.check_config(parity, reg, par) is not None
    assert drv.check_config(dc.replace(parity, reference_vec=tmp / "ref.f32"), reg, par) is not None
    for adm in (syn, full):
        with pytest.raises(drv.JobLoraRefusal, match="parity-floor"):
            drv.check_config(parity, reg, adm)
    with pytest.raises(drv.JobLoraRefusal, match="parity-floor"):
        drv.check_config(base, reg, par)
    with pytest.raises(drv.JobLoraRefusal, match="max-steps"):
        drv.check_config(dc.replace(base, max_steps=50), reg, par)
    logits = dc.replace(base, mode="smoke-logits", adapter=tmp / "a", adapter_sha256=HEX)
    with pytest.raises(drv.JobLoraRefusal, match="parity-floor"):
        drv.check_config(logits, reg, par)


def test_a_base_whose_sha_is_not_the_pin_is_refused_before_the_tower_loads(snapshot):
    with pytest.raises(drv.JobLoraRefusal, match="not the pinned"):
        drv.check_base(snapshot, HEX)
    assert drv.check_base(snapshot, sha(snapshot / "model.safetensors")).safetensors_sha256


def test_flag_refusals(world):
    tmp, reg_path, base_sha = world
    reg = drv.load_registration(reg_path)
    full = drv.admit_rows(write_export(tmp, make_rows(8), reg_path, base_sha, name="a"), reg)
    syn = drv.admit_rows(
        write_export(tmp, make_rows(8), reg_path, base_sha, scope="synthetic-only", name="b"), reg
    )
    base = cfg_for(Path("rows"), Path("base"), tmp / "o", reg_path)
    import dataclasses as dc

    with pytest.raises(drv.JobLoraRefusal, match="registered seeds"):
        drv.check_config(dc.replace(base, seed=7), reg, full)
    with pytest.raises(drv.JobLoraRefusal, match="max-steps"):
        drv.check_config(dc.replace(base, max_steps=50), reg, full)
    assert any("max_steps" in d for d in drv.check_config(dc.replace(base, max_steps=50), reg, syn))
    with pytest.raises(drv.JobLoraRefusal, match="wall-clock-cap"):
        drv.check_config(dc.replace(base, wall_clock_cap_s=drv.MAX_CAP_SMOKE_S + 1), reg, syn)
    with pytest.raises(drv.JobLoraRefusal, match="wall-clock-cap"):
        drv.check_config(dc.replace(base, wall_clock_cap_s=0.0), reg, full)
    with pytest.raises(drv.JobLoraRefusal, match="adapter"):
        drv.check_config(dc.replace(base, mode="smoke-logits"), reg, full)
    with pytest.raises(drv.JobLoraRefusal, match="cuda"):
        drv.check_device_dtype("cuda", "bf16") if not torch.cuda.is_available() else pytest.skip(
            "cuda present"
        )
    with pytest.raises(drv.JobLoraRefusal):
        drv.check_device_dtype("cpu", "bf16")


def test_cuda_refuses_the_torch_reference_gdn_kernel_and_cpu_records_it():
    fla = "fla.ops.gated_delta_rule.chunk.chunk_gated_delta_rule"
    ref = "transformers.models.qwen3_5.modeling_qwen3_5.torch_chunk_gated_delta_rule"
    with pytest.raises(Exception, match="torch reference on cuda"):
        drv.check_kernels("cuda", {"chunk_gated_delta_rule": ref})
    assert drv.check_kernels("cuda", {"chunk_gated_delta_rule": fla}) == {
        "chunk_gated_delta_rule": fla
    }
    assert drv.check_kernels("cpu", {"chunk_gated_delta_rule": ref}) == {
        "chunk_gated_delta_rule": ref
    }


# --- the readout ---------------------------------------------------------------------------------


def test_the_readout_is_the_letters_embedding_rows_with_a_masked_softmax_over_k():
    g = torch.Generator().manual_seed(0)
    emb = torch.randn(20, 6, generator=g)
    h = torch.randn(3, 6, generator=g)
    letters = torch.tensor([[3, 7, 0, 0], [5, 2, 9, 11], [1, 4, 8, 0]])
    k = torch.tensor([2, 4, 3])
    got = drv.letter_logits(h, emb, letters, k)
    for b in range(3):
        want = emb[letters[b, : k[b]]] @ h[b]
        assert torch.allclose(got[b, : k[b]], want, atol=1e-6)
        assert torch.isinf(got[b, k[b] :]).all() and (got[b, k[b] :] < 0).all()
    batch = {"letters": letters, "k": k, "label": torch.tensor([1, 3, 0])}
    loss = drv.choice_loss(h, emb, batch)
    manual = torch.stack(
        [-torch.log_softmax(emb[letters[b, : k[b]]] @ h[b], 0)[batch["label"][b]] for b in range(3)]
    ).mean()
    assert torch.allclose(loss, manual, atol=1e-6)


def test_only_the_letters_embedding_rows_receive_gradient():
    emb = torch.randn(20, 6, requires_grad=True)
    h = torch.randn(1, 6)
    batch = {
        "letters": torch.tensor([[3, 7, 9]]),
        "k": torch.tensor([3]),
        "label": torch.tensor([2]),
    }
    drv.choice_loss(h, emb, batch).backward()
    nonzero = sorted(int(i) for i in (emb.grad.abs().sum(1) > 0).nonzero())
    assert nonzero == [3, 7, 9]


def test_a_toy_readout_loss_goes_down():
    torch.manual_seed(0)
    emb = torch.randn(10, 4)
    lin = torch.nn.Linear(3, 4)
    x = torch.randn(16, 3)
    letters = torch.tensor([[1, 2, 3]] * 16)
    label = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()
    batch = {"letters": letters, "k": torch.full((16,), 3), "label": label}
    opt = torch.optim.Adam(lin.parameters(), lr=0.05)
    first = float(drv.choice_loss(lin(x), emb, batch))
    for _ in range(150):
        opt.zero_grad()
        drv.choice_loss(lin(x), emb, batch).backward()
        opt.step()
    assert float(drv.choice_loss(lin(x), emb, batch)) < first * 0.7


# --- batching ------------------------------------------------------------------------------------


def test_batch_order_is_deterministic_covers_every_row_once_and_respects_the_budget():
    lengths = [random.Random(1).randrange(1, 200) for _ in range(5)] + [
        random.Random(i).randrange(1, 200) for i in range(700)
    ]
    a = drv.plan_run(lengths, seed=0, epochs=3, max_batch_tokens=512)
    assert a == drv.plan_run(lengths, seed=0, epochs=3, max_batch_tokens=512)
    assert a != drv.plan_run(lengths, seed=1, epochs=3, max_batch_tokens=512)
    assert a[0] != a[1]
    for epoch in a:
        assert sorted(j for b in epoch for j in b) == list(range(len(lengths)))
        assert all(len(b) * max(lengths[j] for j in b) <= 512 for b in epoch)
    assert drv.plan_order_sha256(a) == drv.plan_order_sha256(
        drv.plan_run(lengths, seed=0, epochs=3, max_batch_tokens=512)
    )


def test_a_row_longer_than_the_budget_is_refused():
    with pytest.raises(drv.JobLoraRefusal, match="exceeds"):
        drv.plan_epoch([10, 600], seed=0, epoch=0, max_batch_tokens=512)


# --- the model: padding, train mode, the end-to-end tiny run -------------------------------------


def tiny_model(snapshot: Path):
    loaded = drv.load_base(snapshot, device=TINY_DEVICE, dtype="fp32", width=64)
    return loaded


def test_the_last_position_vector_of_a_right_padded_batch_equals_the_row_alone(snapshot):
    loaded = tiny_model(snapshot)
    model = loaded.tower.model.eval()
    rows = [drv.parse_row(r, r["i"], "t") for r in make_rows(6, seed=3)]
    with torch.no_grad():
        together = drv.last_hidden(model, drv.collate(rows, list(range(6)), TINY_DEVICE))
        for j in range(6):
            alone = drv.last_hidden(model, drv.collate(rows, [j], TINY_DEVICE))
            assert torch.allclose(together[j], alone[0], atol=1e-5), j
    assert len({len(r.ids) for r in rows}) > 1


def test_train_mode_and_every_layer_checkpoint_flag_are_required_before_step_zero(snapshot):
    loaded = tiny_model(snapshot)
    model = loaded.tower.model
    state = drv.require_checkpointed_train_mode(model)
    assert state["training"] and state["layers"] == tb.TINY_LAYERS == state["layers_checkpointed"]
    model.eval()
    with pytest.raises(drv.JobLoraRefusal, match="not live"):
        drv.require_checkpointed_train_mode(model)
    model.train()
    model.layers[1].gradient_checkpointing = False
    with pytest.raises(drv.JobLoraRefusal, match="not live"):
        drv.require_checkpointed_train_mode(model)


def run_train(world, snapshot, rows, **over):
    tmp, reg, base_sha = world
    d = write_export(
        tmp, rows, reg, base_sha, scope=over.pop("scope", "train"), name=over.pop("name", "export")
    )
    out = tmp / over.pop("out", "out")
    return out, drv.run(cfg_for(d, snapshot, out, reg, **over))


def test_a_tiny_train_run_writes_adapter_only_checkpoints_a_loss_log_and_a_quick_row(
    world, snapshot
):
    out, row = run_train(world, snapshot, make_rows(24), epochs=2)
    assert row["status"] == "completed" and row["termination"] == "steps_exhausted"
    started, terminal = ledger_rows(out)
    assert started["status"] == "started" and terminal["ends_run_id"] == started["run_id"]
    for r in (started, terminal):
        assert r["quick"] is True and r["label"] == drv.load_registration(world[1]).label
        assert (
            r["family"] == drv.FAMILY
            and r["kind"] == "job-model-j5-quick-train"
            and r["exception"] == drv.EXCEPTION_ID
        )
    assert [a["epoch"] for a in terminal["adapters"]] == [1, 2]
    assert terminal["gradient_checkpointing"]["layers_checkpointed"] == tb.TINY_LAYERS
    assert json.loads(terminal["train.linear_attention_kernels"])
    assert (
        terminal["rows_manifest_sha256"]
        and terminal["tokens_per_s"] > 0
        and terminal["lora"]["r"] == 16
    )
    assert terminal["quick_reason"].count("quick (rule 8)") == 1
    from safetensors.torch import load_file

    base_keys = set(load_file(str(snapshot / "model.safetensors")))
    for a in terminal["adapters"]:
        path = out / a["file"]
        assert sha(path) == a["sha256"]
        keys = set(load_file(str(path)))
        assert keys and all(k.endswith(("lora_A.weight", "lora_B.weight")) for k in keys)
        assert not keys & base_keys
        assert all(t.dtype == torch.float32 for t in load_file(str(path)).values())
    log = [json.loads(line) for line in (out / "loss-log.jsonl").read_text().splitlines()]
    assert len(log) == terminal["optimizer_steps"] and not (out / "loss-log.jsonl.partial").exists()
    sched = lora.lora_schedule(len(log))
    assert [line["lr"] for line in log] == [sched.lr_at(i) for i in range(len(log))]
    assert terminal["loss_log"]["sha256"] == sha(out / "loss-log.jsonl")


def test_the_loss_goes_down_on_a_toy_set(world, snapshot):
    out, _row = run_train(world, snapshot, make_rows(16, seed=5), epochs=40, max_batch_tokens=48)
    log = [json.loads(line)["loss"] for line in (out / "loss-log.jsonl").read_text().splitlines()]
    q = max(1, len(log) // 5)
    assert sum(log[-q:]) / q < sum(log[:q]) / q - 0.02, (sum(log[:q]) / q, sum(log[-q:]) / q)


def test_the_wall_clock_cap_stops_the_run_and_writes_a_killed_row_and_no_finished_log(
    world, snapshot, monkeypatch
):
    real = drv.train_adapter
    ticks = iter(range(0, 10_000, 5))
    monkeypatch.setattr(
        drv, "train_adapter", lambda *a, **k: real(*a, **k, clock=lambda: float(next(ticks)))
    )
    out, row = run_train(world, snapshot, make_rows(24), epochs=3, wall_clock_cap_s=12.0)
    assert row["status"] == "killed" and row["termination"] == "wall_clock_cap"
    assert row["loss_log"] is None and row["loss_log_partial"] is True
    assert (out / "loss-log.jsonl.partial").exists() and not (out / "loss-log.jsonl").exists()
    assert ledger_rows(out)[-1]["status"] == "killed"


def test_a_row_outside_the_vocab_leaves_a_failed_row(world, snapshot):
    rows = make_rows(6)
    rows[0]["ids"][0] = VOCAB + 5
    with pytest.raises(drv.JobLoraRefusal, match="outside the model's vocab"):
        run_train(world, snapshot, rows)
    out = world[0] / "out"
    assert [r["status"] for r in ledger_rows(out)] == ["started", "failed"]


def test_max_steps_is_a_synthetic_only_smoke_and_is_recorded(world, snapshot):
    with pytest.raises(drv.JobLoraRefusal, match="max-steps"):
        run_train(world, snapshot, make_rows(24), max_steps=4, name="e1", out="o1")
    out, row = run_train(
        world,
        snapshot,
        make_rows(24),
        scope="synthetic-only",
        max_steps=4,
        epochs=3,
        max_batch_tokens=32,
        name="e2",
        out="o2",
    )
    assert (
        row["optimizer_steps"] == 4
        and row["termination"] == "max_steps"
        and "max_steps 4" in row["quick_reason"]
    )
    assert (out / row["adapters"][-1]["file"]).exists() and row["adapters"][-1]["step"] == 4


def test_an_existing_result_is_not_overwritten(world, snapshot):
    run_train(world, snapshot, make_rows(8), epochs=1)
    with pytest.raises(drv.JobLoraRefusal, match="already exists"):
        run_train(world, snapshot, make_rows(8), epochs=1, name="export2")


# --- the smoke modes -----------------------------------------------------------------------------


def test_smoke_parity_writes_vectors_independent_of_the_batch_budget_and_names_the_rule(
    world, snapshot
):
    tmp, reg, base_sha = world
    rows = make_rows(10, seed=2)
    d = write_export(tmp, rows, reg, base_sha, scope="parity-floor")
    outs = []
    for budget, name in ((24, "p1"), (400, "p2")):
        out = tmp / name
        row = drv.run(cfg_for(d, snapshot, out, reg, mode="smoke-parity", max_batch_tokens=budget))
        assert (
            row["rule"] == "published"
            and row["hidden"] == HIDDEN
            and row["kind"].endswith("smoke-parity")
        )
        assert (out / "vec.f32").stat().st_size == len(rows) * HIDDEN * 4
        outs.append(out)
    report = drv.run_compare("compare-parity", outs[0], outs[1])
    assert (
        report["max_row_rel_l2"] < 1e-5
        and report["top1_flips"] == 0
        and report["rows"] == len(rows)
    )


def test_smoke_logits_loads_a_pinned_adapter_and_counts_flips(world, snapshot):
    tmp, reg, base_sha = world
    d = write_export(tmp, make_rows(12, seed=4), reg, base_sha, scope="synthetic-only")
    tr = tmp / "tr"
    trow = drv.run(cfg_for(d, snapshot, tr, reg, max_steps=4, epochs=2, max_batch_tokens=32))
    ad = trow["adapters"][-1]
    outs = []
    for name in ("l1", "l2"):
        out = tmp / name
        drv.run(
            cfg_for(
                d,
                snapshot,
                out,
                reg,
                mode="smoke-logits",
                adapter=tr / ad["file"],
                adapter_sha256=ad["sha256"],
            )
        )
        outs.append(out)
    logits = np.fromfile(outs[0] / "logits.f32", dtype="<f4").reshape(12, -1)
    k = json.loads((outs[0] / "index.json").read_text())["k"]
    assert all(
        np.isfinite(logits[n, :kn]).all() and np.isneginf(logits[n, kn:]).all()
        for n, kn in enumerate(k)
    )
    assert drv.run_compare("compare-logits", outs[0], outs[1]) == {
        "rows": 12,
        "argmax_flips": 0,
        "max_abs_diff": 0.0,
    }
    with pytest.raises(drv.JobLoraRefusal, match="sha256"):
        drv.run(
            cfg_for(
                d,
                snapshot,
                tmp / "l3",
                reg,
                mode="smoke-logits",
                adapter=tr / ad["file"],
                adapter_sha256=HEX,
            )
        )


def test_a_smoke_adapter_with_the_wrong_keys_is_refused(world, snapshot, tmp_path):
    loaded = tiny_model(snapshot)
    lora.attach_lora(loaded.tower.model, seed=0)
    bad = tmp_path / "bad.safetensors"
    safetensors_torch.save_file({"x": torch.zeros(2)}, str(bad))
    with pytest.raises(drv.JobLoraRefusal, match="keys differ"):
        drv.load_adapter(loaded.tower.model, bad, sha(bad))


# --- J3's fixed probe, and the comparisons ---------------------------------------


def test_probe_weights_are_bit_exact_with_the_rust_pins():
    pins = {
        (0, 0, 0): 3204448256,
        (0, 0, 1): 3204444903,
        (1, 2, 3): 1050164530,
        (3, 5, drv.PROBE_BIAS_DIM): 1004984960,
    }
    for (slot, row, dim), want in pins.items():
        w, b = drv.probe_weights(slot, row + 1, 4)
        got = (b[row] if dim == drv.PROBE_BIAS_DIM else w[row, dim]).view(np.uint32)
        assert int(got) == want, (slot, row, dim)


def test_probe_tops_equal_the_audit_oracle_on_random_vectors():
    oracle = REPO / "AUDIT" / "job-model-2026-11-09" / "posting_oracle.py"
    if not oracle.is_file():
        pytest.skip("AUDIT oracle not present")
    spec = importlib.util.spec_from_file_location("posting_oracle", oracle)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(25, 16)).astype(np.float32)
    assert drv.probe_tops(vecs).tolist() == [mod.tops_of(v) for v in vecs]
    assert drv.probe_tops(np.zeros((1, 8), np.float32)).tolist() == [
        mod.tops_of(np.zeros(8, np.float32))
    ]


def test_compare_vectors_reports_rel_l2_and_probe_flips():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(30, 32)).astype(np.float32)
    same = drv.compare_vectors(ref, ref)
    assert (
        same["max_row_rel_l2"] == 0.0 and same["top1_flips"] == 0 and not same["stop_condition_met"]
    )
    near = drv.compare_vectors(ref * np.float32(1.0001), ref)
    assert 0 < near["max_row_rel_l2"] < 2e-4
    far = drv.compare_vectors(-ref * 5, ref)
    assert (
        far["top1_flips"] > 0
        and far["stop_condition_met"]
        and far["max_row_rel_l2"] == pytest.approx(6.0, rel=1e-3)
    )
    with pytest.raises(drv.JobLoraRefusal):
        drv.compare_vectors(ref, ref[:5])
    bad = ref.copy()
    bad[0, 0] = np.nan
    with pytest.raises(drv.JobLoraRefusal, match="non-finite"):
        drv.compare_vectors(bad, ref)


def test_compare_logits_counts_argmax_flips_over_the_valid_options_only():
    a = np.array([[1.0, 2.0, -np.inf], [3.0, 1.0, 0.0]], np.float32)
    b = np.array([[2.0, 1.0, -np.inf], [3.0, 1.0, 5.0]], np.float32)
    got = drv.compare_logits(a, b, [2, 3])
    assert got["argmax_flips"] == 2 and got["rows"] == 2
    assert drv.compare_logits(a, b, [2, 2])["argmax_flips"] == 1
    with pytest.raises(drv.JobLoraRefusal, match="non-finite"):
        drv.compare_logits(a, b, [3, 3])
