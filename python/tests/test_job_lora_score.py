"""tools/job_lora_score.py: the quick2 arm's label-free MPS scorer (tiny model; no real forward).

The scorer's core runs on the tiny Qwen3.5 tower on CPU (fp32): the driver refuses bf16 on CPU, so
MPS and bf16 are pinned by constants and by the entry point, not exercised here. An MPS forward is
reported as not run.

Torch-gated; run under the Mac lock with the ml venv::

    bash tools/mac_heavy.sh quick2-score-tests /Users/bharath/.venvs/ml/bin/python -m pytest \
        python/tests/test_job_lora_score.py -o addopts= -q
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="torch is an optional 'mac' extra, not in .venv")
pytest.importorskip("transformers", reason="transformers is an optional 'mac' extra")
pytest.importorskip("safetensors.torch")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "python"))

import job_lora_run as drv  # noqa: E402
import job_lora_score as sc  # noqa: E402
import numpy as np  # noqa: E402
import test_backbone as tb  # noqa: E402
from test_job_lora_run import fake_quick2, make_rows, n_slot_of  # noqa: E402

from qd_train import lora  # noqa: E402

VOCAB, HIDDEN = tb.TINY_VOCAB, tb.TINY_HIDDEN
DEVICE, DTYPE = "cpu", "fp32"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("q2score-tiny") / "snapshot"
    tb._write_tiny_snapshot(path, vocab=VOCAB, hidden=HIDDEN)
    return path


@pytest.fixture(autouse=True)
def tiny_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = tb._tiny_spec(VOCAB, HIDDEN)
    real = drv.load_base
    monkeypatch.setattr(
        drv, "load_base", lambda *a, **k: real(*a, **{**k, "spec_from_checkpoint": lambda _p: spec})
    )
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)


def eval_rows(n: int = 12) -> list[dict]:
    """Invented label-free rows: the labelled generator's rows without source and label."""
    return [
        {key: r[key] for key in ("i", "slot", "ids", "k", "letters")} for r in make_rows(n, seed=3)
    ]


def write_eval_rows(
    directory: Path, rows: list[dict], reg: Path, base_sha: str, *, edit=None
) -> Path:
    directory.mkdir(parents=True)
    body = "\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n"
    (directory / "rows.jsonl").write_text(body, encoding="utf-8")
    manifest = {
        "format": sc.ROWS_FORMAT,
        "rows_scope": "eval",
        "registration": drv.QUICK2_REL,
        "registration_sha256": sha(reg),
        "pins": {"base_safetensors_sha256": base_sha},
        "counts": {"rows": len(rows)},
        "files": [{"name": "rows.jsonl", "sha256": sha(directory / "rows.jsonl")}],
    }
    if edit:
        edit(manifest)
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory


@pytest.fixture
def world(tmp_path, monkeypatch, snapshot):
    base_sha = sha(snapshot / "model.safetensors")
    rows = eval_rows()
    reg = fake_quick2(tmp_path, monkeypatch, base_sha, n_slot_of(rows))
    rows_dir = write_eval_rows(
        tmp_path / "heldout" / "quick2" / "val" / "rows", rows, reg, base_sha
    )
    loaded = drv.load_base(snapshot, device=DEVICE, dtype=DTYPE, width=16)
    torch.manual_seed(0)
    lora.attach_lora(loaded.tower.model, seed=0)
    with torch.no_grad():  # a non-zero adapter, so the adapter's presence changes the logits
        for _name, p in lora.lora_parameters(loaded.tower.model):
            p.add_(torch.randn_like(p) * 0.05)
    adapter = tmp_path / "adapter.safetensors"
    drv.save_adapter(loaded.tower.model, adapter, {"seed": "0"})
    return tmp_path, reg, base_sha, rows, rows_dir, adapter


def cfg_for(world, snapshot, out=None, **over) -> sc.ScoreConfig:
    tmp, reg, _base_sha, _rows, rows_dir, adapter = world
    fields = dict(
        registration=reg,
        rows_dir=rows_dir,
        base=snapshot,
        adapter=adapter,
        adapter_sha256=sha(adapter),
        seed=0,
        out=out or tmp / "heldout" / "quick2" / "val" / "logits" / "seed0-epoch3",
    )
    fields.update(over)
    return sc.ScoreConfig(**fields)


def test_the_entry_point_is_mps_bf16_with_no_flag_for_either_and_no_fallback():
    assert (sc.DEVICE, sc.DTYPE) == ("mps", "bf16")
    flags = {
        a for a in sc.parse_args.__code__.co_consts if isinstance(a, str) and a.startswith("--")
    }
    assert not {"--device", "--dtype", "--fp32", "--fallback"} & flags
    code = Path(sc.__file__).read_text(encoding="utf-8")
    assert "with_fp32_fallback(" not in code and "optim" not in code.replace("optimizer", "")
    assert inspect.signature(sc.main).parameters.keys() == {"argv"}


def test_a_set_pytorch_mps_fallback_refuses_before_any_load(world, snapshot, monkeypatch):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    with pytest.raises(sc.ScoreRefusal, match="PYTORCH_ENABLE_MPS_FALLBACK"):
        sc.run_score(cfg_for(world, snapshot), device=DEVICE, dtype=DTYPE)


def test_bf16_on_cpu_is_refused_not_downgraded(world, snapshot):
    with pytest.raises(drv.JobLoraRefusal, match="cpu runs fp32 only"):
        sc.run_score(cfg_for(world, snapshot), device="cpu", dtype="bf16")


def test_the_score_forward_equals_the_drivers_forward_rows_bit_for_bit(world, snapshot):
    reg, rows_dir, adapter = world[1], world[4], world[5]
    registration = drv.load_registration(reg)
    adm = sc.admit_eval_rows(rows_dir, registration)
    loaded = drv.load_base(snapshot, device=DEVICE, dtype=DTYPE, width=16)
    model = loaded.tower.model
    torch.manual_seed(0)
    lora.attach_lora(model, seed=0)
    drv.load_adapter(model, adapter, sha(adapter))
    mine = sc.score_rows(
        model, adm.rows, device=DEVICE, max_batch_tokens=registration.batch_tokens, cap_s=1e9
    )
    labelled = tuple(drv.Row(r.i, r.slot, "real", r.ids, 0, r.k, r.letters) for r in adm.rows)
    theirs = drv.forward_rows(
        model,
        labelled,
        device=DEVICE,
        max_batch_tokens=registration.batch_tokens,
        cap_s=1e9,
        want="logits",
    )
    assert mine.tobytes() == theirs.tobytes()
    assert not hasattr(adm.rows[0], "label")


def test_a_run_writes_logits_index_and_env_once_and_builds_no_optimizer(
    world, snapshot, monkeypatch
):
    def no_optimizer(self, *a, **k):
        raise AssertionError("the scorer built an optimizer")

    monkeypatch.setattr(torch.optim.Optimizer, "__init__", no_optimizer)
    cfg = cfg_for(world, snapshot)
    row = sc.run_score(cfg, device=DEVICE, dtype=DTYPE)
    index = json.loads((cfg.out / "index.json").read_text())
    assert index["format"] == sc.LOGITS_FORMAT and index["n"] == 12 and index["seed"] == 0
    assert index["adapter_sha256"] == cfg.adapter_sha256
    assert index["ordinals"] == list(range(12))
    assert index["rows_manifest_sha256"] == sha(world[4] / "manifest.json")
    logits = np.fromfile(cfg.out / "logits.f32", dtype="<f4").reshape(12, -1)
    assert row["logits_sha256"] == sha(cfg.out / "logits.f32")
    assert all(
        np.isfinite(logits[n, :k]).all() and np.isneginf(logits[n, k:]).all()
        for n, k in enumerate(index["k"])
    )
    env = json.loads((cfg.out / "env.json").read_text())
    assert env["fp32_fallback"] is False and env["scorer_sha256"] == sha(Path(sc.__file__))
    with pytest.raises(sc.ScoreRefusal, match="already exists"):
        sc.run_score(cfg, device=DEVICE, dtype=DTYPE)


def test_the_adapter_changes_the_logits_and_a_wrong_adapter_sha_refuses(world, snapshot):
    cfg = cfg_for(world, snapshot)
    sc.run_score(cfg, device=DEVICE, dtype=DTYPE)
    with_adapter = np.fromfile(cfg.out / "logits.f32", dtype="<f4")
    base_only = cfg_for(world, snapshot, out=world[0] / "heldout" / "q" / "base")
    loaded = drv.load_base(snapshot, device=DEVICE, dtype=DTYPE, width=16)
    torch.manual_seed(0)
    lora.attach_lora(loaded.tower.model, seed=0)
    adm = sc.admit_eval_rows(world[4], drv.load_registration(world[1]))
    plain = sc.score_rows(
        loaded.tower.model, adm.rows, device=DEVICE, max_batch_tokens=4096, cap_s=1e9
    ).astype("<f4")
    assert base_only.out != cfg.out and not np.array_equal(with_adapter, plain.ravel())
    with pytest.raises(drv.JobLoraRefusal, match="sha256 is not the pinned"):
        sc.run_score(
            cfg_for(
                world, snapshot, out=world[0] / "heldout" / "q" / "w", adapter_sha256="ab" * 32
            ),
            device=DEVICE,
            dtype=DTYPE,
        )


def test_a_non_finite_letter_logit_among_the_first_k_stops_the_scorer(world, snapshot, monkeypatch):
    real = drv.letter_logits

    def poisoned(hidden, embedding, letters, k):
        out = real(hidden, embedding, letters, k)
        out[0, 0] = float("nan")
        return out

    monkeypatch.setattr(drv, "letter_logits", poisoned)
    with pytest.raises(sc.ScoreRefusal, match="non-finite letter logit"):
        sc.run_score(cfg_for(world, snapshot), device=DEVICE, dtype=DTYPE)


def test_rows_and_output_must_sit_under_a_held_out_segment(world, snapshot, tmp_path):
    tmp, reg, base_sha, rows, _rows_dir, _adapter = world
    plain = write_eval_rows(tmp / "plain" / "rows", rows, reg, base_sha)
    with pytest.raises(sc.ScoreRefusal, match="not under a held-out path segment"):
        sc.run_score(cfg_for(world, snapshot, rows_dir=plain), device=DEVICE, dtype=DTYPE)
    with pytest.raises(sc.ScoreRefusal, match="not under a held-out path segment"):
        sc.run_score(
            cfg_for(world, snapshot, out=tmp / "plain" / "out"), device=DEVICE, dtype=DTYPE
        )


def test_a_labelled_row_an_extra_file_or_a_changed_manifest_is_refused(world, tmp_path):
    tmp, reg, base_sha, rows, _rows_dir, _adapter = world
    registration = drv.load_registration(reg)

    def admit(name: str, rows_in, edit=None, extra: bool = False) -> None:
        d = write_eval_rows(tmp / "heldout" / name, rows_in, reg, base_sha, edit=edit)
        if extra:
            (d / "index.jsonl").write_text("{}", encoding="utf-8")
        sc.admit_eval_rows(d, registration)

    with pytest.raises(sc.ScoreRefusal, match="keys are"):
        admit("labelled", [{**rows[0], "label": 0}, *rows[1:]])
    with pytest.raises(sc.ScoreRefusal, match="holds"):
        admit("extra", rows, extra=True)
    with pytest.raises(sc.ScoreRefusal, match="registration_sha256"):
        admit("regsha", rows, edit=lambda m: m.update(registration_sha256="00" * 32))
    with pytest.raises(sc.ScoreRefusal, match="rows_scope"):
        admit("scope", rows, edit=lambda m: m.update(rows_scope="train"))
    with pytest.raises(sc.ScoreRefusal, match="format"):
        admit("fmt", rows, edit=lambda m: m.update(format=drv.ROWS_FORMAT))
    with pytest.raises(sc.ScoreRefusal, match="ordinal"):
        admit("ord", [{**rows[0], "i": 5}, *rows[1:]])


def test_a_dotdot_segment_or_a_disabled_check_does_not_pass_as_held_out(
    world, snapshot, monkeypatch, tmp_path
):
    # A marker before a '..' lands the files outside it; the canonical check still raises for the
    # spelled path, so a bare "it raised" reading would accept this.
    tmp = world[0]
    sneaky = tmp / "heldout" / ".." / "plain" / "out"
    with pytest.raises(sc.ScoreRefusal, match=r"'\.\.' segment"):
        sc.run_score(cfg_for(world, snapshot, out=sneaky), device=DEVICE, dtype=DTYPE)
    # An empty held-out root list makes the canonical check raise for every path: disabled, not
    # passing. The scorer refuses rather than reading that raise as "held out".
    import types

    import qd_data.config as qd_config

    monkeypatch.setattr(
        qd_config,
        "DataConfig",
        lambda: types.SimpleNamespace(held_out_roots=(), held_out_path_markers=("heldout",)),
    )
    with pytest.raises(sc.ScoreRefusal, match="held_out_roots is empty"):
        sc.require_held_out_path(tmp / "heldout" / "x")


def test_a_clean_path_is_refused_and_a_marked_one_passes():
    sc.require_held_out_path(Path("/tmp/x/heldout/quick2/val/rows"))
    sc.require_held_out_path(Path("/tmp/x/Held_Out/q"))
    for clean in ("/tmp/x/quick2/val/rows", "/tmp/x/data/val"):
        with pytest.raises(sc.ScoreRefusal, match="not under a held-out path segment"):
            sc.require_held_out_path(Path(clean))


def test_env_json_pins_backend_kernel_packages_and_device_metadata(world, snapshot):
    cfg = cfg_for(world, snapshot)
    sc.run_score(cfg, device=DEVICE, dtype=DTYPE)
    env = json.loads((cfg.out / "env.json").read_text())
    index = json.loads((cfg.out / "index.json").read_text())
    assert env["backend"] == "mps-reference"
    assert index["backend"] == "mps-reference"
    assert isinstance(env["kernel_packages"], dict)
    assert set(env["kernel_packages"]) == {
        "causal-conv1d",
        "flash-linear-attention",
        "fla-core",
        "mlx",
        "mlx-lm",
    }
    assert isinstance(env["linear_attention_kernels"], dict)
    assert isinstance(env["device_metadata"], dict)
    assert env["owner_ruling_sha256"] is None


def test_cuda_fla_requires_explicit_owner_governance_signoff(world, snapshot, tmp_path):
    # Without --owner-ruling, cuda-fla is refused before any load.
    with pytest.raises(sc.ScoreRefusal, match="owner governance sign-off"):
        sc.run_score(
            cfg_for(world, snapshot, backend="cuda-fla"),
            device=DEVICE,
            dtype=DTYPE,
        )
    # A ruling file lacking explicit sign-off is refused.
    weak = tmp_path / "ruling-no-signoff.md"
    weak.write_text("Discussed off-Mac CUDA scoring.\n", encoding="utf-8")
    with pytest.raises(sc.ScoreRefusal, match="lacks explicit owner sign-off"):
        sc.run_score(
            cfg_for(world, snapshot, backend="cuda-fla", owner_ruling=weak),
            device=DEVICE,
            dtype=DTYPE,
        )
    # An owner ruling with explicit sign-off passes governance and returns its sha256.
    approved = tmp_path / "owner-ruling-cuda.md"
    approved.write_text(f"Approved for held-out scoring.\n{sc.CUDA_SIGNOFF_MARKER}\n")
    assert sc.check_cuda_governance(approved) == sha(approved)
    # Passing --owner-ruling with a non-CUDA backend is refused.
    with pytest.raises(sc.ScoreRefusal, match="only accepted with --backend cuda-fla"):
        sc.run_score(
            cfg_for(world, snapshot, backend="mps-reference", owner_ruling=approved),
            device=DEVICE,
            dtype=DTYPE,
        )


def test_cuda_fla_refuses_reference_linear_attention_kernels_and_pins_ruling_sha(
    world, snapshot, tmp_path, monkeypatch
):
    approved = tmp_path / "owner-ruling-cuda.json"
    approved.write_text(
        json.dumps({"backend": "cuda-fla", "approved_by": "owner", "status": "approved"}),
        encoding="utf-8",
    )
    # Refuses if either chunk_gated_delta_rule or causal_conv1d_fn is on the torch reference path.
    with pytest.raises(sc.ScoreRefusal, match="fused linear-attention kernels"):
        sc.check_cuda_kernels(
            {
                "chunk_gated_delta_rule": (
                    "transformers.models.qwen3_5.modeling_qwen3_5.torch_chunk_gated_delta_rule"
                ),
                "causal_conv1d_fn": "causal_conv1d.causal_conv1d_interface.causal_conv1d_fn",
            }
        )
    with pytest.raises(sc.ScoreRefusal, match="fused linear-attention kernels"):
        sc.check_cuda_kernels(
            {
                "chunk_gated_delta_rule": (
                    "fla.ops.gated_delta_rule.chunk.chunk_gated_delta_rule"
                ),
                "causal_conv1d_fn": (
                    "transformers.models.qwen3_5.modeling_qwen3_5.causal_conv1d_fn"
                ),
            }
        )
    fused = {
        "chunk_gated_delta_rule": "fla.ops.gated_delta_rule.chunk.chunk_gated_delta_rule",
        "causal_conv1d_fn": "causal_conv1d.causal_conv1d_interface.causal_conv1d_fn",
    }
    assert sc.check_cuda_kernels(fused) == fused

    # End-to-end cuda-fla run (with load_base/set_tf32 stubbed on CPU host) pins ruling + kernels.
    real_load = drv.load_base
    monkeypatch.setattr(drv, "set_tf32", lambda _mode: {"cuda_matmul_allow_tf32": False})
    monkeypatch.setattr(
        drv,
        "load_base",
        lambda *a, **k: drv.LoadedBase(
            real_load(*a, **k).tower, real_load(*a, **k).stored, fused
        ),
    )
    cfg = cfg_for(
        world,
        snapshot,
        out=world[0] / "heldout" / "quick2" / "val" / "logits" / "cuda-seed0",
        backend="cuda-fla",
        owner_ruling=approved,
    )
    sc.run_score(cfg, device=DEVICE, dtype=DTYPE)
    env = json.loads((cfg.out / "env.json").read_text())
    assert env["backend"] == "cuda-fla"
    assert env["owner_ruling_sha256"] == sha(approved)
    assert env["linear_attention_kernels"] == fused


def test_mlx_metal_backend_refuses_without_metal_and_scores_with_mocked_mlx(
    world, snapshot, monkeypatch
):
    import types

    # Build a minimal fake mlx.core module to exercise the Metal guard and forward path.
    class _FakeArray:
        def __init__(self, data):
            self._a = np.asarray(data)
            self.shape = self._a.shape
            self.dtype = self._a.dtype

        @property
        def T(self):
            return _FakeArray(self._a.T)

        def astype(self, dtype):
            return _FakeArray(self._a.astype(dtype))

        def __getitem__(self, item):
            if isinstance(item, _FakeArray):
                return _FakeArray(self._a[item._a])
            return _FakeArray(self._a[item])

        def __matmul__(self, other):
            return _FakeArray(self._a @ other._a)

        def __mul__(self, other):
            return _FakeArray(self._a * other)

        def __add__(self, other):
            return _FakeArray(self._a + other._a)

        def tolist(self):
            return self._a.tolist()

    metal_state = {"available": False}
    fake_mx = types.SimpleNamespace(
        float32=np.float32,
        array=_FakeArray,
        eval=lambda *_a: None,
        metal=types.SimpleNamespace(
            is_available=lambda: metal_state["available"],
            device_info=lambda: {"device_name": "Apple M3 Max"},
        ),
    )
    fake_mlx_pkg = types.ModuleType("mlx")
    fake_mlx_pkg.core = fake_mx  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    # Without Metal available, mlx-metal refuses rather than falling back to CPU.
    cfg_no_metal = cfg_for(
        world,
        snapshot,
        out=world[0] / "heldout" / "quick2" / "val" / "logits" / "mlx-nometal",
        backend="mlx-metal",
    )
    with pytest.raises(sc.ScoreRefusal, match="refusing silent CPU fallback"):
        sc.run_score(cfg_no_metal, device="mlx", dtype="bf16")

    # With Metal available, build a tiny fake MLX tower whose linear paths match the adapter keys.
    metal_state["available"] = True
    paired = sc._load_adapter_numpy(world[5], sha(world[5]))

    class _FakeLinear:
        def __init__(self, out_dim: int, in_dim: int):
            self.weight = _FakeArray(np.zeros((out_dim, in_dim), dtype=np.float32))

        def __call__(self, x):
            return x @ self.weight.T

    class _FakeInner:
        def __init__(self):
            self.embed_tokens = types.SimpleNamespace(
                weight=_FakeArray(np.linspace(-0.5, 0.5, VOCAB * HIDDEN, dtype=np.float32).reshape(
                    VOCAB, HIDDEN
                ))
            )
            self.layers = []
            # Populate every module path referenced by the adapter.
            max_layer = max(int(k.split(".")[1]) for k in paired)
            for _ in range(max_layer + 1):
                self.layers.append(
                    types.SimpleNamespace(
                        self_attn=types.SimpleNamespace(),
                        linear_attn=types.SimpleNamespace(),
                        mlp=types.SimpleNamespace(),
                    )
                )
            for prefix, (a_arr, b_arr) in paired.items():
                _, layer_idx, group, leaf = prefix.split(".")
                setattr(
                    getattr(self.layers[int(layer_idx)], group),
                    leaf,
                    _FakeLinear(b_arr.shape[0], a_arr.shape[1]),
                )

        def __call__(self, ids):
            # Pass token embeddings through the first wrapped linear to prove LoRA executes.
            emb = self.embed_tokens.weight[ids]
            first_prefix = next(iter(paired))
            _, layer_idx, group, leaf = first_prefix.split(".")
            first_mod = getattr(getattr(self.layers[int(layer_idx)], group), leaf)
            delta = first_mod(emb)
            # Project delta back to hidden dim deterministically.
            return emb + delta[:, :, :HIDDEN] * 0.01

    fake_model = types.SimpleNamespace(language_model=types.SimpleNamespace(model=_FakeInner()))
    cfg_ok = cfg_for(
        world,
        snapshot,
        out=world[0] / "heldout" / "quick2" / "val" / "logits" / "mlx-ok",
        backend="mlx-metal",
    )
    row = sc.run_score(cfg_ok, device="mlx", dtype="bf16", mlx_loader=lambda _p: (fake_model, None))
    assert row["backend"] == "mlx-metal"
    assert row["device"] == "mlx"
    assert row["dtype"] == "bf16"
    env = json.loads((cfg_ok.out / "env.json").read_text())
    assert env["backend"] == "mlx-metal"
    assert env["device_metadata"]["metal_available"] is True
    assert env["device_metadata"]["metal_device_name"] == "Apple M3 Max"
    assert env["linear_attention_kernels"]["chunk_gated_delta_rule"] == "mlx.metal.gated_delta_rule"
    logits = np.fromfile(cfg_ok.out / "logits.f32", dtype="<f4").reshape(12, -1)
    assert np.isfinite(logits[:, :2]).all()


def test_val_parity_gate_passes_at_zero_flips_and_refuses_flips_or_excess_error(world, tmp_path):
    rows = world[3]
    k = [r["k"] for r in rows]
    kmax = max(k)
    n = len(rows)
    base_logits = np.full((n, kmax), -np.inf, dtype=np.float32)
    for i, ki in enumerate(k):
        base_logits[i, :ki] = np.linspace(0.0, 2.0, ki, dtype=np.float32)

    def write_dir(name: str, logits: np.ndarray, *, device: str, backend: str) -> Path:
        d = tmp_path / "heldout" / "quick2" / "parity" / name
        d.mkdir(parents=True)
        logits.astype("<f4").tofile(d / "logits.f32")
        idx = {
            "format": sc.LOGITS_FORMAT,
            "n": n,
            "kmax": kmax,
            "k": k,
            "slots": [r["slot"] for r in rows],
            "ordinals": list(range(n)),
            "rows_manifest_sha256": sha(world[4] / "manifest.json"),
            "adapter_sha256": sha(world[5]),
            "seed": 0,
            "dtype": "bf16",
            "device": device,
            "backend": backend,
            "forward_wall_s": 1.0,
        }
        (d / "index.json").write_text(json.dumps(idx, sort_keys=True), encoding="utf-8")
        env = sc.environment(device, "bf16", backend=backend)
        (d / "env.json").write_text(json.dumps(env, sort_keys=True), encoding="utf-8")
        return d

    ref = write_dir("ref", base_logits, device="mps", backend="mps-reference")
    cand_ok = write_dir("cand-ok", base_logits + 0.01, device="mlx", backend="mlx-metal")
    out_ok = tmp_path / "heldout" / "quick2" / "parity" / "pass.json"
    rc = sc.main(
        [
            "parity",
            "--reference",
            str(ref),
            "--candidate",
            str(cand_ok),
            "--out",
            str(out_ok),
            "--expected-rows",
            str(n),
            "--max-abs-diff",
            "0.6",
        ]
    )
    assert rc == 0
    rep = json.loads(out_ok.read_text(encoding="utf-8"))
    assert rep["format"] == sc.PARITY_FORMAT
    assert rep["passed"] is True
    assert rep["argmax_flips"] == 0
    assert rep["rows"] == n
    assert rep["candidate_backend"] == "mlx-metal"

    # Any argmax flip refuses.
    flipped = base_logits.copy()
    flipped[0, 0] = 10.0
    cand_flip = write_dir("cand-flip", flipped, device="mlx", backend="mlx-metal")
    with pytest.raises(sc.ScoreRefusal, match="argmax_flips=1"):
        sc.run_parity_gate(
            ref,
            cand_flip,
            tmp_path / "heldout" / "quick2" / "parity" / "flip.json",
            expected_rows=n,
        )

    # Error exceeding registered bf16 tolerance refuses even with zero flips.
    shifted = base_logits + 0.75
    cand_tol = write_dir("cand-tol", shifted, device="mlx", backend="mlx-metal")
    with pytest.raises(sc.ScoreRefusal, match="val parity gate failed"):
        sc.run_parity_gate(
            ref,
            cand_tol,
            tmp_path / "heldout" / "quick2" / "parity" / "tol.json",
            expected_rows=n,
            max_abs_diff_tol=0.6,
        )

    # Wrong row count (e.g. default 364 vs 12) refuses.
    with pytest.raises(sc.ScoreRefusal, match="requires 364 val rows"):
        sc.run_parity_gate(
            ref,
            cand_ok,
            tmp_path / "heldout" / "quick2" / "parity" / "count.json",
        )

