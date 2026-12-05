//! Lane W (Lappi v2, 2026-12-04), acceptance 2: a merged release's D17 distribution equals the
//! LoRA-composed forward's on ONE backend.
//!
//! **The one backend** is ojas's Tape ([`TapeStepProvider`]) on the CPU with
//! `Numerics::Exact` and f32 storage, the provider the trainer runs (qd-train-metal on Metal,
//! qd-train-cuda on CUDA) on the device it can run here without a GPU. Both arms run on it:
//!
//! * **composed**: the base tower, the synthetic adapter's LoRA factors on every D6 target
//!   (`y = x W^T + (alpha / r) (x A^T) B^T`), and the 17-row readout `h (E[ids] + D17)^T` of
//!   [`qd_train::d17::D17`], the trainer's own readout;
//! * **merged**: the release `qd-merge-lora` wrote from the same base and adapter (zero adapters
//!   on the provider, so `y = x W'^T`), and the D17 that release carries, read through
//!   `qd_metal::weights::open_answer_delta` (the loader `qd-metal` serves it with), so the
//!   release's `d17` block and its file are what the arm reads.
//!
//! **The synthetic adapter** changes four elements of every target by a factor that keeps the
//! merged weight exactly representable in bf16: `A[k, i_k] = 1`, `B[o_k, k] = c_k W[o_k, i_k] / s`
//! with `s = alpha / r = 2` and `c = (3, 3, -1, 1)`, so `W' = (1 + c) W` is `4W`, `4W`, `0`
//! and `2W`: a power-of-two multiple of a bf16 value (or zero), exact in f64, f32 and bf16. The
//! merge's `delta_rel_l2_error` is therefore 0 for every target, which the test asserts, and the
//! two arms hold the same weights exactly: they differ only in the order f32 sums are taken.
//!
//! **The tolerance, stated before the first run (2026-12-04): rel-L2 of the 17 logits `<= 1e-3`,
//! with the same argmax.** The first-order f32 rounding bound of a forward is about
//! `u * sum_i n_i`, the unit roundoff `u = 2^-24` times the widths of the reductions on the path.
//! For this tower (hidden 64, intermediate 128, GDN key 128 / value 32, attention 2 x 256 heads,
//! o_proj 512 wide, T under 32) that sum is under 1,600, so about `1e-4`. `1e-3` allows a 10x
//! amplification through the norms and softmaxes, and is still 14x tighter than lane B's
//! merge-rounding-only gap on quick2 (0.0142, AUDIT/lappi-v2-2026-12-04/lane-b/RESULT.md): a merge
//! that rounded away part of the update would not pass it. The test also asserts its own power:
//! the adapter alone, D17 alone, alpha doubled, the noul row swapped with P, and D17 zeroed each
//! move the logits by at least `10 * TOL`.
//!
//! macOS only: the Tape and qd-metal's loader build where tessl builds. CPU only, no GPU.

#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ojas_core::{Budget, DType, Numerics, Tensor};
use ojas_cpu::CpuBackend;
use ojas_io::SafeTensors;
use ojas_model::lora::{LoraConfig, LoraSite};
use ojas_model::qwen35::adapters::BaseIdentity;
use ojas_model::qwen35::{
    DeviceHooks, LORA_KINDS, LoraInit, LoraTarget, OpenConfig, Qwen35Lora, TapeStepProvider,
    lora_targets,
};
use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
use ojas_qwen35::Snapshot;
use qd_export::bf16::bf16_bits_to_f32;
use qd_export::lora_merge::{MergeRequest, TEXT_PREFIX, merge_lora};
use qd_export::safetensors::{Dtype, PlannedTensor, SafeTensorsFile, Writer, sha256_file};
use qd_export::{ExportRequest, export};
use qd_train::d17::{D17, D17_ROWS};
use qd_train::step::{BankMode, RowTargets, SequenceJob, StepError, StepProvider};
use serde_json::Value;

/// The tolerance on the rel-L2 of the 17 logits; see the module doc for why it is this value.
const TOL: f64 = 1e-3;
/// The rank and alpha of the synthetic adapter: scaling 2.
const RANK: usize = 4;
const ALPHA: u32 = 8;
/// `W' = (1 + c) W` for the four changed elements of a target.
const C: [f32; RANK] = [3.0, 3.0, -1.0, 1.0];
const EMBED: &str = "model.language_model.embed_tokens.weight";

static N: AtomicU64 = AtomicU64::new(0);

struct Temp(PathBuf);
impl Temp {
    fn new(tag: &str) -> Self {
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "qd-train-metal-merged-d17-{tag}-{}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        // A leftover temp dir only costs disk.
        let _ignored = std::fs::remove_dir_all(&self.0);
    }
}

fn tiny() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../qd-metal/tests/fixtures/span/tiny")
}

fn hex(b: [u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The tiny fixture tower as a plain base snapshot: `qd_export::export` writes it as a release
/// (as qd-metal's own tests do), and only the snapshot files are kept: config, tokenizer, weights.
fn base_snapshot(root: &Path) -> PathBuf {
    let snapshot = tiny().join("snapshot");
    let manifest: Value = serde_json::from_slice(
        &std::fs::read(tiny().join("source.safetensors.manifest.json")).unwrap(),
    )
    .unwrap();
    let release = root.join("tiny-release");
    export(&ExportRequest {
        source: tiny().join("source.safetensors"),
        source_manifest: Some(tiny().join("source.safetensors.manifest.json")),
        base_snapshot: snapshot.clone(),
        tokenizer_sha256: hex(sha256_file(&snapshot.join("tokenizer.json")).unwrap()),
        expect_vocab_size: usize::try_from(manifest["vocab_size"].as_u64().unwrap()).unwrap(),
        calibration: None,
        calibration_report: None,
        exclude_families: Vec::new(),
        uncalibrated_reason: Some("tiny fixture: not served with a table".to_string()),
        train_manifest: tiny().join("train.json"),
        allow_extra: Vec::new(),
        averaged_head_preregistration: None,
        ft_ledger: None,
        adapter_visibility: qd_export::AdapterVisibility::Public,
        out: release.clone(),
    })
    .expect("the tiny fixture exports");
    let base = root.join("base");
    std::fs::create_dir_all(&base).unwrap();
    for f in std::fs::read_dir(&snapshot).unwrap() {
        let f = f.unwrap();
        std::fs::copy(f.path(), base.join(f.file_name())).unwrap();
    }
    std::fs::copy(release.join("model.safetensors"), base.join("model.safetensors")).unwrap();
    base
}

fn read_bytes(f: &SafeTensorsFile, name: &str) -> Vec<u8> {
    let info = &f.tensors()[name];
    let mut buf = vec![0u8; usize::try_from(info.nbytes()).unwrap()];
    f.read_tensor_range(info, 0, &mut buf).unwrap();
    buf
}

/// One target's factors as the adapter file holds them: `A` `[r, in]`, the fused `B` `[out, r]`.
struct Factors {
    module: String,
    a: Vec<f32>,
    b: Vec<f32>,
}

/// The synthetic adapter for every target of the base: four elements per target, at the four
/// largest `|W|`, scaled by `1 + c` (module doc).
fn synthetic_factors(base: &Path, targets: &[LoraTarget], alpha: u32) -> Vec<Factors> {
    let f = SafeTensorsFile::open(&base.join("model.safetensors")).unwrap();
    let s = f64::from(alpha) / RANK as f64;
    targets
        .iter()
        .map(|t| {
            let info = &f.tensors()[&t.name];
            assert_eq!(info.dtype, Dtype::Bf16, "{}", t.name);
            let (out, inp) = (info.shape[0], info.shape[1]);
            let w: Vec<f32> = read_bytes(&f, &t.name)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_bits_to_f32(u16::from_le_bytes(*c)))
                .collect();
            let mut order: Vec<usize> = (0..w.len()).collect();
            order.sort_by(|x, y| w[*y].abs().total_cmp(&w[*x].abs()).then(x.cmp(y)));
            let mut a = vec![0f32; RANK * inp];
            let mut b = vec![0f32; out * RANK];
            for (k, &flat) in order.iter().take(RANK).enumerate() {
                let (o, i) = (flat / inp, flat % inp);
                assert!(w[flat] != 0.0, "{}: a zero weight among the largest", t.name);
                a[k * inp + i] = 1.0;
                // c W / s: W is bf16, s a power of two and c small, so this is exact in f32.
                b[o * RANK + k] = (f64::from(C[k]) * f64::from(w[flat]) / s) as f32;
            }
            let module = t
                .module()
                .strip_prefix(TEXT_PREFIX)
                .unwrap_or_else(|| panic!("{} is not under {TEXT_PREFIX}", t.name))
                .to_string();
            Factors { module, a, b }
        })
        .collect()
}

/// The 17-row delta: multiples of 1/16 (exact), rows distinct, noul (row 16) and P (row 15)
/// pushed apart so swapping them shows.
fn synthetic_d17(hidden: usize) -> Vec<f32> {
    let mut d = Vec::with_capacity(D17_ROWS * hidden);
    for r in 0..D17_ROWS {
        for j in 0..hidden {
            let v = ((r * 31 + j * 17) % 13) as f32 - 6.0;
            let bias = match r {
                15 => -0.75,
                16 => 0.75,
                _ => 0.0,
            };
            d.push(v / 16.0 + bias);
        }
    }
    d
}

fn write_adapter(path: &Path, factors: &[Factors], hidden: usize, d17: Option<&[f32]>, out_in: &[(usize, usize)]) {
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (f, &(out, inp)) in factors.iter().zip(out_in) {
        tensors.push((format!("{}.lora_A.weight", f.module), vec![RANK, inp], f.a.clone()));
        tensors.push((format!("{}.lora_B.weight", f.module), vec![out, RANK], f.b.clone()));
    }
    if let Some(d) = d17 {
        tensors.push(("d17.delta".to_string(), vec![D17_ROWS, hidden], d.to_vec()));
    }
    let plan = tensors
        .iter()
        .map(|(n, shape, _)| PlannedTensor {
            name: n.clone(),
            dtype: Dtype::F32,
            shape: shape.clone(),
        })
        .collect();
    let mut w = Writer::create(path, plan).unwrap();
    for p in w.order() {
        let (_, _, v) = tensors.iter().find(|(n, _, _)| *n == p.name).unwrap();
        w.begin(&p.name).unwrap();
        w.write(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
            .unwrap();
        w.end().unwrap();
    }
    w.finish().unwrap();
}

/// The Tape over `dir`'s `model.safetensors`, on the CPU, f32 storage, exact numerics.
struct Tape {
    snapshot: Snapshot,
    targets: Vec<LoraTarget>,
}

impl Tape {
    fn new(dir: &Path) -> Self {
        let snapshot = Snapshot::from_dir(dir).expect("snapshot");
        let file = SafeTensors::open(&dir.join("model.safetensors")).expect("weights");
        let targets = lora_targets(
            &snapshot.config.tape_spec(),
            &file,
            &snapshot.config.tower_prefix,
            &LORA_KINDS,
        )
        .expect("targets");
        Self { snapshot, targets }
    }

    /// Open the provider with `factors` (by module, in `self.targets` order) or zero adapters.
    fn open(
        &self,
        dir: &Path,
        widest: usize,
        alpha: u32,
        factors: Option<&[Factors]>,
    ) -> TapeStepProvider<CpuBackend> {
        let spec = self.snapshot.config.tape_spec();
        let budget = Budget::new(4 << 30);
        let mut lora = Qwen35Lora::empty(&spec);
        for (n, t) in self.targets.iter().enumerate() {
            let out: usize = t.out_parts.iter().sum();
            let (a, b) = match factors {
                Some(f) => (f[n].a.clone(), f[n].b.clone()),
                None => (vec![0.0; RANK * t.in_features], vec![0.0; out * RANK]),
            };
            let a = Tensor::from_f32(&a, &[RANK, t.in_features], &budget).unwrap();
            let b = t
                .split_b(&spec, &b, RANK)
                .into_iter()
                .zip(&t.out_parts)
                .map(|(part, &rows)| Tensor::from_f32(&part, &[rows, RANK], &budget).unwrap())
                .collect();
            *lora.slot_mut(t.layer, t.kind).expect("a slot") = Some(LoraSite { a, b });
        }
        let path = dir.join("model.safetensors");
        let cfg = OpenConfig {
            spec,
            prefix: self.snapshot.config.tower_prefix.clone(),
            base_path: path.clone(),
            base_id: BaseIdentity {
                file_name: "model.safetensors".to_string(),
                sha256: hex(sha256_file(&path).unwrap()),
                quantizer: None,
            },
            linears: DType::F32,
            table: DType::F32,
            widest,
            chunk: DEFAULT_CE_CHUNK,
            activations: ActivationCheckpoint::Off,
        };
        TapeStepProvider::open_lora(
            CpuBackend::new(budget).with_numerics(Numerics::Exact),
            DeviceHooks::default(),
            cfg,
            LoraInit {
                config: LoraConfig::new(RANK, alpha as f32, 0.0).unwrap(),
                targets: self.targets.clone(),
                adapters: lora,
            },
        )
        .expect("the Tape opens")
    }
}

/// The final-norm hidden state at the last position of `tokens`.
fn last_hidden(p: &mut TapeStepProvider<CpuBackend>, tokens: &[u32]) -> Vec<f32> {
    let last = [u32::try_from(tokens.len() - 1).unwrap()];
    let mut got = Vec::new();
    {
        let mut read = |_: &[u32], h: &[f32]| -> Result<Vec<f32>, StepError> {
            got = h.to_vec();
            Ok(vec![0.0; h.len()])
        };
        let job = SequenceJob {
            tokens,
            rows: RowTargets {
                positions: &[],
                targets: &[],
                scale: 1.0,
            },
            hidden_at: &last,
        };
        p.accumulate(&job, BankMode::Overwrite, Some(&mut read))
            .expect("the forward");
    }
    assert_eq!(got.len(), p.hidden_size());
    got
}

fn d17_logits(model: &Path, ids: [u32; D17_ROWS], delta: &[f32], hidden: &[f32]) -> Vec<f32> {
    let mut d = D17::from_safetensors(&model.join("model.safetensors"), EMBED, ids).unwrap();
    d.set_delta(delta).unwrap();
    d.logits(hidden).unwrap()
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let d: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
        .sum();
    let r: f64 = b.iter().map(|y| f64::from(*y).powi(2)).sum();
    d.sqrt() / r.sqrt()
}

fn softmax(v: &[f32]) -> Vec<f64> {
    let top = v.iter().fold(f64::NEG_INFINITY, |m, x| m.max(f64::from(*x)));
    let e: Vec<f64> = v.iter().map(|x| (f64::from(*x) - top).exp()).collect();
    let z: f64 = e.iter().sum();
    e.into_iter().map(|x| x / z).collect()
}

fn argmax(v: &[f32]) -> usize {
    (1..v.len()).fold(0, |best, j| if v[j] > v[best] { j } else { best })
}

/// Prompts over the tiny vocabulary (`tokenizer.json`): a code-defect choice prompt ending at
/// `qd_answer`, and a shorter one.
const PROMPTS: [&[u32]; 2] = [
    &[18, 19, 20, 25, 26, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 35, 41, 37, 42, 39, 47, 48, 49, 50, 51, 52, 53, 59, 60, 28, 61, 62, 63, 1, 64, 2, 65, 3, 66, 4, 67, 17, 68, 69, 70],
    &[18, 19, 20, 48, 55, 56, 57, 58, 59, 60, 28, 61, 62, 63, 1, 64, 2, 65, 17, 68, 69, 70],
];

#[test]
fn a_merged_release_scores_the_d17_distribution_of_the_lora_composed_forward() {
    let root = Temp::new("parity");
    let base = base_snapshot(&root.0);
    let tape = Tape::new(&base);
    let hidden = tape.snapshot.config.tape_spec().hidden;
    let ids = *qd_metal::tokenizer::QwenTokenizer::load(&base.join("tokenizer.json"))
        .unwrap()
        .letter_ids();
    let out_in: Vec<(usize, usize)> = tape
        .targets
        .iter()
        .map(|t| (t.out_parts.iter().sum(), t.in_features))
        .collect();
    let factors = synthetic_factors(&base, &tape.targets, ALPHA);
    let delta = synthetic_d17(hidden);
    let adapter = root.0.join("adapter.safetensors");
    write_adapter(&adapter, &factors, hidden, Some(&delta), &out_in);

    let base_sha = hex(sha256_file(&base.join("model.safetensors")).unwrap());
    let merge = |alpha: u32, out: &str| {
        let req = MergeRequest {
            base_snapshot: base.clone(),
            base_sha256: base_sha.clone(),
            adapter: adapter.clone(),
            adapter_sha256: hex(sha256_file(&adapter).unwrap()),
            rank: RANK,
            alpha,
            train_row: None,
            out: root.0.join(out),
        };
        let s = merge_lora(&req).expect("the merge with D17");
        (req.out, s)
    };
    let (release, summary) = merge(ALPHA, "release");
    for m in &summary.merged {
        assert_eq!(
            m.delta_rel_l2_error, 0.0,
            "{}: the synthetic update must survive the bf16 round exactly",
            m.name
        );
    }
    // The release's D17, read by the loader qd-metal serves it with: bound to the manifest's d17
    // block, its file hash, the tower's width and the row order.
    let served = qd_metal::weights::open_answer_delta(&release, hidden)
        .expect("the release's d17 block binds its file")
        .expect("the release carries D17");
    let served_delta: Vec<f32> = (0..D17_ROWS).flat_map(|r| served.row(r).to_vec()).collect();
    assert_eq!(
        served_delta.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        delta.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "D17 is carried bit for bit"
    );

    let widest = PROMPTS.iter().map(|p| p.len()).max().unwrap();
    let mut composed = tape.open(&base, widest, ALPHA, Some(&factors));
    let mut plain = tape.open(&base, widest, ALPHA, None);
    let merged_tape = Tape::new(&release);
    let mut merged = merged_tape.open(&release, widest, ALPHA, None);
    let (alpha2_release, _) = merge(2 * ALPHA, "release-alpha2");
    let mut merged_alpha2 = Tape::new(&alpha2_release).open(&alpha2_release, widest, ALPHA, None);

    let zero = vec![0.0f32; D17_ROWS * hidden];
    let mut swapped = served_delta.clone();
    for j in 0..hidden {
        swapped.swap(15 * hidden + j, 16 * hidden + j);
    }
    for (n, prompt) in PROMPTS.iter().enumerate() {
        let hc = last_hidden(&mut composed, prompt);
        let hm = last_hidden(&mut merged, prompt);
        let want = d17_logits(&base, ids, &delta, &hc);
        let got = d17_logits(&release, ids, &served_delta, &hm);
        assert_eq!(got.len(), D17_ROWS, "17 rows, noul last");
        let rel = rel_l2(&got, &want);
        let (pg, pw) = (softmax(&got), softmax(&want));
        let dp = pg
            .iter()
            .zip(&pw)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        println!(
            "prompt {n}: merged vs composed D17 logits rel-L2 {rel:.3e} (tolerance {TOL:.0e}), \
             max |dp| {dp:.3e}, p(noul) merged {:.6} composed {:.6}",
            pg[16], pw[16]
        );
        assert!(rel <= TOL, "prompt {n}: rel-L2 {rel} > {TOL}");
        assert_eq!(argmax(&got), argmax(&want), "prompt {n}: argmax");

        // The test's power: each of these moves the logits by at least 10x the tolerance.
        let hp = last_hidden(&mut plain, prompt);
        let h2 = last_hidden(&mut merged_alpha2, prompt);
        for (what, moved) in [
            ("the adapter alone", rel_l2(&d17_logits(&base, ids, &delta, &hp), &want)),
            ("D17 alone", rel_l2(&d17_logits(&base, ids, &zero, &hc), &want)),
            ("alpha doubled", rel_l2(&d17_logits(&alpha2_release, ids, &served_delta, &h2), &want)),
            ("noul swapped with P", rel_l2(&d17_logits(&release, ids, &swapped, &hm), &want)),
            ("D17 zeroed", rel_l2(&d17_logits(&release, ids, &zero, &hm), &want)),
        ] {
            println!("prompt {n}: {what} moves the logits by rel-L2 {moved:.3e}");
            assert!(
                moved >= 10.0 * TOL,
                "prompt {n}: {what} moves the logits by only {moved}; the comparison could not \
                 tell it from a match"
            );
        }
    }
}
