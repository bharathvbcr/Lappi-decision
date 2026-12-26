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
//! For this tower (hidden 64, intermediate 128, GDN key 128 / value 128, attention 2 x 256 heads,
//! o_proj 512 wide, T under 64) that sum is under 1,600, so about `1e-4`. `1e-3` allows a 10x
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
use ojas_model::qwen35::adapters::{BaseIdentity, QuantStorage, QuantizerRecord};
use ojas_model::qwen35::{
    DeviceHooks, LORA_KINDS, LoraInit, LoraTarget, OpenConfig, Qwen35Lora, TapeStepProvider,
    lora_targets,
};
use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
use ojas_qwen35::Snapshot;
use qd_export::bf16::bf16_bits_to_f32;
use qd_export::lora_merge::{MergeRequest, TEXT_PREFIX, merge_lora};
use qd_export::safetensors::{Dtype, PlannedTensor, SafeTensorsFile, Writer, sha256_file};
use qd_train::d17::{D17, D17_ROWS};
use qd_train::step::{BankMode, RowTargets, SequenceJob, StepError, StepProvider};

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

/// qd-train's tiny published tower (`crates/qd-train/tests/fixtures/tiny-published`, the rung (b)
/// fixture the Tape is checked against): a `qwen3_5` config with a `qwen3_5_text` text config, 4
/// layers (3 GDN, 1 attention), hidden 64, vocab 64, the tower in bf16.
fn tiny() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../qd-train/tests/fixtures/tiny-published")
}

fn hex(b: [u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The tiny tower as a plain base snapshot: its config and its init weights as `model.safetensors`
/// (the span head's f32 tensors ride along; the merge copies them as it copies any non-target).
fn base_snapshot(root: &Path) -> PathBuf {
    let base = root.join("base");
    std::fs::create_dir_all(&base).unwrap();
    std::fs::copy(tiny().join("config.json"), base.join("config.json")).unwrap();
    std::fs::copy(
        tiny().join("init.safetensors"),
        base.join("model.safetensors"),
    )
    .unwrap();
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
                assert!(
                    w[flat] != 0.0,
                    "{}: a zero weight among the largest",
                    t.name
                );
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

fn write_adapter(
    path: &Path,
    factors: &[Factors],
    hidden: usize,
    d17: Option<&[f32]>,
    out_in: &[(usize, usize)],
) {
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (f, &(out, inp)) in factors.iter().zip(out_in) {
        tensors.push((
            format!("{}.lora_A.weight", f.module),
            vec![RANK, inp],
            f.a.clone(),
        ));
        tensors.push((
            format!("{}.lora_B.weight", f.module),
            vec![out, RANK],
            f.b.clone(),
        ));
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
        self.open_with(dir, widest, alpha, factors, None)
    }

    /// [`Tape::open`], with `quantizer` recorded in the base identity (and so in every adapter
    /// checkpoint's `ojas.adapter.quant.*` metadata).
    fn open_with(
        &self,
        dir: &Path,
        widest: usize,
        alpha: u32,
        factors: Option<&[Factors]>,
        quantizer: Option<QuantizerRecord>,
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
        let cfg = OpenConfig::new(
            spec,
            self.snapshot.config.tower_prefix.clone(),
            path.clone(),
            BaseIdentity::single(
                "model.safetensors",
                hex(sha256_file(&path).unwrap()),
                quantizer,
            ),
            widest,
        )
        .with_linears(DType::F32)
        .with_table(DType::F32)
        .with_chunk(DEFAULT_CE_CHUNK)
        .with_activations(ActivationCheckpoint::Off);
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
    let top = v
        .iter()
        .fold(f64::NEG_INFINITY, |m, x| m.max(f64::from(*x)));
    let e: Vec<f64> = v.iter().map(|x| (f64::from(*x) - top).exp()).collect();
    let z: f64 = e.iter().sum();
    e.into_iter().map(|x| x / z).collect()
}

fn argmax(v: &[f32]) -> usize {
    (1..v.len()).fold(0, |best, j| if v[j] > v[best] { j } else { best })
}

/// The 17 answer ids of the readout, A..P then noul: distinct ids of the tiny vocabulary (64).
const ANSWER_IDS: [u32; D17_ROWS] = [
    40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
];

/// Two prompts over the tiny vocabulary (ids 1..63; the tower is synthetic, so any ids serve),
/// one ending on an answer id.
const PROMPTS: [&[u32]; 2] = [
    &[
        3, 9, 27, 17, 51, 25, 11, 33, 37, 47, 29, 23, 5, 15, 45, 7, 21, 63, 61, 55, 1, 2, 3, 4, 6,
        8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40,
    ],
    &[19, 38, 13, 26, 52, 41, 18, 36, 9, 58, 60, 31, 62, 57, 56],
];

#[test]
fn a_merged_release_scores_the_d17_distribution_of_the_lora_composed_forward() {
    let root = Temp::new("parity");
    let base = base_snapshot(&root.0);
    let tape = Tape::new(&base);
    let hidden = tape.snapshot.config.tape_spec().hidden;
    let ids = ANSWER_IDS;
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
            pins_from: None,
            arm: None,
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
            (
                "the adapter alone",
                rel_l2(&d17_logits(&base, ids, &delta, &hp), &want),
            ),
            (
                "D17 alone",
                rel_l2(&d17_logits(&base, ids, &zero, &hc), &want),
            ),
            (
                "alpha doubled",
                rel_l2(&d17_logits(&alpha2_release, ids, &served_delta, &h2), &want),
            ),
            (
                "noul swapped with P",
                rel_l2(&d17_logits(&release, ids, &swapped, &hm), &want),
            ),
            (
                "D17 zeroed",
                rel_l2(&d17_logits(&release, ids, &zero, &hm), &want),
            ),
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

// ---- Lane INT3 (2026-12-05): a trainer-written checkpoint through the export, the merge and the
// D17 readout; and registration 1's eval pre-pass scored on the CPU. --------------------------------
//
// The checkpoint is written by ojas-train's own loop (`train_with_table` under `TableRule::Lora`,
// `CheckpointPolicy` every step) driving the Tape provider over the tiny tower, so its layout is
// the one the pinned ojas writes (flat, `ckpt-N/provider/{adapters,moments}.safetensors`, ojas
// 55a86c12 and later; the pin before the public tree, 83c1b003, wrote the nested layout, which
// `nest` below rebuilds so the export still reads both). The objective is a test
// one: next-token rows over the tiny vocabulary for the adapters, and a constant host gradient so
// D17 and the span head entry move. The ledger row is a hand-built JSON line with the fields
// the export binds (`row_id`, `run_kind`, `recipe.optimizer_recipe`, `protocol.seed`,
// `metrics.lora.base_safetensors_sha256`); the real row writer is not run here.

use qd_export::checkpoint_export::{
    CheckpointExportRequest, CheckpointLayout, EXPORT_ADAPTER_FILE, EXPORT_MANIFEST_FILE,
    ExportManifestRef, export_checkpoint,
};
use qd_export::identity::ArmSelection;
use qd_export::lora_merge::{PinSource, verify_merged_release};
use qd_train::ft_data::HostSpanHead;
use qd_train::recipe::{LoraHostNames, OptimizerRecipe};
use qd_train::run_control::{ConsumedPrefix, MonotonicClock, WallClockCap};
use qd_train::schedule::LrSchedule;
use qd_train::span_head::{PARAMETER_NAMES, SpanHead};
use qd_train::step::ParamSpec;
use qd_train::trainer::{
    BatchCounts, CheckpointPolicy, ConsumedBatch, Hooks, HostParams, LappiTrainConfig,
    MicroBatchPlan, MicroLoss, Objective, SequenceWork, TableRule, TrainError, train_with_table,
};

const SEED: u64 = 7;
const SPAN_ENTRY: [&str; 1] = ["span_head.start"];

/// The span head's host entries a checkpoint is trained with.
#[derive(Clone, Copy)]
enum SpanEntries {
    /// One hand-named entry under the release's prefix, `span_head.start`.
    HandNamed,
    /// The real head's: what `qd_train::ft_data::HostSpanHead` registers (torch's bare names, at
    /// their shapes), as the trainers train it.
    RealHead,
    /// The real head's, with the first one moved under `span_head.`: a mixed set.
    Mixed,
}

impl SpanEntries {
    fn specs(self, hidden: usize) -> Vec<ParamSpec> {
        match self {
            Self::HandNamed => vec![ParamSpec::new(SPAN_ENTRY[0], &[2])],
            Self::RealHead | Self::Mixed => {
                let head = HostSpanHead::new(SpanHead::zeros(hidden).expect("a zero head"))
                    .expect("the real host span head");
                let mut specs = head.entries();
                if matches!(self, Self::Mixed) {
                    specs[0].name = format!("span_head.{}", specs[0].name);
                }
                specs
            }
        }
    }
}

struct CkptBatch(u64);

impl ConsumedBatch for CkptBatch {
    fn index(&self) -> u64 {
        self.0
    }

    fn fold_into(&self, prefix: &mut ConsumedPrefix) -> Result<(), TrainError> {
        prefix.fold(&[&self.0.to_be_bytes()]);
        Ok(())
    }
}

/// D17 (zeros at the start, as the trainer's) and the span head's entries, each stepped by a
/// constant gradient; the adapters learn next-token rows through the provider.
struct CkptObjective {
    hidden: usize,
    span: Vec<ParamSpec>,
    values: Vec<Vec<f32>>,
    grads: Vec<Option<Vec<f32>>>,
}

impl CkptObjective {
    fn new(hidden: usize, span: Vec<ParamSpec>) -> Self {
        let mut values = vec![vec![0.0; D17_ROWS * hidden]];
        values.extend(
            span.iter()
                .map(|s| vec![0.25; s.shape.iter().product::<usize>()]),
        );
        Self {
            hidden,
            grads: vec![None; values.len()],
            span,
            values,
        }
    }
}

impl HostParams for CkptObjective {
    fn entries(&self) -> Vec<ParamSpec> {
        let mut e = vec![ParamSpec::new("d17.delta", &[D17_ROWS, self.hidden])];
        e.extend(self.span.iter().cloned());
        e
    }

    fn zero_grads(&mut self) {
        self.grads.iter_mut().for_each(|g| *g = None);
    }

    fn grads(&self) -> Vec<Option<&[f32]>> {
        self.grads.iter().map(|g| g.as_deref()).collect()
    }

    fn values(&self) -> Vec<&[f32]> {
        self.values.iter().map(Vec::as_slice).collect()
    }

    fn values_and_grads(&mut self) -> Vec<(&mut [f32], Option<&[f32]>)> {
        self.values
            .iter_mut()
            .zip(self.grads.iter())
            .map(|(v, g)| (v.as_mut_slice(), g.as_deref()))
            .collect()
    }
}

impl Objective for CkptObjective {
    type Batch = CkptBatch;

    fn run_kind(&self) -> &'static str {
        "ft"
    }

    fn plan(&mut self, batch: &CkptBatch) -> Result<MicroBatchPlan, TrainError> {
        let tokens: Vec<u32> = (0..12u64)
            .map(|k| u32::try_from(1 + (batch.0 * 5 + k * 7) % 63).unwrap())
            .collect();
        Ok(MicroBatchPlan {
            sequences: vec![SequenceWork {
                positions: (0..11).collect(),
                targets: tokens[1..].to_vec(),
                tokens,
                hidden_at: Vec::new(),
            }],
            row_scale: 1.0 / 11.0,
            counts: BatchCounts::default(),
        })
    }

    /// A checkpointed run binds its shard set's digest (ojas refuses one without it); any
    /// lower-hex sha256 stands in for this toy set's.
    fn shard_digest(&self) -> Option<&str> {
        Some("5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a")
    }

    fn hidden_grad(
        &mut self,
        _seq: usize,
        _positions: &[u32],
        _hidden: &[f32],
        _width: usize,
    ) -> Result<Vec<f32>, TrainError> {
        Err(TrainError::Refused("no outside loss".into()))
    }

    fn close(&mut self, row_loss_sums: &[f64]) -> Result<MicroLoss, TrainError> {
        for (n, (g, v)) in self.grads.iter_mut().zip(&self.values).enumerate() {
            // Distinct per element, so D17's value and its moments are told apart below.
            *g = Some(
                (0..v.len())
                    .map(|i| 0.01 * (1 + (i + n) % 5) as f32)
                    .collect(),
            );
        }
        Ok(MicroLoss {
            total: row_loss_sums.iter().sum::<f64>() / 11.0,
            channels: Vec::new(),
        })
    }

    fn host(&mut self) -> Option<&mut dyn HostParams> {
        Some(self)
    }

    fn host_ref(&self) -> Option<&dyn HostParams> {
        Some(self)
    }
}

/// A trainer-written checkpoint of two optimizer steps over the tiny tower, under `root`, its
/// host holding D17 and the span head's entries spelled as `span` says.
fn trained_checkpoint(root: &Path, base: &Path, span: SpanEntries) -> PathBuf {
    trained_checkpoint_with(root, base, span, None)
}

/// [`trained_checkpoint`], with `quantizer` in the provider's base identity.
fn trained_checkpoint_with(
    root: &Path,
    base: &Path,
    span: SpanEntries,
    quantizer: Option<QuantizerRecord>,
) -> PathBuf {
    let tape = Tape::new(base);
    let hidden = tape.snapshot.config.tape_spec().hidden;
    let factors = synthetic_factors(base, &tape.targets, ALPHA);
    let mut provider = tape.open_with(base, 12, ALPHA, Some(&factors), quantizer);
    let specs = span.specs(hidden);
    let span_names: Vec<String> = specs.iter().map(|s| s.name.clone()).collect();
    let span_refs: Vec<&str> = span_names.iter().map(String::as_str).collect();
    let mut objective = CkptObjective::new(hidden, specs);
    let cfg = LappiTrainConfig::new(
        LrSchedule::new(1e-2, 3, 1, 0.0).expect("schedule"),
        OptimizerRecipe::adamw(1e-2)
            .with_beta2(0.999)
            .with_lower_layers(None),
        WallClockCap::new(3600.0).expect("cap"),
    )
    .with_grad_accum(1)
    .with_max_grad_norm(1.0)
    .with_epoch(0)
    .with_epochs(1)
    .with_seed(SEED)
    .with_checkpoint(Some(CheckpointPolicy {
        dir: root.join("checkpoints"),
        every: 1,
    }))
    .with_eta(None);
    let names = LoraHostNames {
        d17_entry: "d17.delta",
        span_head: &span_refs,
    };
    let batches = (0..2).map(|i| Ok::<_, TrainError>(CkptBatch(i)));
    let clock = MonotonicClock::new();
    let mut hooks = Hooks::default();
    let r = train_with_table(
        &mut provider,
        &mut objective,
        batches,
        &cfg,
        TableRule::Lora(names),
        &clock,
        None,
        &mut hooks,
    )
    .expect("two LoRA steps with checkpoints");
    r.final_checkpoint.expect("the final checkpoint")
}

/// A synthetic `lappi-arm-registration.v1` in `dir` whose one arm, `test.source`, trains over the
/// file whose sha256 is `base_sha` (lane QB): the arm every export here is made for.
fn source_arm(dir: &Path, base_sha: &str) -> ArmSelection {
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join("registration.json");
    let reg = serde_json::json!({
        "format": "lappi-arm-registration.v1",
        "name": "merged-release-synthetic",
        "status": "synthetic test fixture",
        "arms": {"test.source": {"train_base": {"role": "source", "safetensors_sha256": base_sha}, "quant": null}},
    });
    std::fs::write(&path, serde_json::to_vec_pretty(&reg).unwrap()).unwrap();
    ArmSelection {
        registration: path,
        arm: "test.source".to_owned(),
    }
}

/// The run's ft row as a ledger line: the fields the export binds.
fn ft_row(row_id: &str, seed: u64, base_sha: &str) -> String {
    serde_json::json!({
        "row_id": row_id, "run_kind": "ft",
        "protocol": {"seed": seed, "recipe_hash": "0".repeat(64)},
        "recipe": {"optimizer_recipe": "lora"},
        "metrics": {"lora.base_safetensors_sha256": {"state": "ran", "passed": true, "value": base_sha}},
    })
    .to_string()
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let dst = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_tree(&e.path(), &dst);
        } else {
            std::fs::copy(e.path(), dst).unwrap();
        }
    }
}

/// The same checkpoint relocated to the nested layout: `provider/{adapters,moments}.safetensors`
/// moved down into `provider/provider/` and `trainer.json`'s `provider_files` keys renamed to
/// match, nothing else changed. A constructed layout: it mirrors what ojas 83c1b003 (the pin before
/// the public tree) wrote, `save_state_with` writing into `dir.join("provider")` (ojas-model
/// `qwen35/step_provider.rs:1445-1447` at 83c1b003) under the loop's `ckpt-N/provider`. Each key
/// must occur exactly once, so nothing but the two `provider_files` keys is renamed.
fn nest(flat: &Path, to: &Path) {
    copy_tree(flat, to);
    let p = to.join("provider");
    std::fs::create_dir(p.join("provider")).unwrap();
    for f in ["adapters.safetensors", "moments.safetensors"] {
        std::fs::rename(p.join(f), p.join("provider").join(f)).unwrap();
    }
    let t = to.join("trainer.json");
    let mut text = std::fs::read_to_string(&t).unwrap();
    for f in ["adapters.safetensors", "moments.safetensors"] {
        let key = format!("\"{f}\"");
        assert_eq!(
            text.matches(&key).count(),
            1,
            "trainer.json names {key} once, as a provider_files key"
        );
        text = text.replace(&key, &format!("\"provider/{f}\""));
    }
    std::fs::write(t, text).unwrap();
}

struct Exported {
    _root: Temp,
    base: PathBuf,
    base_sha: String,
    ckpt: PathBuf,
    ledger: PathBuf,
}

fn exported_world(tag: &str) -> Exported {
    exported_world_with(tag, SpanEntries::HandNamed)
}

fn exported_world_with(tag: &str, span: SpanEntries) -> Exported {
    let root = Temp::new(tag);
    let base = base_snapshot(&root.0);
    let base_sha = hex(sha256_file(&base.join("model.safetensors")).unwrap());
    let ckpt = trained_checkpoint(&root.0, &base, span);
    let ledger = root.0.join("mac-ojas-int3.jsonl");
    std::fs::write(&ledger, format!("{}\n", ft_row("row-1", SEED, &base_sha))).unwrap();
    Exported {
        base,
        base_sha,
        ckpt,
        ledger,
        _root: root,
    }
}

impl Exported {
    fn export(
        &self,
        ckpt: &Path,
        out: &str,
    ) -> Result<qd_export::checkpoint_export::CheckpointExportSummary, qd_export::Refusal> {
        export_checkpoint(&CheckpointExportRequest {
            checkpoint: ckpt.to_path_buf(),
            ledger: self.ledger.clone(),
            row_id: "row-1".into(),
            arm: source_arm(&self._root.0, &self.base_sha),
            out: self._root.0.join(out),
        })
    }
}

fn f32s_of(f: &SafeTensorsFile, name: &str) -> Vec<f32> {
    read_bytes(f, name)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

#[test]
fn a_trainer_written_checkpoint_exports_merges_and_reads_out_its_d17() {
    let w = exported_world("ckpt-e2e");
    assert!(
        w.ckpt.join("provider/adapters.safetensors").is_file()
            && !w.ckpt.join("provider/provider").exists(),
        "the pinned trainer writes the flat layout"
    );
    assert_eq!(
        CheckpointLayout::detect(&w.ckpt).unwrap(),
        CheckpointLayout::Flat
    );

    // Fail-first: the checkpoint's own adapters file is not what the merge reads.
    let raw = w.ckpt.join("provider/adapters.safetensors");
    let raw_merge = merge_lora(&MergeRequest {
        base_snapshot: w.base.clone(),
        base_sha256: w.base_sha.clone(),
        adapter: raw.clone(),
        adapter_sha256: hex(sha256_file(&raw).unwrap()),
        rank: RANK,
        alpha: ALPHA,
        pins_from: None,
        arm: None,
        out: w._root.0.join("raw-merge"),
    });
    assert!(
        raw_merge.is_err(),
        "the raw checkpoint adapters merge: {raw_merge:?}"
    );

    let s = w.export(&w.ckpt, "export").expect("the export");
    assert_eq!(s.layout, CheckpointLayout::Flat);
    assert_eq!((s.rank, s.alpha), (RANK, ALPHA));
    assert_eq!(s.base_sha256, w.base_sha);
    assert_eq!(s.dropped, vec![SPAN_ENTRY[0].to_string()]);
    let out = w._root.0.join("export");
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(out.join(EXPORT_MANIFEST_FILE)).unwrap()).unwrap();
    assert_eq!(manifest["checkpoint"]["layout"], "flat");
    assert_eq!(manifest["dropped_host_entries"]["count"], 1);
    assert_eq!(
        manifest["adapter"]["sha256"].as_str(),
        Some(s.adapter_sha256.as_str())
    );

    // D17 is the host value, never its moments: host.f32 is value, m, v per entry, D17 first.
    let adapter = SafeTensorsFile::open(&out.join(EXPORT_ADAPTER_FILE)).unwrap();
    assert_eq!(
        adapter
            .metadata()
            .get("qd_export_checkpoint_layout")
            .map(String::as_str),
        Some("flat")
    );
    let hidden = s.hidden;
    let n = D17_ROWS * hidden;
    let host: Vec<f32> = std::fs::read(w.ckpt.join("host.f32"))
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let d17 = f32s_of(&adapter, "d17.delta");
    assert_eq!(
        bits(&d17),
        bits(&host[..n]),
        "the exported D17 is the host value"
    );
    assert_ne!(bits(&d17), bits(&host[n..2 * n]), "not the first moment");
    assert_ne!(
        bits(&d17),
        bits(&host[2 * n..3 * n]),
        "not the second moment"
    );
    assert!(
        d17.iter().any(|x| *x != 0.0),
        "D17 trained away from its zero init"
    );
    assert!(
        !adapter
            .tensors()
            .keys()
            .any(|k| k.starts_with(TEXT_PREFIX) || k.starts_with("adam_"))
    );

    // The merge, pinned by the export manifest.
    let mref = ExportManifestRef {
        path: out.join(EXPORT_MANIFEST_FILE),
        sha256: s.manifest_sha256.clone(),
    };
    let req = |sha: &str, out_name: &str| MergeRequest {
        base_snapshot: w.base.clone(),
        base_sha256: w.base_sha.clone(),
        adapter: out.join(EXPORT_ADAPTER_FILE),
        adapter_sha256: s.adapter_sha256.clone(),
        rank: RANK,
        alpha: ALPHA,
        pins_from: Some(PinSource::ExportManifest(ExportManifestRef {
            path: mref.path.clone(),
            sha256: sha.to_string(),
        })),
        arm: None,
        out: w._root.0.join(out_name),
    };
    let bad = merge_lora(&req(&"0".repeat(64), "release-bad")).expect_err("a wrong manifest pin");
    assert!(bad.detail.contains("not the pinned"), "{bad}");
    let mut wrong_alpha = req(&mref.sha256, "release-alpha");
    wrong_alpha.alpha = ALPHA * 2;
    let bad = merge_lora(&wrong_alpha).expect_err("an alpha that is not the manifest's");
    assert!(bad.detail.contains("alpha"), "{bad}");
    let merged = merge_lora(&req(&mref.sha256, "release")).expect("the merge from the export");
    let release = w._root.0.join("release");
    let verified = verify_merged_release(&release, None).expect("the merged release admits");
    let d = verified.d17.expect("the release carries D17");
    assert_eq!(
        d.content_sha256, s.d17_content_sha256,
        "the manifest pins the release's D17"
    );
    assert_eq!(merged.d17.unwrap().content_sha256, s.d17_content_sha256);
    let rm: serde_json::Value =
        serde_json::from_slice(&std::fs::read(release.join("release_manifest.json")).unwrap())
            .unwrap();
    assert_eq!(
        rm["export_manifest"]["sha256"].as_str(),
        Some(mref.sha256.as_str())
    );

    // The D17 readout on the CPU, through the loader qd-metal serves with.
    let served = qd_metal::weights::open_answer_delta(&release, hidden)
        .unwrap()
        .expect("D17");
    let served_delta: Vec<f32> = (0..D17_ROWS).flat_map(|r| served.row(r).to_vec()).collect();
    assert_eq!(bits(&served_delta), bits(&d17));
    let mut p = Tape::new(&release).open(&release, 16, ALPHA, None);
    for prompt in PROMPTS {
        let logits = d17_logits(
            &release,
            ANSWER_IDS,
            &served_delta,
            &last_hidden(&mut p, &prompt[..prompt.len().min(16)]),
        );
        assert_eq!(logits.len(), D17_ROWS);
        assert!(logits.iter().all(|x| x.is_finite()), "{logits:?}");
    }
}

#[test]
fn the_nested_layout_reads_the_same_adapter_and_every_other_shape_is_refused() {
    let w = exported_world("ckpt-layouts");
    let nested_dir = w._root.0.join("nested-ckpt");
    nest(&w.ckpt, &nested_dir);
    assert_eq!(
        CheckpointLayout::detect(&nested_dir).unwrap(),
        CheckpointLayout::Nested
    );
    let nested = w.export(&nested_dir, "nested").expect("nested");
    assert_eq!(nested.layout, CheckpointLayout::Nested);
    let flat = w.export(&w.ckpt, "flat").expect("flat");
    assert_eq!(flat.layout, CheckpointLayout::Flat);
    assert_eq!(flat.d17_content_sha256, nested.d17_content_sha256);
    let a = |d: &str| std::fs::read(w._root.0.join(d).join(EXPORT_ADAPTER_FILE)).unwrap();
    assert_ne!(a("flat"), a("nested"), "the header records the layout read");
    let fa = SafeTensorsFile::open(&w._root.0.join("flat").join(EXPORT_ADAPTER_FILE)).unwrap();
    let na = SafeTensorsFile::open(&w._root.0.join("nested").join(EXPORT_ADAPTER_FILE)).unwrap();
    for name in na.tensors().keys() {
        assert_eq!(read_bytes(&fa, name), read_bytes(&na, name), "{name}");
    }

    // The shapes below are edits of the nested checkpoint; `flat_case` edits the trainer's own.
    let case_of = |from: &Path, tag: &str, edit: &dyn Fn(&Path)| -> String {
        let dir = w._root.0.join(format!("case-{tag}"));
        copy_tree(from, &dir);
        edit(&dir);
        let e = w.export(&dir, &format!("out-{tag}")).expect_err(tag);
        assert!(
            !w._root.0.join(format!("out-{tag}")).exists(),
            "{tag}: nothing written"
        );
        e.detail
    };
    let case = |tag: &str, edit: &dyn Fn(&Path)| case_of(&nested_dir, tag, edit);
    let flat_case = |tag: &str, edit: &dyn Fn(&Path)| case_of(&w.ckpt, tag, edit);
    let pp = |d: &Path| d.join("provider/provider");
    let e = flat_case("flat-both", &|d| {
        std::fs::create_dir(pp(d)).unwrap();
        std::fs::copy(
            d.join("provider/adapters.safetensors"),
            pp(d).join("adapters.safetensors"),
        )
        .unwrap();
    });
    assert!(e.contains("both layouts"), "{e}");
    let e = flat_case("partial-flat", &|d| {
        std::fs::remove_file(d.join("provider/moments.safetensors")).unwrap()
    });
    assert!(
        e.contains("partial flat") && e.contains("moments.safetensors"),
        "{e}"
    );
    let e = flat_case("flat-ds-store", &|d| {
        std::fs::write(d.join("provider/.DS_Store"), b"x").unwrap()
    });
    assert!(e.contains(".DS_Store"), "{e}");
    let e = case("both", &|d| {
        std::fs::copy(
            pp(d).join("adapters.safetensors"),
            d.join("provider/adapters.safetensors"),
        )
        .unwrap();
    });
    assert!(e.contains("both layouts"), "{e}");
    let e = case("neither", &|d| std::fs::remove_dir_all(pp(d)).unwrap());
    assert!(e.contains("neither layout"), "{e}");
    let e = case("partial-nested", &|d| {
        std::fs::remove_file(pp(d).join("moments.safetensors")).unwrap()
    });
    assert!(
        e.contains("partial nested") && e.contains("moments.safetensors"),
        "{e}"
    );
    let e = case("ds-store", &|d| {
        std::fs::write(pp(d).join(".DS_Store"), b"x").unwrap()
    });
    assert!(e.contains(".DS_Store"), "{e}");
    let e = case("extra-top", &|d| {
        std::fs::write(d.join("provider/notes.txt"), b"x").unwrap()
    });
    assert!(e.contains("notes.txt"), "{e}");
    let e = case("listed-other", &|d| {
        // A flat directory whose trainer.json still lists the nested files.
        for f in ["adapters.safetensors", "moments.safetensors"] {
            std::fs::rename(pp(d).join(f), d.join("provider").join(f)).unwrap();
        }
        std::fs::remove_dir(pp(d)).unwrap();
    });
    assert!(e.contains("provider_files lists"), "{e}");
    let e = case("format", &|d| {
        let t = d.join("trainer.json");
        let s = std::fs::read_to_string(&t)
            .unwrap()
            .replace("qd-train-checkpoint-v2", "qd-train-checkpoint-v3");
        std::fs::write(t, s).unwrap();
    });
    assert!(e.contains("qd-train-checkpoint-v2"), "{e}");
    let e = case("layout-version", &|d| {
        // ojas.adapter.layout "1" -> "2" in the header, its digest re-recorded so only the version
        // is wrong.
        let a = pp(d).join("adapters.safetensors");
        let bytes = std::fs::read(&a).unwrap();
        let key = b"\"ojas.adapter.layout\":\"1\"";
        let at = bytes
            .windows(key.len())
            .position(|w| w == key)
            .expect("the layout key");
        let mut b2 = bytes.clone();
        b2[at + key.len() - 2] = b'2';
        std::fs::write(&a, &b2).unwrap();
        let t = d.join("trainer.json");
        let s = std::fs::read_to_string(&t)
            .unwrap()
            .replace(&hex(sha2_256(&bytes)), &hex(sha2_256(&b2)));
        std::fs::write(t, s).unwrap();
    });
    assert!(e.contains("ojas.adapter.layout"), "{e}");

    // The row: it must exist once and agree with the checkpoint.
    for (tag, line, needle) in [
        (
            "seed",
            ft_row("row-1", SEED + 1, &w.base_sha),
            "protocol.seed",
        ),
        (
            "base",
            ft_row("row-1", SEED, &"a".repeat(64)),
            "base_safetensors_sha256",
        ),
        ("missing", ft_row("row-2", SEED, &w.base_sha), "0 rows"),
    ] {
        std::fs::write(&w.ledger, format!("{line}\n")).unwrap();
        let e = w.export(&w.ckpt, &format!("row-{tag}")).expect_err(tag);
        assert!(e.detail.contains(needle), "{tag}: {e}");
    }
    let row = ft_row("row-1", SEED, &w.base_sha);
    std::fs::write(&w.ledger, format!("{row}\n{row}\n")).unwrap();
    let e = w.export(&w.ckpt, "row-twice").expect_err("twice");
    assert!(e.detail.contains("2 rows"), "{e}");
    // And the export never overwrites.
    std::fs::write(&w.ledger, format!("{row}\n")).unwrap();
    let e = w.export(&w.ckpt, "nested").expect_err("exists");
    assert!(e.detail.contains("exists"), "{e}");
}

fn sha2_256(b: &[u8]) -> [u8; 32] {
    let p = std::env::temp_dir().join(format!(
        "int3-sha-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&p, b).unwrap();
    let h = sha256_file(&p).unwrap();
    let _ignored = std::fs::remove_file(&p);
    h
}

/// Registration 1's eval pre-pass scored end to end on the CPU: a synthetic eval export over a
/// tokenizer the tiny tower can embed (the span fixture's word-level tokenizer cut to its first 64
/// ids; a word past them encodes as `[UNK]`), pre-passed at the registered eval window
/// (`qd_metal::window::run_rows`), read by the harness's reader (`read_prepass_rows`: ids from
/// window.jsonl, letters from the answer-ids helper, the four jd families), and every row's D17
/// logits computed through a merged release of the tiny tower.
#[test]
fn an_eval_pre_pass_is_scored_on_the_cpu_with_logits_for_every_row() {
    use qd_metal::letter_rows::read_prepass_rows;
    use qd_metal::window::{RowsInputs, run_rows, scoring_window_file};
    use qd_runtime::window::WindowPath;

    let root = Temp::new("prepass-e2e");
    // The tokenizer: the span fixture's, ids 0..64 kept.
    let span_tok = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../qd-metal/tests/fixtures/span/tiny/snapshot/tokenizer.json");
    let mut tok: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&span_tok).unwrap()).unwrap();
    let vocab = tok["model"]["vocab"].as_object().unwrap().clone();
    let kept: serde_json::Map<String, serde_json::Value> = vocab
        .into_iter()
        .filter(|(_, id)| id.as_u64().unwrap() < 64)
        .collect();
    assert_eq!(kept.len(), 64);
    tok["model"]["vocab"] = serde_json::Value::Object(kept);
    let base = base_snapshot(&root.0);
    let tok_path = base.join("tokenizer.json");
    std::fs::write(&tok_path, serde_json::to_vec(&tok).unwrap()).unwrap();

    // The eval export: three rows over two families, the export's exact keys, no label.
    let export = root.0.join("export");
    std::fs::create_dir_all(&export).unwrap();
    let line = |row_id: &str, family: &str, slot: &str, options: &[&str], ctx: &str| {
        serde_json::json!({
            "k": options.len(), "row_id": row_id, "slot": family, "source": "synthetic", "split": "val",
            "request": {"schema_version": 1, "task": family, "route": "generic",
                "context_b64": qd_runtime::b64::encode(ctx.as_bytes()), "context_len": ctx.len(),
                "question": "Which defect class is this ?",
                "slots": [{"name": slot, "type": "choice", "options": options}]},
        })
        .to_string()
    };
    let body = [
        line(
            "val.jsonl:1:role_fit",
            "career.jd_role_fit",
            "role_fit",
            &["strong", "partial", "weak"],
            "def add ( a , b ): return a + b",
        ),
        line(
            "val.jsonl:2:seniority",
            "career.jd_seniority",
            "seniority",
            &["intern", "junior", "mid", "senior"],
            "total = a + b print ( total )",
        ),
        line(
            "val.jsonl:3:role_fit",
            "career.jd_role_fit",
            "role_fit",
            &["strong", "weak"],
            "result = add ( 2 , 3 )",
        ),
    ]
    .join("\n")
        + "\n";
    std::fs::write(export.join("rows.jsonl"), &body).unwrap();
    let rows_sha = hex(sha256_file(&export.join("rows.jsonl")).unwrap());
    std::fs::write(
        export.join("manifest.json"),
        serde_json::json!({"format": "qd-r1-text-rows.v2", "split": "val",
            "files": [{"name": "rows.jsonl", "sha256": rows_sha}]})
        .to_string(),
    )
    .unwrap();
    let registration = root.0.join("registration.json");
    std::fs::write(
        &registration,
        serde_json::json!({"window": {"train": {"tokens": 128}, "eval": {"tokens": 128}, "serve": {"tokens": 128}}})
            .to_string(),
    )
    .unwrap();
    let prepass = root.0.join("prepass");
    run_rows(&RowsInputs {
        registration: &registration,
        path: WindowPath::Eval,
        tokenizer: &tok_path,
        rows: &export.join("rows.jsonl"),
        out: &prepass,
    })
    .expect("the eval pre-pass");
    let summary_sha = hex(sha256_file(&prepass.join("summary.json")).unwrap());

    // A merged release of the tiny tower (W's synthetic adapter and D17); its tokenizer is ours.
    let tape = Tape::new(&base);
    let hidden = tape.snapshot.config.tape_spec().hidden;
    let out_in: Vec<(usize, usize)> = tape
        .targets
        .iter()
        .map(|t| (t.out_parts.iter().sum(), t.in_features))
        .collect();
    let factors = synthetic_factors(&base, &tape.targets, ALPHA);
    let adapter = root.0.join("adapter.safetensors");
    write_adapter(
        &adapter,
        &factors,
        hidden,
        Some(&synthetic_d17(hidden)),
        &out_in,
    );
    let release = root.0.join("release");
    merge_lora(&MergeRequest {
        base_snapshot: base.clone(),
        base_sha256: hex(sha256_file(&base.join("model.safetensors")).unwrap()),
        adapter: adapter.clone(),
        adapter_sha256: hex(sha256_file(&adapter).unwrap()),
        rank: RANK,
        alpha: ALPHA,
        pins_from: None,
        arm: None,
        out: release.clone(),
    })
    .expect("the merge");

    // The harness's reader, over the release's tokenizer (as the harness reads snapshot/tokenizer.json).
    let window = scoring_window_file(&registration).unwrap();
    let got = read_prepass_rows(
        &prepass,
        &summary_sha,
        &export,
        &release.join("tokenizer.json"),
        &window,
    )
    .expect("the pre-pass reads");
    assert_eq!(got.rows.len(), 3);
    let answer = qd_train::answer_ids::answer_ids_from_tokenizer_json(
        &std::fs::read_to_string(release.join("tokenizer.json")).unwrap(),
    )
    .unwrap();
    let served = qd_metal::weights::open_answer_delta(&release, hidden)
        .unwrap()
        .expect("D17");
    let delta: Vec<f32> = (0..D17_ROWS).flat_map(|r| served.row(r).to_vec()).collect();
    let widest = got.rows.iter().map(|r| r.ids.len()).max().unwrap();
    let mut p = Tape::new(&release).open(&release, widest, ALPHA, None);
    for r in &got.rows {
        assert!(
            r.ids.iter().all(|&id| id < 64),
            "row {}: ids inside the tiny vocabulary",
            r.i
        );
        assert_eq!(r.letters, answer[..r.k].to_vec());
        let logits = d17_logits(&release, answer, &delta, &last_hidden(&mut p, &r.ids));
        assert_eq!(logits.len(), D17_ROWS, "row {}", r.i);
        assert!(
            logits.iter().all(|x| x.is_finite()),
            "row {}: {logits:?}",
            r.i
        );
    }
}

// ---- The span head's host entries as the trainers write them (2026-12-05). ----------------------
//
// `HostSpanHead` registers torch's bare names (qd-train ft_data.rs), so every checkpoint a
// trainer writes holds them in `host.f32`; the hand-named
// `span_head.start` above is the release spelling. Both spellings export; a mixed set is refused.

/// The export's adapter and D17 digests, and the manifest's sha256 with the one field that names
/// a scratch path (`train_row.ledger`) blanked: what must not move when the host-entry rule is
/// widened. Printed so the run before the change and the run after it can be compared.
fn export_fingerprint(s: &qd_export::checkpoint_export::CheckpointExportSummary) -> String {
    let mut m: serde_json::Value =
        serde_json::from_slice(&std::fs::read(s.out.join(EXPORT_MANIFEST_FILE)).unwrap()).unwrap();
    m["train_row"]["ledger"] = serde_json::Value::from("");
    let text = serde_json::to_vec(&m).unwrap();
    let p = s.out.with_extension("manifest-sans-ledger.json");
    std::fs::write(&p, text).unwrap();
    format!(
        "adapter={} d17={} manifest_sans_ledger={} dropped={:?}",
        s.adapter_sha256,
        s.d17_content_sha256,
        hex(sha256_file(&p).unwrap()),
        s.dropped
    )
}

#[test]
fn a_hand_named_prefixed_span_entry_still_exports_as_before() {
    let w = exported_world("ckpt-prefixed");
    let s = w
        .export(&w.ckpt, "export")
        .expect("the prefixed checkpoint's export");
    assert_eq!(s.dropped, vec![SPAN_ENTRY[0].to_string()]);
    // Compared across the runs before and after the host-entry rule moved.
    println!("PREFIXED_EXPORT {}", export_fingerprint(&s));
}

#[test]
fn a_checkpoint_with_the_real_span_head_host_entries_exports_merges_and_verifies() {
    let w = exported_world_with("ckpt-real-head", SpanEntries::RealHead);
    let state = qd_train::trainer::ResumeState::read(&w.ckpt)
        .expect("the trainer's own reader takes its checkpoint");
    let host: Vec<&str> = state.host_entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(
        host,
        ["d17.delta"]
            .into_iter()
            .chain(PARAMETER_NAMES)
            .collect::<Vec<_>>(),
        "the checkpoint holds what HostSpanHead registers"
    );
    let nested = w._root.0.join("ckpt-real-head-nested");
    nest(&w.ckpt, &nested);
    for (ckpt, out, layout) in [
        (w.ckpt.clone(), "export-flat", CheckpointLayout::Flat),
        (nested, "export-nested", CheckpointLayout::Nested),
    ] {
        let s = w
            .export(&ckpt, out)
            .expect("a checkpoint with the real span head's host entries exports");
        assert_eq!(s.layout, layout);
        assert_eq!(
            s.dropped,
            PARAMETER_NAMES.map(String::from).to_vec(),
            "the head's four entries are dropped, by name"
        );
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(s.out.join(EXPORT_MANIFEST_FILE)).unwrap())
                .unwrap();
        assert_eq!(manifest["dropped_host_entries"]["count"], 4);
        let adapter = SafeTensorsFile::open(&s.out.join(EXPORT_ADAPTER_FILE)).unwrap();
        assert!(adapter.tensors().contains_key("d17.delta"));
        for n in PARAMETER_NAMES {
            assert!(!adapter.tensors().contains_key(n), "{n} is not exported");
        }
        let merged = w._root.0.join(format!("{out}-merged"));
        let adapter_path = s.out.join(EXPORT_ADAPTER_FILE);
        merge_lora(&MergeRequest {
            base_snapshot: w.base.clone(),
            base_sha256: w.base_sha.clone(),
            adapter: adapter_path.clone(),
            adapter_sha256: hex(sha256_file(&adapter_path).unwrap()),
            rank: RANK,
            alpha: ALPHA,
            pins_from: Some(PinSource::ExportManifest(ExportManifestRef {
                path: s.out.join(EXPORT_MANIFEST_FILE),
                sha256: s.manifest_sha256.clone(),
            })),
            out: merged.clone(),
            arm: None,
        })
        .expect("the merge through the export manifest");
        verify_merged_release(&merged, None).expect("the merged release verifies");
    }
}

#[test]
fn a_checkpoint_mixing_bare_and_prefixed_span_entries_is_refused_naming_the_entry() {
    let w = exported_world_with("ckpt-mixed-head", SpanEntries::Mixed);
    let e = w
        .export(&w.ckpt, "export")
        .expect_err("a mixed set of span-head entries is refused");
    let text = e.to_string();
    assert!(text.contains("end_proj.weight"), "{text}");
    assert!(!w._root.0.join("export").exists(), "nothing is written");
}

// ---- Lane QB (Lappi v2 R9, 2026-12-05): a twin base is told from its source only by sha256. -----
//
// A TWIN here is the tiny base with one data bit flipped (synthetic: the same header, config and
// dtype map, a different file sha256), standing in for `dequant(Q(W))`. These are the cases the
// identity design lists as characterisation: they pass on c2fac840.

/// A copy of the tiny base whose weights differ in the lowest mantissa bit of one value.
fn twin_base(root: &Path, salt: usize) -> PathBuf {
    let src = base_snapshot(root);
    let to = root.join(format!("twin-{salt}"));
    std::fs::create_dir_all(&to).unwrap();
    std::fs::copy(src.join("config.json"), to.join("config.json")).unwrap();
    let mut bytes = std::fs::read(src.join("model.safetensors")).unwrap();
    let header = usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap())).unwrap();
    bytes[8 + header + 2 * salt] ^= 0x01;
    std::fs::write(to.join("model.safetensors"), bytes).unwrap();
    to
}

struct TwinWorld {
    root: Temp,
    source: PathBuf,
    source_sha: String,
    twin: PathBuf,
    twin_sha: String,
}

fn twin_world(tag: &str) -> TwinWorld {
    let root = Temp::new(tag);
    let source = base_snapshot(&root.0);
    let twin = twin_base(&root.0, 1);
    let source_sha = hex(sha256_file(&source.join("model.safetensors")).unwrap());
    let twin_sha = hex(sha256_file(&twin.join("model.safetensors")).unwrap());
    assert_ne!(source_sha, twin_sha);
    TwinWorld {
        root,
        source,
        source_sha,
        twin,
        twin_sha,
    }
}

impl TwinWorld {
    /// A checkpoint trained over `base` under `<root>/<tag>`, and a ledger whose one row states
    /// `row_base` as the run's base sha256.
    fn checkpoint(&self, tag: &str, base: &Path, row_base: &str) -> (PathBuf, PathBuf) {
        let dir = self.root.0.join(tag);
        std::fs::create_dir_all(&dir).unwrap();
        let ckpt = trained_checkpoint(&dir, base, SpanEntries::RealHead);
        let ledger = dir.join("mac-ojas-qb.jsonl");
        std::fs::write(&ledger, format!("{}\n", ft_row("row-1", SEED, row_base))).unwrap();
        (ckpt, ledger)
    }
}

/// E4 (characterisation): a checkpoint trained over the TWIN, bound to a row that states the
/// SOURCE, is refused by the row check.
#[test]
fn e4_a_checkpoint_whose_base_is_not_its_rows_is_refused() {
    let w = twin_world("qb-e4");
    let (ckpt, ledger) = w.checkpoint("e4", &w.twin, &w.source_sha);
    let e = export_checkpoint(&CheckpointExportRequest {
        checkpoint: ckpt,
        ledger,
        row_id: "row-1".into(),
        // The arm names the file the checkpoint trained over, so only the row disagrees.
        arm: source_arm(&w.root.0.join("e4"), &w.twin_sha),
        out: w.root.0.join("e4-out"),
    })
    .expect_err("the row states another base");
    assert!(
        e.detail.contains(&w.source_sha) && e.detail.contains(&w.twin_sha),
        "{e}"
    );
}

/// Export a checkpoint trained over `base` (its row agreeing), at c2fac840's request shape.
fn export_over(
    w: &TwinWorld,
    tag: &str,
    base: &Path,
    base_sha: &str,
) -> (
    PathBuf,
    qd_export::checkpoint_export::CheckpointExportSummary,
) {
    let (ckpt, ledger) = w.checkpoint(tag, base, base_sha);
    let out = w.root.0.join(format!("{tag}-export"));
    let s = export_checkpoint(&CheckpointExportRequest {
        checkpoint: ckpt,
        ledger,
        row_id: "row-1".into(),
        arm: source_arm(&w.root.0.join(tag), base_sha),
        out: out.clone(),
    })
    .expect("the export");
    (out, s)
}

/// An exported adapter merged into `into` (pinned at `into_sha`) with pins by hand, then with its
/// export manifest: both refused.
fn exported_into_other_base(
    w: &TwinWorld,
    out: &Path,
    s: &qd_export::checkpoint_export::CheckpointExportSummary,
    into: &Path,
    into_sha: &str,
    tag: &str,
) {
    let adapter = out.join(EXPORT_ADAPTER_FILE);
    let by_hand = merge_lora(&MergeRequest {
        base_snapshot: into.to_path_buf(),
        base_sha256: into_sha.to_owned(),
        adapter: adapter.clone(),
        adapter_sha256: s.adapter_sha256.clone(),
        rank: s.rank,
        alpha: s.alpha,
        pins_from: None,
        arm: None,
        out: w.root.0.join(format!("{tag}-hand")),
    })
    .expect_err("an exported adapter with hand pins");
    assert!(
        by_hand.detail.contains("written by qd-export-checkpoint"),
        "{by_hand}"
    );
    let by_manifest = merge_lora(&MergeRequest {
        base_snapshot: into.to_path_buf(),
        base_sha256: into_sha.to_owned(),
        adapter,
        adapter_sha256: s.adapter_sha256.clone(),
        rank: s.rank,
        alpha: s.alpha,
        pins_from: Some(PinSource::ExportManifest(ExportManifestRef {
            path: out.join(EXPORT_MANIFEST_FILE),
            sha256: s.manifest_sha256.clone(),
        })),
        arm: None,
        out: w.root.0.join(format!("{tag}-manifest")),
    })
    .expect_err("the manifest names the other base");
    assert!(
        by_manifest.detail.contains("base sha256") && by_manifest.detail.contains(&s.base_sha256),
        "{by_manifest}"
    );
}

/// M1 + M3 (characterisation): a TWIN-trained export into the SOURCE, by hand pins and by manifest.
#[test]
fn m1_a_twin_trained_export_does_not_merge_into_the_source() {
    let w = twin_world("qb-m1");
    let (out, s) = export_over(&w, "m1", &w.twin, &w.twin_sha);
    assert_eq!(s.base_sha256, w.twin_sha);
    exported_into_other_base(&w, &out, &s, &w.source, &w.source_sha, "m1");
}

/// M2 + M3 (characterisation): a SOURCE-trained export into the TWIN, by hand pins and by manifest.
#[test]
fn m2_a_source_trained_export_does_not_merge_into_the_twin() {
    let w = twin_world("qb-m2");
    let (out, s) = export_over(&w, "m2", &w.source, &w.source_sha);
    exported_into_other_base(&w, &out, &s, &w.twin, &w.twin_sha, "m2");
}

/// M5 (characterisation): a release merged on the TWIN (a header-less adapter by hand pins, the
/// legacy path) is refused by release verification expecting the SOURCE.
#[test]
fn m5_a_release_merged_on_the_twin_fails_verification_against_the_source() {
    let w = twin_world("qb-m5");
    let tape = Tape::new(&w.twin);
    let hidden = tape.snapshot.config.tape_spec().hidden;
    let factors = synthetic_factors(&w.twin, &tape.targets, ALPHA);
    let out_in: Vec<(usize, usize)> = tape
        .targets
        .iter()
        .map(|t| (t.out_parts.iter().sum(), t.in_features))
        .collect();
    let adapter = w.root.0.join("legacy-adapter.safetensors");
    write_adapter(&adapter, &factors, hidden, None, &out_in);
    let adapter_sha = hex(sha256_file(&adapter).unwrap());
    let release = w.root.0.join("m5-release");
    merge_lora(&MergeRequest {
        base_snapshot: w.twin.clone(),
        base_sha256: w.twin_sha.clone(),
        adapter,
        adapter_sha256: adapter_sha.clone(),
        rank: RANK,
        alpha: ALPHA,
        pins_from: None,
        arm: None,
        out: release.clone(),
    })
    .expect("the legacy hand-pinned merge into the twin");
    let expected = qd_export::lora_merge::AdapterPins {
        base_sha256: w.source_sha.clone(),
        adapter_sha256: adapter_sha,
        rank: RANK,
        alpha: ALPHA,
    };
    let e = verify_merged_release(&release, Some(&expected)).expect_err("expected the source");
    assert!(
        e.detail.contains(&w.source_sha) || e.detail.contains(&w.twin_sha),
        "{e}"
    );
}

// ---- Lane QB: the refusals the identity work adds (fail-first against the unchecked inputs). ------

/// A synthetic registration with a source arm and a q8 twin arm. One table names each file once
/// (ruling R9e); M6's second arm over the source file sits in a registration of its own.
fn arms_registration(dir: &Path, source_sha: &str, twin_sha: &str) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join("arms.json");
    let reg = serde_json::json!({
        "format": "lappi-arm-registration.v1",
        "name": "qb-arms-synthetic",
        "status": "synthetic test fixture",
        "arms": {
            "2b.bf16": {"train_base": {"role": "source", "safetensors_sha256": source_sha}, "quant": null},
            "2b.q8.affine-g64": {"train_base": {"role": "twin", "safetensors_sha256": twin_sha},
                                 "quant": {"scheme": "affine", "bits": 8, "group_size": 64}},
        }
    });
    std::fs::write(&path, serde_json::to_vec_pretty(&reg).unwrap()).unwrap();
    path
}

fn arm(reg: &Path, id: &str) -> ArmSelection {
    ArmSelection {
        registration: reg.to_path_buf(),
        arm: id.to_owned(),
    }
}

/// The record a q8 twin run carries (R9a): the twin is `dequant(Q(W))` held dense in bf16, so the
/// storage is `FakeQuantBf16` and there are no bits (ojas-model `qwen35/adapters.rs`: bits are for
/// a resident packed base only, and a fake-quant record with bits is refused on write). ojas
/// writes this record with no storage key, the same bytes as the three-field record before it.
fn q8_record() -> QuantizerRecord {
    QuantizerRecord {
        format: "mlx-affine".into(),
        group_size: "64".into(),
        mlx_version: "0.31.2".into(),
        storage: QuantStorage::FakeQuantBf16,
        bits: None,
    }
}

impl TwinWorld {
    fn reg(&self) -> PathBuf {
        arms_registration(&self.root.0.join("arms"), &self.source_sha, &self.twin_sha)
    }

    fn export_for(
        &self,
        ckpt: PathBuf,
        ledger: PathBuf,
        sel: ArmSelection,
        out: &str,
    ) -> Result<qd_export::checkpoint_export::CheckpointExportSummary, qd_export::Refusal> {
        export_checkpoint(&CheckpointExportRequest {
            checkpoint: ckpt,
            ledger,
            row_id: "row-1".into(),
            arm: sel,
            out: self.root.0.join(out),
        })
    }
}

fn names_both(detail: &str, a: &str, b: &str) {
    assert!(
        detail.contains("train base mismatch"),
        "not the identity refusal: {detail}"
    );
    assert!(
        detail.contains(a) && detail.contains(b),
        "both shas: {detail}"
    );
}

/// E1: a checkpoint trained over the TWIN is not exported for the bf16 arm.
#[test]
fn e1_a_twin_trained_checkpoint_is_not_exported_for_the_bf16_arm() {
    let w = twin_world("qb-e1");
    let (ckpt, ledger) = w.checkpoint("e1", &w.twin, &w.twin_sha);
    let e = w
        .export_for(ckpt, ledger, arm(&w.reg(), "2b.bf16"), "e1-out")
        .expect_err("the bf16 arm trains over the source");
    names_both(&e.detail, &w.source_sha, &w.twin_sha);
    assert!(e.detail.contains("2b.bf16"), "{e}");
    assert!(!w.root.0.join("e1-out").exists(), "nothing is written");
}

/// E2: a checkpoint trained over the SOURCE is not exported for the q8 arm.
#[test]
fn e2_a_source_trained_checkpoint_is_not_exported_for_the_q8_arm() {
    let w = twin_world("qb-e2");
    let (ckpt, ledger) = w.checkpoint("e2", &w.source, &w.source_sha);
    let e = w
        .export_for(ckpt, ledger, arm(&w.reg(), "2b.q8.affine-g64"), "e2-out")
        .expect_err("the q8 arm trains over the twin");
    names_both(&e.detail, &w.twin_sha, &w.source_sha);
}

/// E3: the exported adapter's header carries the base sha256, the arm, the rank and the alpha, and
/// the manifest names the arm and the registration's sha256. The trainer writes the flat layout;
/// the nested one (the pin before the public tree) carries the same identity header.
#[test]
fn e3_the_exported_adapter_header_carries_base_arm_rank_and_alpha() {
    let w = twin_world("qb-e3");
    let reg = w.reg();
    let (ckpt, ledger) = w.checkpoint("e3", &w.source, &w.source_sha);
    let nested = w.root.0.join("e3-nested-ckpt");
    nest(&ckpt, &nested);
    let s = w
        .export_for(ckpt, ledger.clone(), arm(&reg, "2b.bf16"), "e3-out")
        .expect("the export");
    let out = w.root.0.join("e3-out");
    let adapter = SafeTensorsFile::open(&out.join(EXPORT_ADAPTER_FILE)).unwrap();
    let meta = adapter.metadata();
    let got = |k: &str| meta.get(k).map(String::as_str);
    assert_eq!(got("qd_export_base_sha256"), Some(w.source_sha.as_str()));
    assert_eq!(got("qd_export_arm"), Some("2b.bf16"));
    assert_eq!(got("qd_export_lora_rank"), Some(RANK.to_string().as_str()));
    assert_eq!(
        got("qd_export_lora_alpha"),
        Some(ALPHA.to_string().as_str())
    );
    assert_eq!(got("qd_export_checkpoint_layout"), Some("flat"));
    w.export_for(nested, ledger, arm(&reg, "2b.bf16"), "e3-nested-out")
        .expect("the nested export");
    let na =
        SafeTensorsFile::open(&w.root.0.join("e3-nested-out").join(EXPORT_ADAPTER_FILE)).unwrap();
    let nmeta = na.metadata();
    for k in [
        "qd_export_base_sha256",
        "qd_export_arm",
        "qd_export_lora_rank",
        "qd_export_lora_alpha",
    ] {
        assert_eq!(nmeta.get(k), meta.get(k), "{k}");
    }
    assert_eq!(
        nmeta.get("qd_export_checkpoint_layout").map(String::as_str),
        Some("nested")
    );
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(out.join(EXPORT_MANIFEST_FILE)).unwrap()).unwrap();
    assert_eq!(manifest["arm"]["id"], "2b.bf16");
    assert_eq!(
        manifest["arm"]["registration_sha256"].as_str(),
        Some(hex(sha256_file(&reg).unwrap()).as_str())
    );
    assert_eq!(
        manifest["adapter"]["sha256"].as_str(),
        Some(s.adapter_sha256.as_str())
    );
}

/// E5 (a): a checkpoint carrying a quantizer record is not exported for the bf16 arm, even over
/// the file the arm names; the refusal names the arm.
#[test]
fn e5a_a_quant_record_checkpoint_is_not_exported_for_the_bf16_arm() {
    let w = twin_world("qb-e5a");
    let dir = w.root.0.join("e5a");
    std::fs::create_dir_all(&dir).unwrap();
    let ckpt = trained_checkpoint_with(&dir, &w.source, SpanEntries::RealHead, Some(q8_record()));
    let ledger = dir.join("mac-ojas-qb.jsonl");
    std::fs::write(
        &ledger,
        format!("{}\n", ft_row("row-1", SEED, &w.source_sha)),
    )
    .unwrap();
    let e = w
        .export_for(ckpt, ledger, arm(&w.reg(), "2b.bf16"), "e5a-out")
        .expect_err("a quant record on a source arm");
    assert!(
        e.detail.contains("ojas.adapter.quant.* record") && e.detail.contains("2b.bf16"),
        "{e}"
    );
}

/// E5 (b): a twin-trained checkpoint with its record, for the twin arm, is refused at this pin:
/// the export reads only that a quantizer record is present, not its storage and bits.
#[test]
fn e5b_a_twin_arm_export_is_refused_at_this_pin() {
    let w = twin_world("qb-e5b");
    let dir = w.root.0.join("e5b");
    std::fs::create_dir_all(&dir).unwrap();
    let ckpt = trained_checkpoint_with(&dir, &w.twin, SpanEntries::RealHead, Some(q8_record()));
    let ledger = dir.join("mac-ojas-qb.jsonl");
    std::fs::write(&ledger, format!("{}\n", ft_row("row-1", SEED, &w.twin_sha))).unwrap();
    let e = w
        .export_for(ckpt, ledger, arm(&w.reg(), "2b.q8.affine-g64"), "e5b-out")
        .expect_err("not at this pin");
    assert!(e.detail.contains("not available at this ojas pin"), "{e}");
}

/// M4: an adapter with no identity header (the J-track's) merged by hand pins into the TWIN under
/// the twin arm: provenance unknown. Without an arm the legacy path still merges (M5 above).
#[test]
fn m4_a_header_less_adapter_into_a_twin_arm_is_refused() {
    let w = twin_world("qb-m4");
    let tape = Tape::new(&w.twin);
    let hidden = tape.snapshot.config.tape_spec().hidden;
    let factors = synthetic_factors(&w.twin, &tape.targets, ALPHA);
    let out_in: Vec<(usize, usize)> = tape
        .targets
        .iter()
        .map(|t| (t.out_parts.iter().sum(), t.in_features))
        .collect();
    let adapter = w.root.0.join("legacy-adapter.safetensors");
    write_adapter(&adapter, &factors, hidden, None, &out_in);
    let e = merge_lora(&MergeRequest {
        base_snapshot: w.twin.clone(),
        base_sha256: w.twin_sha.clone(),
        adapter: adapter.clone(),
        adapter_sha256: hex(sha256_file(&adapter).unwrap()),
        rank: RANK,
        alpha: ALPHA,
        pins_from: None,
        arm: Some(arm(&w.reg(), "2b.q8.affine-g64")),
        out: w.root.0.join("m4-out"),
    })
    .expect_err("nothing ties a header-less adapter to the twin");
    assert!(e.detail.contains("provenance unknown"), "{e}");
    assert!(!w.root.0.join("m4-out").exists(), "nothing is written");
}

/// A second synthetic registration whose one arm, `2b.bf16.other`, trains over the source file.
fn other_registration(w: &TwinWorld) -> PathBuf {
    let dir = w.root.0.join("arms-other");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("arms.json");
    let reg = serde_json::json!({
        "format": "lappi-arm-registration.v1",
        "name": "qb-arms-synthetic-other",
        "status": "synthetic test fixture",
        "arms": {
            "2b.bf16.other": {"train_base": {"role": "source", "safetensors_sha256": w.source_sha}, "quant": null},
        }
    });
    std::fs::write(&path, serde_json::to_vec_pretty(&reg).unwrap()).unwrap();
    path
}

/// M6: an exported adapter merged by its manifest under another arm (same file, another id, from a
/// second registration): the header's arm is not the merge's.
#[test]
fn m6_an_exported_adapter_merged_under_another_arm_is_refused() {
    let w = twin_world("qb-m6");
    let reg = w.reg();
    let (ckpt, ledger) = w.checkpoint("m6", &w.source, &w.source_sha);
    let s = w
        .export_for(ckpt, ledger, arm(&reg, "2b.bf16"), "m6-export")
        .expect("the export");
    let out = w.root.0.join("m6-export");
    let e = merge_lora(&MergeRequest {
        base_snapshot: w.source.clone(),
        base_sha256: w.source_sha.clone(),
        adapter: out.join(EXPORT_ADAPTER_FILE),
        adapter_sha256: s.adapter_sha256.clone(),
        rank: s.rank,
        alpha: s.alpha,
        pins_from: Some(PinSource::ExportManifest(ExportManifestRef {
            path: out.join(EXPORT_MANIFEST_FILE),
            sha256: s.manifest_sha256.clone(),
        })),
        arm: Some(arm(&other_registration(&w), "2b.bf16.other")),
        out: w.root.0.join("m6-out"),
    })
    .expect_err("the header names 2b.bf16");
    assert!(
        e.detail.contains("2b.bf16.other") && e.detail.contains("qd_export_arm"),
        "{e}"
    );
}
