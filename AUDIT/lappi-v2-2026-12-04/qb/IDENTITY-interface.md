> Public extract of the lane QB identity interface (2026-12-05). Withheld: home-directory paths; design detail of code kept outside this repository (the CUDA trainer's tree and branch), each replaced by one existence-level line. The full record is kept elsewhere.

# Identity interface: base identity, arm binding, adapter header (lane QB, 2026-12-05)

Written before the code (ruling R9b, identity has ONE owner) and kept equal to the code on branch
lappi-v2/qbase-identity. Rulings: rulings-R9-extract.md beside this file. If the code changes a signature below,
this file changes in the same commit.

## Owner

- **Owner module: `qd_export::identity`** (crates/qd-export/src/identity.rs).
- **Re-exported unchanged as `qd_train::identity`** (`pub use qd_export::identity;` in qd-train's lib.rs).
  Trainers call it by that name.
- Why qd-export and not qd-train (read from the Cargo.toml files):
  - qd-train depends on qd-export (crates/qd-train/Cargo.toml).
  - qd-export cannot depend on qd-train, because that would be a cycle, and the merge and export live in qd-export.
  - A CUDA trainer kept outside this repository depends on qd-train, not on qd-export, so it calls
    `qd_train::identity` and writes no copy.
  - qd-train-metal depends on both.

## The arm registration (input to trainer, export, merge)

The registration is JSON. Every field below is required unless marked otherwise.

```json
{ "format": "lappi-arm-registration.v1", "name": "...", "status": "...",
  "arms": { "<arm id>": { "train_base": { "role": "source" | "twin" | "resident",
                                          "safetensors_sha256": "<64 lowercase hex>" },
                          "quant": null | { "scheme": "affine", "bits": 4 | 8, "group_size": 64 } } } }
```

Route (c) merges into the file the arm trained on, so ONE sha per arm is both the train base and the merge base:
the source for 2b.bf16, the twin for 2b.q8/q4 twin runs. A resident arm trains over the packed file. It has no
merge base at this pin, so its merge is refused (see the merge section). The draft table for the quantised
registration is lappi-d-qbase-arms.DRAFT.json beside this file; it is refused while it is a draft.

## Types and functions (Rust, `qd_export::identity`)

```rust
pub const ARM_REGISTRATION_FORMAT: &str = "lappi-arm-registration.v1";
pub const MAX_REGISTRATION_BYTES: u64 = 1 << 20;

pub enum TrainBaseRole { Source, Twin, Resident }          // as_str(): "source" | "twin" | "resident"
pub struct ArmQuant { pub scheme: String, pub bits: u8, pub group_size: u32 }
pub struct Arm { pub id: String, pub role: TrainBaseRole, pub base_sha256: String, pub quant: Option<ArmQuant> }
pub struct ArmRegistration { pub path: PathBuf, pub sha256: String /* of the file */, pub name: String,
                             pub arms: BTreeMap<String, Arm> }

impl ArmRegistration {
    pub fn read(path: &Path) -> Result<Self, IdentityError>;
    pub fn arm(&self, id: &str) -> Result<&Arm, IdentityError>;
}

/// What the calling trainer can train. qd-train-metal passes both false: at ojas 8850840 it opens every base with no
/// quantizer record and has no resident provider.
pub struct TrainerCaps { pub quantizer_record: bool /* FakeQuantBf16 record (R9a) */, pub resident: bool }

/// Both together, as the binaries take them (--registration FILE --arm ID).
pub struct ArmSelection { pub registration: PathBuf, pub arm: String }
impl ArmSelection { pub fn resolve(&self) -> Result<(ArmRegistration, Arm), IdentityError>; }

/// Trainer, step 1: the base file's sha256 (hashed by the caller from the file bytes, never from a cache name)
/// is the arm's.
pub fn require_train_base(arm: &Arm, base_file_sha256: &str) -> Result<(), IdentityError>;
/// Trainer, step 2: this trainer can produce what the arm's role needs.
pub fn require_trainable(arm: &Arm, caps: TrainerCaps) -> Result<(), IdentityError>;

/// Export: the checkpoint's ojas.adapter.base_sha256 is the arm's, and its quantizer record fits the arm's role.
pub fn require_export_arm(arm: &Arm, ckpt_base_sha256: &str, ckpt_has_quant_record: bool) -> Result<(), IdentityError>;

/// The exported adapter's header identity: written by qd-export-checkpoint, read by qd-merge-lora.
pub const META_BASE: &str  = "qd_export_base_sha256";   // 64 lowercase hex = checkpoint base = arm base
pub const META_ARM: &str   = "qd_export_arm";           // arm id
pub const META_RANK: &str  = "qd_export_lora_rank";     // decimal, 1..=256
pub const META_ALPHA: &str = "qd_export_lora_alpha";    // whole decimal, 1..=65536
pub struct AdapterIdentity { pub base_sha256: String, pub arm: String, pub rank: usize, pub alpha: u32 }
impl AdapterIdentity {
    pub fn to_metadata(&self) -> BTreeMap<String, String>;
    /// None: none of the four keys (a legacy or J-track adapter). Some: all four, each valid. Otherwise refused.
    pub fn from_metadata(meta: &BTreeMap<String, String>) -> Result<Option<Self>, IdentityError>;
}

/// Merge: the adapter's header identity against the base file being merged into, the pins, and (optionally)
/// an arm.
pub fn require_merge_identity(header: Option<&AdapterIdentity>, base_file_sha256: &str,
                              rank: usize, alpha: u32, arm: Option<&Arm>) -> Result<(), IdentityError>;

pub enum IdentityError {   // Display names the arm, both shas, and the file where one exists
    Read { path, msg }, Format { path, msg }, Draft { path, why }, BadArm { arm, field, msg },
    UnknownArm { id, known }, TrainBaseMismatch { arm, expected, got },
    NotAvailableAtPin { arm, role, what }, QuantRecordOnSourceArm { arm },
    HeaderPartial { missing }, HeaderBad { key, msg }, HeaderBaseMismatch { header, base },
    HeaderPinMismatch { what, header, pinned }, HeaderArmMismatch { header, arm }, ProvenanceUnknown { arm },
}
```

## What each one refuses, in order

1. **`ArmRegistration::read`** refuses, in this order:
   - unreadable, or over 1 MiB: Read;
   - not JSON, or format not v1: Format;
   - a draft: Draft. A file is a draft when the file name contains ".DRAFT.", `status` contains "DRAFT", or
     `"draft": true`;
   - an empty arms table: Format;
   - per arm: role not one of the three; base sha not 64 lowercase hex (so "PENDING" is refused); source with
     quant not null; twin or resident with quant null; quant not affine / bits 4|8 / group_size 64. Each is BadArm.
   - two arms with the same train_base sha256: BadArm naming both arm ids (ruling R9e; checked after every
     arm parses, so a PENDING sha is refused as BadArm first and never takes part in the comparison).
2. **`arm(id)`** refuses an id not in the table (UnknownArm, listing the known ids).
3. **Trainer.** It calls these AFTER hashing the base file and BEFORE any device opens:
   - `require_train_base` refuses a base file sha that differs from the arm's (TrainBaseMismatch).
   - Then `require_trainable`:
     - twin without `caps.quantizer_record`: NotAvailableAtPin;
     - resident without `caps.resident`: NotAvailableAtPin;
     - source: always passes.
   - The identity check comes first, so a wrong file is reported as a wrong file, not as "not at this pin".
4. **Export** (`require_export_arm`), after the checkpoint is read and before anything is written:
   - checkpoint base differs from the arm's: TrainBaseMismatch;
   - source arm with a quant record: QuantRecordOnSourceArm;
   - twin or resident arm: NotAvailableAtPin. At ojas 8850840 the record can state FakeQuantBf16 or ResidentPacked,
     but this export reads only whether a record is present, not its storage and bits, so it stays refused.
5. **Merge** (`require_merge_identity`), after the adapter and base shas are checked and before any weight is read:
   - With a header:
     - header base differs from the base file: HeaderBaseMismatch;
     - header rank or alpha differs from the pins: HeaderPinMismatch;
     - with an arm: base file differs from the arm's base (TrainBaseMismatch), and header arm differs from the
       arm id (HeaderArmMismatch).
   - With no header and an arm whose role is not source: ProvenanceUnknown.
   - With no header and no arm: passes. This is today's legacy path for J-track torch adapters, whose train-row
     pins tie the base. Left open and named: a hand-pinned merge of a header-less adapter with no registration
     has no adapter-to-base tie.
   - A resident arm at the merge: NotAvailableAtPin, because route (c) for resident runs merges into the twin,
     which is a pin-stage decision.

## Callers that must call it

- **qd-train-metal run()**, in this order:
  - `ArmRegistration::read(--registration)`, then `arm(--arm)`;
  - hash the base file once on the host: `provider::hashed_base(snapshot) -> HashedBase { path, id: BaseIdentity }`;
  - `require_train_base`, then `require_trainable(provider::TRAINER_CAPS)` (`{ quantizer_record: false, resident: false }`);
  - `provider::open_lora` / `open_full` take the `HashedBase` and do not hash again.
  - Both LoRA and full fine-tune do this.
- **The CUDA trainer kept outside this repository**: the same sequence. Its caps are what its ojas tree can write.
- **qd-export-checkpoint**: `--registration` and `--arm` are required. It calls `require_export_arm` and writes
  `AdapterIdentity::to_metadata()` beside `qd_export_checkpoint_layout`, for EVERY arm, bf16 included.
  The manifest gains `"arm": {"id", "train_base_role", "registration" (its name), "registration_sha256", "checked"}`;
  `CheckpointExportSummary.arm` and `ExportPins.arm: Option<String>` (read from `/arm/id`; absent in a manifest
  written before exports named an arm; a non-string is refused).
- **qd-merge-lora**:
  - always calls `AdapterIdentity::from_metadata` and `require_merge_identity`;
  - `--registration` and `--arm` are optional and come together;
  - with `--export-manifest`, the manifest's arm id must equal the header's; one present without the other is
    refused too (`check_export_pins`).

## Rows and bytes

- **A bf16 row: unchanged.** The train row, `checkpoint_recipe()`, `recipe_extra()`, recipe_hash and the ojas
  checkpoint are unchanged. The registration and arm are inputs, not recorded keys.
- **A bf16 export: CHANGED, deliberately.**
  - adapter.safetensors gains the four header keys, so its sha differs from a pre-change export of the same
    checkpoint.
  - export-manifest.json gains `arm`.
  - A tower merged from it carries a different `lora_merge_adapter_sha256` and model sha.
  - No registration-1 export existed before this change to break.

## The pool key (ruling R9e)

- A ROW's pool key is (recipe digest, base_safetensors_sha256, operands): fields the row already records. No row
  format change; T5's bf16 byte identity stays.
- Registration name and arm id are derived, not recorded: the row resolves to the one arm of a registration whose
  train_base sha256 equals the row's base sha (and whose recipe admits the row's digest). Zero or several matches:
  not pooled. `ArmRegistration::read` refusing a duplicate sha is what makes "several" impossible inside one table.
- The export manifest's `arm` object and the four adapter header keys are a second, independent record, not the
  pool key.
- Not built yet: the row-to-arm resolver itself, and a recipe digest in the arms table. The registration v1 table
  carries no recipe digest, so "whose recipe admits the row's digest" is a rule for the resolver to come.
