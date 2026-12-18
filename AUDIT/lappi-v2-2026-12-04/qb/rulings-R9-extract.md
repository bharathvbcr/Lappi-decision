> Public extract of the 2026-12-05 R9 rulings (R9, R9a, R9b as amended, R9c, R9e). Withheld: home-directory paths; design detail of code kept outside this repository (its compute path, device-memory figures and lane sequencing), each dropped or replaced by one existence-level line; ruling R9d is not part of this extract. The full record is kept elsewhere.

# Ruling R9: 4-bit and 8-bit training arms (lead, 2026-12-05 16:49Z)

Owner, verbatim, 2026-12-05: "also ask subagents to work on 4 and 8 bit training."

## What R9 is and is not
- Build the path that trains Lappi v2 LoRA over a quantised base, q8 and q4 (MLX affine, group 64, mx.gpu semantics), as ADDITIONAL arms. Registration 1 (bf16 base) stays first, unchanged, and remains the critical path.
- This reverses the 2026-10-17 owner decision item 4 ("NO: q4 is measured in the gate, not built") for BUILDING and for exploratory training. It does not promote anything: the D3 gate still decides promotion and serving. Unsloth's current guidance still says 4-bit QLoRA on Qwen3.5 is not recommended; that goes to the owner, and the forward-only q8/q4 gate runs before any q4 training is paid for.
- Serving route (c): merge into the dequantised twin and serve as bf16. It is exact with respect to training and needs no new serve code. It gives NO smaller served model; a smaller served model needs route (b) (measured later against (c)) or an amendment to ruling D2 (route (a)). Say this wherever the arms are described.
- Nothing trains until the owner's CUDA machine (forge) is free and the lead says so. Synthetic rows only on forge until the owner's forge data line. No real-row quantised matrix on the Mac for now (D-H: not now).

## Decisions (quantiser side)
- D-1 ONE writer, ONE owner: packing (codes, scales, biases) and twin writing (the dequantised dense bf16 file) live in the ojas public tree as a library function plus a small binary. Lappi does not get its own quantiser: its tool is a thin caller that records lineage in Lappi's manifest and ledger (D-I). Proof: per-tensor equality with MLX's output on the tiny fixtures for every wrapped linear, q8 and q4, plus pack -> dequant == twin bit for bit. MLX is the oracle only.
- D-2 a new constructor for resident quantised training; no new field with a silent default, no change to the existing LoRA constructor's behaviour.
- D-3 concerns the compute path of the CUDA trainer kept outside this repository; withheld.
- D-4 q4 is built through every stage. The existing test that refuses q4 resident bits is NOT deleted first: q4 gets an explicit opt-in constructor, the default path keeps refusing q4 with a test, and the old test is replaced only after q4 parity is green (retired explicitly in the commit message).
- D-5 the embedding table stays dense bf16 in every arm.
- D-6 concerns where the quantiser lanes branch; withheld.
- D-7 a 4,096 window on forge is not promised: measure first.

## Decisions (Lappi side)
- D-A route (c) now; (b) measured later; (a) only with a D2 amendment.
- D-B a sibling registration (arms 2b.bf16, 2b.q8.affine-g64, 2b.q4.affine-g64); registration 1 is not amended.
- D-C seeds 6, 7, 8 shared across arms, plus one same-seed rerun per arm for the noise floor.
- D-D the same learning-rate grid {1e-4, 2e-4, 4e-4} for every arm including the bf16 control, same data, same steps, selection on val; each arm reported at its own best; if a best value sits at a grid edge the grid is extended before any claim. BEFORE the matrix is registered: a forge wall-clock estimate for the whole matrix from the recorded step times and the registration's steps, shown with its arithmetic.
- D-E window 2,048 for every arm; any 4,096 quantised arm is separate and exploratory.
- D-F the owner's 2026-10 bars (argmax agreement >= 0.99, mean |delta log p| <= 0.02 nats, >= 500 val prompts, never held-out) bind C2 (the serve-path / quantised-forward comparison) unchanged: no threshold moves. C1 (training precision against bf16 at the same seed) is a new comparison: its delta and floor rule are proposed in the registration draft from the bf16 seed-to-seed and same-seed-rerun floors, and the lead rules on the values before any adapter exists.
- D-J the owner's "val, never held-out" wins over ruling D3's "on held-out" wording for every gate comparison. Flips on a pinned label-free Mac-only set of at least 2,000 rows per slot (same render, same window); labelled metrics on val. Held-out is read ONCE, for the single frozen candidate chosen on val plus the label-free set, at the registered scoring step: not once per arm or per seed (that would be arm selection on held-out).
- D-K twin first: the quality answer for q8 and q4 comes from training over the twin with the existing bf16 trainer; the resident path must then reproduce the twin run (adapter equal at the same seed, or within the same-seed rerun floor, stated which).
- D-I lineage in Lappi's manifest and ledger; an optional ojas adapter key for the source sha only if both sides agree it in the interface file.

## Identity (blocks any twin run or export)
The twin is a dense bf16 file with the same dtype map as the real base, so neither a precision flag nor dtype_map_sha256 separates them. The base CONTENT hash does (it is already in the LoRA train row, the checkpoint metadata and the export manifest; verify each with file:line). Required, with failing-first tests in both directions: the trainer refuses when the loaded base's sha differs from the arm's registered base; the export and the merge refuse when the adapter's recorded base sha differs from the tower they are asked to use (a twin-trained adapter into the real base, and a real-base adapter into a twin); the registration entry names source sha, recipe, packed sha, twin sha.

## Sequencing (summary)
An interface file is agreed between the quantiser and Lappi sides before either writes code. The pack and twin writer comes first; bf16 must be shown untouched (the Lappi integration tip compiles unchanged, and a bf16 run's row and checkpoint are byte-identical before and after). The forward-only q8 and q4 gate (owner's bars, >= 500 val prompts, Mac only) runs once the 2B twins exist, on the lead's go, before q4 training is scheduled. Sequencing of code kept outside this repository is withheld.

## First forge measurement
The real trainer's peak device memory on synthetic rows is unmeasured and is the first forge measurement; q8 is a fallback for fitting, not only an extra arm. The figures behind this are withheld (code kept outside this repository).

# R9a: rulings on the five open choices of the Lappi side (lead, 2026-12-05 16:56Z)

Source: the lane's design notes and the draft registration (lappi-d-qbase.DRAFT.json beside this file). All values below are fixed BEFORE any twin, adapter or quantised forward exists; a later change is an amendment with its reason, never a quiet edit.

1. **C1 values: accepted with two changes.**
   - Flips, per slot: worst seed's flips(q_s, bf16_s) <= 1.0 x F_seed + m(n), where F_seed is the largest flip rate among the three bf16 seed pairs on the label-free set and m(n) = max(0.005, sqrt(F_seed x (1 - F_seed) / n)) for n rows in that slot. At n >= 2,000 and small F_seed this is the proposed +0.005; at smaller n the margin widens by the sampling error it actually has, by a formula fixed now. Under 1,000 rows in a slot the slot's flip comparison is reported UNDERPOWERED and cannot support "indistinguishable".
   - Calibration: the bound |ECE diff| <= 1.0 x ECE floor + 0.02 applies to the POOLED val rows of the four slots (n stated); per-slot ECE on at most 91 rows is reported, never gating (its sampling error is larger than the margin).
   - Kept as proposed: the R_rerun > F_seed / 2 underpowered rule; the macro-F1 clause (lower in all three seed pairs by more than the bf16 three-seed range refutes); "within the bound" reads "indistinguishable at this resolution", never "better", never promotion.
2. **Selection metric: accepted.** Lowest mean (over the four slots) D17 val cross-entropy at the epoch lappi-d-r1's epoch rule picks; macro-F1 is reported beside it and never selects.
3. **Tie rule: accepted, with its yardstick named.** 2e-4 is kept unless another value's val loss is lower by more than the bf16 three-seed range of that metric at 2e-4. That range is READ from registration 1's three bf16 runs as a reference number (r1 runs first; its rows are not pooled into this file). The same yardstick applies to every arm. Edge rule as proposed (extend by one point, 5e-5 or 8e-4, before any claim).
4. **One-epoch grid: NO.** A one-epoch optimum does not transfer to a three-epoch schedule with cosine decay, and the claim is about the three-epoch run. The grid runs at the full schedule. Two things reduce cost and delay without weakening the comparison:
   - bf16 R_rerun may be taken from registration 1's seed-6 run against this file's 2b.bf16 2e-4 seed-6 run WHEN the two rows' config, shard and base hashes are identical (it is a comparison of two runs, not pooling); then the separate bf16 rerun is not run. 17 full runs instead of 18.
   - Order: the three 2e-4 seed-6 runs first (bf16, q8 twin, then q4 twin only after the forward-only gate), so a first reading exists after about three runs; any statement from that stage is labelled "shared default rate, one seed, not each arm's best" and is not a C1 verdict.
   - The matrix's forge time (about 6.7 to 8.0 days by the lane's arithmetic at the time, every input unmeasured for this trainer) is the owner's machine time: it goes to the owner as a number before the registration is put in force. Registration 1 (about 27 to 32 h for three seeds) is not affected.
5. **Label-free set short of 2,000 per slot:** rule 1's m(n) and the 1,000-row floor decide; no other fallback, and no row from val, test or held-out ever fills the gap. A count-only pass (train partition only, counts per slot after the exclusions, no row text in any output) runs as soon as it can be done without a build.

Also ruled: the Lappi side's condition on the quantiser interface (packed file, twin and manifest byte-identical when re-made from the same source, settings and quantiser id; a "make twice, compare bytes" test) BINDS the quantiser side. Twin runs carry a fake-quant quantizer record; the bf16 control carries none; no new ojas adapter key.

# R9b as amended (lead, 2026-12-05 18:50Z)
- Items 1 and 2 (exclusion by persisted cluster ids; one posting per cluster) are WITHDRAWN by R9c below.
- Tests that pass on unmodified code are labelled characterisation, never fail-first.
- Build-lock priority: registration 1's path goes before any quant lane hold.
- Identity (expected-base-sha check; adapter-header keys base sha, arm id, rank, whole-number alpha) has ONE owner in Lappi, written first as an interface file (public extract: IDENTITY-interface.md beside this file); the CUDA trainer kept outside this repository calls it and writes no copy.
- A correction to a device-memory figure of the code kept outside this repository; withheld.

# R9c (lead, 2026-12-05 18:53Z)
- The persisted clusters file holds 0 train lines by construction (job_pairs.rs skips train); a train cluster id would need the frozen closure re-run, which reads the held-out door's labels. REFUSED. R9b items 1 and 2 are withdrawn.
- Label-free set rule: exclusion by exact posting key against every trained row in any slot, one row per posting, n = postings per slot (2,249 counted). Recorded in the registration as the weaker rule: near-duplicates of trained postings can remain; near-duplicates inside the set make true n smaller than the row count, which tightens m(n) against the quantised arm.

# R9e (lead, 2026-12-05 22:05Z): the pool key
- A row's pool key is (recipe digest, base_safetensors_sha256, operands): fields the row already records. No row format change (T5 byte identity kept).
- Registration name and arm id are DERIVED by resolving the row against a registration's arms table: the one arm whose train_base sha256 equals the row's base sha (and whose recipe admits the row's digest). Zero or several matches: the row is not pooled.
- The arms table must refuse two arms with the same train_base sha256; a PENDING sha matches nothing. The owner module is checked for that refusal and it is added with a failing-first test if absent.
- The export manifest's arm object and the adapter header keys stay as built: a second, independent record, not the pool key.
- R9c note closed: a train-only clustering entry point that reads the fingerprint seed is the held-out door; not built. The weaker rule stands as registered.
