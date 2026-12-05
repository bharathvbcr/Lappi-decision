> Public extract of the 2026-12-04 record. Withheld: private CUDA-backend design detail (a library lift at file:line, backend type names, and lane rows A and N's detail), each replaced by one existence-level line; no home-directory path occurs in the record. The full record is kept outside the repository.

<!-- Fable (claude-fable-5-2) ruling, delegated by the owner ("Choose the best decisions"), 2026-12-04. Owner's binding words: "Lappi V2 should be a decision model like jev; work on all that's required. Choose the best decisions. Except forge block work on all, as I have windows test being done. I want all the data and code fixed first." / "jev is decission model, like text classification" / "decission is what I need for job matching, relavance matching and skills picker, and application filling feild selections and inputs." -->

# Fable ruling, 2026-12-04: Lappi v2 as a decision model

Read-only; nothing was edited, built or run. Labels: [V] read this session, [I] inferred, [U] unverified.

Owner's words that bind this ruling: "jev is decission model, like text classification" and "decission is what I need for job matching, relavance matching and skills picker, and application filling feild selections and inputs."

## D1. Scope
**Lappi v2 is Lappi-D only: text plus question plus caller options in, a label distribution with a reserved abstain row out. Lappi-G is deferred and draft Phase 4 is void.** The trained-families contract stays: an untrained task is refused, and held-out families must go to `noul` (rule 2 gate; conformal coverage does not transfer to untrained questions). One LoRA across families, each admitted by its own registration.

| Family | Data | Labels | First registration |
|---|---|---|---|
| Job matching: four `career.jd_*` slots | Vani ledger agreed rows plus synth (`qd-prep`) | two-teacher agreement trains; owner labels gate through `Verdict()` | **Yes** (path B) |
| `would_apply` | 32 owner labels | owner only | No: too few to train, stays in Vani's ranker |
| Relevance: `career.kb_match` (exists, `Vani/internal/decide/kbmatch/kbmatch.go:53` [V]) | postings plus KB digest | teacher readings; owner labels gate | No: registration 2, Mac-only (rows embed the KB digest, v2 plan §6 gate 3) |
| Posting-to-bullet relevance | `kbsync.Eligible` bullets only | synth plus teacher | Later; new family |
| Skills picker | no selection step found in Vani/rkb (default rg only, no `-uu`) [U] | to be defined, per-skill choice | Later, after the inventory lane |
| Field selections | field label plus its own options (16 max) | synthetic personas plus teacher; owner accept/correct events held out | No: registration 2 (ruling 15 needs its own gate) |
| Field inputs | candidate values retrieved from the answer bank, plus abstain | same | No: registration 2 |

- **Field inputs stay classification.** I uphold the orchestrator's reading: pick among retrieved candidates or abstain, never generate. Essays stay on the draft path.
- **Field selections cross two existing rules.** `fieldtriage.go` says options never go to a decision model, and autofill allows 200 options against decide's 16 [V]. Registration 2 must retire or scope both explicitly.
- **What would change this:** the owner asking for arbitrary untrained questions. That needs a new registration with a task-holdout generalisation gate.

## D2. Serving
**Both surfaces, one implementation; the qd socket is canonical.**
- Vani keeps `decide/lappi` (conformal set, `noul`, release identity).
- A Jev-compatible HTTP adapter goes in `qd-runtime`: std `TcpListener`, 127.0.0.1 only, no new dependency, delegating to the same service.
- The adapter speaks the default dialect, which is `{model, questions, state}`. `input` is the Gemini dialect only (`jev.go:139-146` [V]), so the brief's wire is wrong.
- The task rides in `state`, and `Config.Name` must not be "jev" or readings are filed as Jev's (`jev.go:122-127` [V]).
- The adapter computes probabilities internally. Adding them to the socket is a cross-app schema bump and is not done now.
- How the jev client reads an abstain is unread [U]; the inventory lane owes it.
- **Mac forward pass: `qd-metal` over a merged bf16 tower plus D17, merged offline in `qd-export`.** No runtime LoRA compose. `qd-metal`'s only LoRA-named code is the D17 delta (`rg -uu` [V]), and no merge code exists in `crates/` [V].

## D3. Precision
- **Train bf16 base with f32 LoRA.** It fits, and it is the control any quantised arm needs.
- **"Low quant, fit 8 GB, trade accuracy for speed" lands on serving.** A q8 or q4 merged tower on the Mac goes through the D3 flip-rate and ECE gate against bf16 on held-out.
- **The D3 gate tool is absent** (`GAP-LORA2B-QUANT-GATE-TOOL-MISSING`), so it is a lane.
- **Quantisation buys footprint, not speed.** Speed comes from the window cap, one prefill, and the 0.8B arm.
- **A q4 arm must show:** flips and ECE inside the registered bound, read against a 3-seed noise floor, with measured peak and latency rows.
- **Training over a quantised base stays exploratory** ("no QLoRA" stands for registration 1). Its one use is a 4,096 window on forge.

## D4. Objective and stack
- **No port.** `LetterSpanObjective` already implements ojas-train's `Objective` (`qd-train/src/objective.rs:218`) and `qd-train-metal/src/run.rs:479-491` drives it [V].
- **Route:** a CUDA trainer `qd-train-cuda` mirroring `qd-train-metal`, over the private CUDA backend (backend type names withheld).
- **ojas owes:** a library-level training entry point in the private CUDA repository (design detail withheld).
- **Readout for registration 1:** choice-only D17, 17 rows including `noul`. quick2 had no D17 and no `noul` row (j5 prereg `:26` [V]), and a decision model needs abstain. No span.
- **Base:** Qwen3.5-2B-Base, with 0.8B-Base as the latency arm in the same registration.
- **Window:** 2,048 on forge, applied identically in train, eval and serve.
  - The longest quick2 row is 3,984 tokens (prereg `:35` [V]).
  - If truncation touches more than a small share of rows (the registration fixes the number from the histogram lane), registration 1 waits for a 4,096 path.
- **`loss_weight` is missing from the trainer.** `rg -uu` finds it only in `qd-prep/src/job_pool.rs` [V].

## D5. Data
- **Built in Rust (`qd-prep`); Python as oracle only.**
- **Splits:** the frozen 2026-11-09 time/employer/MinHash split, behind the posting door and the redactor.
- **Forge:** the ruling-12 amendment is bound to the Colab exception id [V]. Redacted train rows on forge need the owner's explicit line with a security statement; I cannot grant it.
  - Default until then: door entry written "named, not in force", synthetic smoke only.
  - Held-out, val, owner labels and signatures never leave the Mac.
- **Form rows train on synthetic personas only.** The owner's bank and KB are retrieval-only at inference, on the Mac.
- **KB-digest rows are Mac-only.**
- **RAG lives in Vani (Go):** retrieval over the answer bank and Eligible bullets with EmbeddingGemma. It ships without Lappi; Lappi is only the selector over retrieved candidates.

## D6. Registration and promotion
- **Forge runs may promote, under a new registration.** Promotion is decided by Mac scoring and `Verdict()` on owner labels, not by the trainer's device.
- **The registration names as design, not departures:** the forge card, the bf16 GEMM engine, the window.
- **Conditions:** 3 seeds on the full schedule; the bf16-2B versus transformers oracle row recorded first; a serve-parity row (forge adapter, merged, scored on `qd-metal`, against the CUDA scorer).
- **Committed alone before any run:** families, readout, window, base and rows shas, split, baselines (arm d, d1-ultra), seeds, caps, device, noise floor. Also ledger chain verification (J-TRACK-LEDGERS) and d1 eval amendment 2.

## D8. What the draft gets wrong
1. G2 and Phase 3.3: the objective exists in Lappi. Porting it into ojas inverts the dependency.
2. G4: Lappi has its own shard readers (`shards.rs`, `ft_data.rs`); tokenising belongs to the Lappi shard builder [I].
3. G8: 9,638 is the v1 width. The job plan estimates about 3k tokens at p99, so 4K covers it.
4. Phase 4 (personal adapter, Lappi-G) is void.
5. Phase 2a: next-token runs on TinyStories tell nothing about a decision model. Keep one as a smoke.
6. Phase 3.1 leaves "LoRA or merged tower" open; it is merged. The 11-28 "LoRA compose code" was D17 compose.
7. The 4B option is out: no weights, and it works against the 8 GB serve target.
8. Phase 1 has retrieved chunks reaching cloud models. Selection should be local.

## D7. Lanes
Rust lanes edit in parallel but verify serially under `mac_heavy`. Each lane uses its own worktree and target dir. ojas main has 3 live Claude sessions [V], so the ojas lane runs ListAgents first.

**Wave 1 (six lanes, no shared files)**

| Lane | Repo, scope | Acceptance | Deps | Tier |
|---|---|---|---|---|
| A | the private CUDA repository: a library-level training entry point (detail withheld) | its tests green on the Mac without a device; device run reported not run | none | Opus |
| B | Lappi `qd-export`, `qd-metal`: offline LoRA merge and load | merged tower versus LoRA-composed Metal forward on quick2 epoch-3, max rel-L2 1e-3 or better on val rows; latency ledger row | none | Opus |
| C | Lappi `qd-train` shards and trainer: `loss_weight` from pool to shard to trainer; `noul` rows | a 0.5 row gives half the gradient; fails pre-fix | none | Sonnet |
| D | Vani: field selection and input questions, bank candidate retrieval, accept/correct event log | choices are indexes into the field's own options; over 16 options is not asked; no bank value in any log | none | Sonnet |
| E | Lappi `qd-prep/src/synth_career.rs`: synthetic-persona form rows, skills and bullet tables | exact labels by construction; redactor refuses a seeded PII row | none | Sonnet |
| F | Read-only inventories: row token-width histogram, ledger chain state, skills step (`-uu`), jev abstain parse, kb_match reading counts | one HANDOFF file with commands and counts | none | Haiku |

**Wave 2**

| Lane | Scope | Acceptance | Deps | Tier |
|---|---|---|---|---|
| G | Lappi `qd-train-cuda` crate | builds and mock-provider tests pass on the Mac; device run not run | A, C | Opus |
| H | `qd-runtime` Jev HTTP adapter | Vani's jev client round-trips against it; a non-loopback bind is refused | none | Sonnet |
| I | D3 quant gate tool (flips, ECE, q8/q4 versus bf16) | fails on a seeded flip fixture | B | Opus |
| J | Registration 1 plus forge door entry "not in force" | committed alone; cross-binding refusals tested | F | Opus |
| K | Vani: `decide.shadow: lappi`, per-slot identity pin | config test; shadow readings recorded | B | Sonnet |

**Forge-blocked**

| Lane | Scope | Deps | Tier |
|---|---|---|---|
| L | forge inventory, transport, forge-sched allowlist | forge back on Ubuntu | Haiku |
| M | `qd-train-cuda` smoke and parity on forge | G, L | Opus |
| N | quantised-base support in the private CUDA repository (detail withheld) | L | Opus |
| O | three seeds, then merge and score on the Mac | J, M, owner's forge line | Haiku runs, Opus reviews |

## Gaps
- DevMap on Lappi answered a phrase search with `Unavailable` and `walk_incomplete`. Vani and ojas were read with rg and direct reads plus one DevMap search. Nothing here is graph-confirmed.
- Waylode: facets came back `ok`, but `app_unserved: "no GitPulse is answering"`.
- ListAgents was not run.