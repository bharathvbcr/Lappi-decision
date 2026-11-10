"""Write AUDIT/ojas-train-readiness-2026-11-09/parity-preregistered-v2.json from v1 (amendment 1
supersedes it) and the built set's facts (parity_facts.py, read through the torch leg's doors).

usage: make_prereg_v2.py <lappi worktree> <facts.json> <build run line> <span sequences> <census line>
Refuses when any admission check in the facts failed.
"""

import copy
import json
import sys
from pathlib import Path

wt = Path(sys.argv[1])
facts = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
build_run, span_sequences, census = sys.argv[3], int(sys.argv[4]), sys.argv[5]
assert all(facts["admission_checks"].values()), facts["admission_checks"]

AUD = "AUDIT/ojas-train-readiness-2026-11-09"
v1 = json.loads((wt / AUD / "parity-preregistered.json").read_text(encoding="utf-8"))
assert v1["amendments"] and v1["amendments"][0]["n"] == 1, "v2 follows amendment 1"
v2 = copy.deepcopy(v1)
v2.pop("amendments")

v2["name"] = "ojas-vs-torch 0.8B LoRA loss parity on a purpose-built v6 parity shard set (v2: purpose mark)"
v2["written_at"] = "2026-11-10"
v2["written_before"] = (
    "any leg's step 0. Written after the set was built: its values below come from the built set, read "
    "through the torch leg's own doors (open_training_data, then ShardReader with admit_purpose "
    "'parity'). No loss of the ojas leg or of either torch leg exists or has been read."
)
v2["supersedes"] = (
    AUD + "/parity-preregistered.json, by its amendment 1. That file admits no leg; this one restates its "
    "plan with the purpose mark and is the registration every leg of this parity check binds to "
    "(--prereg on the torch legs, qd-prereg-bind before each)."
)
v2["decided_by"] = (
    "Fable's ruling (d), 2026-11-09 (a purpose-built parity shard set whose own manifest is 'ran'), and "
    "Fable's ruling 3, 2026-11-10 (the parity set is not a training mixture, so R1 does not bind it; "
    "mechanism: a header purpose mark), both in " + AUD + "/fable-rulings-2026-11-09.md. The one deviation "
    "from ruling (d) is under data.deviation_from_ruling."
)
v2["purpose"] = {
    "mark": "purpose: parity in both shard headers (vocabulary {'', 'parity'}; '' is a training set and is "
            "what every header before this one carries)",
    "hash": "hash-covered as the last tagged part, only when set, so every earlier shard hash is unchanged "
            "and this set's shard_hash differs from any unmarked set's",
    "doors": "Rust shard_trainable and Python assert_shard_trainable refuse a marked header unless the "
             "caller admits that purpose, and refuse an unmarked header when it does (check "
             "shard_purpose_admitted); require_gate_population refuses any purpose. real_ft_run.py passes "
             "none, so it refuses this set.",
    "r1": "R1 (code.defect_class >= 55.8% of train tokens) bounds the v6 training mixture and is not a data "
          "rule (DataConfig.with_rules(v6=True) carries no defect-share key). The build records "
          "defect_token_share not_run with the purpose as its reason; R2 and every v6 data rule ran. A "
          "training build (no --purpose) still refuses at R1 exactly as before (python/tests/"
          "test_pipeline_purpose_parity.py).",
    "build_opt_in": "real_tokenizer_pipeline.py --purpose parity: one --decisions-pool, every other source "
                    "refused before anything is read; recipe.purpose separates its recipe_hash from any "
                    "train build's",
    "legs_opt_in": "the ojas leg passes qd-train-metal --purpose parity; each torch leg passes "
                   "lora_reference_run.py --purpose parity --prereg " + AUD + "/parity-preregistered-v2.json "
                   "(the driver refuses --purpose with the campaign registration). Each row's recipe "
                   "records the purpose.",
    "implemented_at": "Lappi 84a406e71a1557c64d8a38a17e909317481ff993",
}

data = v2["data"]
data["build"] = {
    "tool": v1["data"]["build"]["tool"] + ", --purpose parity",
    "command": (
        "bash tools/mac_heavy.sh <label> env PYTHONPATH=python HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
        "QD_PREP_BIN=<qd-prep built at the same commit> /Users/bharath/.venvs/ml/bin/python "
        "tools/real_tokenizer_pipeline.py --no-repo-history --rev <HEAD sha> --decisions-pool "
        "/Users/bharath/Code/research/Lappi-decision/build/pools/pool-v6-decisions-v1 --purpose parity "
        "--vocab full --max-seq-len 2048 --span-collapse-policy refuse-gold --memo-limit 0 --out <out> "
        "--ledger <build ledger> --wall-clock-cap-s 14400"
    ),
    "commit": "Lappi 84a406e71a1557c64d8a38a17e909317481ff993, clean; qd-prep built from a git archive of it",
    "run": build_run,
    "census": census,
    "rows": (
        "ledger/ojas-train-readiness-2026-11-09.jsonl rows 49a63f53 (started, code_commit 84a406e7) and "
        "5db22188 (completed, code_commit 84a406e7-dirty). The -dirty is the row's own ledger: the "
        "started row created the file 240 ms earlier and git status named nothing else "
        "(GAP-V5-BUILD-ROW-DIRTY-FROM-UNTRACKED-LEDGER-2026-10-03, fixed at c121d5ca after this build)."
    ),
    "attempts_before": [
        "2026-11-10 12:27:54Z at ecdd4a8a: stopped at stage 3 (census), the tokenizer memo reached its "
        "8,192-entry bound (a refusal, not an eviction); no shards. --memo-limit 0 (encode every call) "
        "was added.",
        "2026-11-10 12:52:04Z at ecdd4a8a: train manifest ran/passed (data_snapshot_hash 23bca908...), then "
        "refused at R1; no shards (amendment 1 of the superseded file). Ruling 3 followed.",
    ],
}
data["train_shard"] = {
    "path": str(Path(facts["train_header"]).parent),
    "header_sha256": facts["train_header_sha256"],
    "shard_hash": facts["shard_hash"],
    "purpose": facts["purpose"],
    "data_snapshot_hash": facts["data_snapshot_hash"],
    "train_manifest_sha256": facts["manifest_sha256"],
    "sequences": facts["sequences"],
    "span_sequences": span_sequences,
    "tokens": facts["total_tokens"],
    "padded_tokens": facts["padded_tokens"],
    "max_width": facts["max_width"],
    "buckets": facts["buckets"],
    "plan": {
        "batch_tokens": facts["batch_tokens"],
        "plan_seed": facts["plan_seed"],
        "batches_in_epoch_0": facts["plan_batches_epoch0"],
        "plan_order_digest": facts["plan_order_digest"],
    },
    "rule": "Filled from the built set (parity_facts.py over the torch leg's doors) before any leg's step 0. "
            "Every leg must report this shard_hash and plan_order_digest.",
}
data["admission"] = dict(v1["data"]["admission"])
data["admission"]["snapshot_reproduces"] = (
    "Ruling 3's condition: the --purpose parity build on identical inputs must reproduce "
    "data_snapshot_hash 23bca9080a24e37c779e152f4027c9a8702b735d8936dd093d853fa9381a94fe (the 12:52Z build's). "
    "Met: the built manifest and header carry it, status ran/passed."
)
data["admission"]["prereg_bind"] = (
    "qd-prereg-bind --prereg " + AUD + "/parity-preregistered-v2.json --shard-dir <set>/train must end "
    "'RESULT: PASS' before each torch leg (tools/lora_reference_run.py --prereg this file --purpose parity). "
    "The ojas leg reads the same set through qd-train-metal's own door with --purpose parity, which "
    "requires the 'ran' manifest."
)
data["admission"]["met_at_writing"] = facts["admission_checks"]

legs = v2["legs"]
legs["ojas"] = legs["ojas"] + "; --purpose parity"
legs["commit"] = (
    "every leg runs at the commit that adds this file or a descendant of it, clean, with "
    "qd-train-metal built from a git archive of that commit (so it carries 97bcf17b, the LoRA "
    "schedule's floor of 0, and c121d5ca, code_commit without the row's own ledger); qd-prereg-bind "
    "checks that the run's HEAD descends from this file's commit."
)
legs["ojas_flags"] = (
    "--optimizer-recipe lora --operands bf16 --seed 0 --lr 2e-4 --min-lr 0 --steps 60 --epochs 1 "
    "--batch-tokens 4096 --span-weight 1.0 --answer-ids-from-tokenizer <snapshot>/tokenizer.json "
    "--purpose parity. --min-lr 0 is required: without it qd-train-metal's schedule floor is lr/10 "
    "(ojas-train schedule.rs LrSchedule::real_ft), while the LoRA recipe's cosine runs to 0 "
    "(python/qd_train/lora.py lora_schedule, min_lr=0.0), which the torch legs use."
)
legs["ojas_preflight"] = (
    "the device pre-flight's calibration is ojas bench/results/2026-10-17-lora-step/rows.jsonl, the two "
    "0.8B-Base tape-lora rows (snapshot dc7cdfe2, checkpointing on, rank 16, 150 adapter sites, rows added by ojas 0f13b37 on a branch from main 881888e"
    "): --preflight-resident-bytes 1567637504 --preflight-points 2048:3941531648,9638:7833255936 "
    "--device-budget-bytes 30064771072 (28 GiB, below memguard's 32 GiB). They were measured with the "
    "full-vocabulary loss and one sequence per step, so they are a refusal bound for this run, not a "
    "measurement of it; the leg's own row records its peak."
)
legs["torch_mps"] = legs["torch_mps"] + "; --purpose parity --prereg this file"
legs["torch_cpu"] = legs["torch_cpu"] + "; --purpose parity --prereg this file"

v2["weaknesses"] = list(v1["weaknesses"]) + [
    f"The span head is unexercised: the set holds {span_sequences} span sequences (decisions rows carry no "
    "gold span). The objective keeps the span term at weight 1.0, but on this set it contributes nothing, so "
    "this check says nothing about the span head's loss or gradients on either leg. The span head is NOT "
    "covered by a pass here." if span_sequences == 0 else
    f"The set holds {span_sequences} span sequences, far fewer than the registered set's.",
    "R1 is not run on this set (ruling 3): its defect share is not the mixture bound's question. No training "
    "claim may cite this set.",
    "Neither leg checks the rule set the shard manifest was built under: the torch leg's check_data_rules "
    "checks the caller's DataConfig, and Rust DataConfig has no rule set "
    "(GAP-TORCH-LEG-CHECK-DATA-RULES-READS-CALLER-CONFIG-NOT-SHARD-MANIFEST-2026-11-10).",
    "The manifest's ran/passed status is outside data_snapshot_hash and no door binds it "
    "(GAP-SNAPSHOT-STATUS-OUTSIDE-HASH-AND-NO-DOOR-BINDS-IT-2026-11-10); this file records the status the "
    "build wrote.",
]
v2["ledger"] = (
    "Every leg writes its row with quick = true to a ledger file of this lane, never to a file this "
    "record cites: the ojas leg to the ledger directory's mac-ojas-parity-0p8b-2026-11-10.jsonl (the Rust "
    "trainer writes only mac-ojas-*.jsonl), each torch leg to the ledger directory's "
    "ojas-train-readiness-parity-legs-2026-11-10.jsonl."
)
v2["amendments_rule"] = v1["amendments_rule"]
v2["amendments"] = []

dest = wt / AUD / "parity-preregistered-v2.json"
assert not dest.exists(), f"{dest} exists; v2 is written once"
dest.write_text(json.dumps(v2, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", dest)
