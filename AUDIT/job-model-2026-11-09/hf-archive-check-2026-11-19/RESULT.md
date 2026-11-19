# HF archive local-copy check, 2026-11-19 (before any deletion)

Dataset `Bharathvbcr/lappi-decision-build-2026` (private), revision 4aa65105080479c17c43a09212790df0a6aa9163, created 2026-11-19 04:25:24+00:00,
last modified 2026-11-19 04:28:04+00:00. Listed with huggingface_hub 1.33.0 (list_repo_tree, recursive, expand) from the Mac.
12889 files, 11639704689 bytes. The repo root maps to `build/` of the main checkout.

Each file was compared to `/Users/bharath/Code/research/Lappi-decision/build/<path>`: size, then sha256 for LFS files
or the git blob sha1 for the rest (scratchpad hf_verify.py).

| Result | Files | Bytes |
|---|---|---|
| Local copy, size and hash match | 5037 | 6089927142 |
| Size mismatch | 0 | |
| Hash mismatch | 0 | |
| **No local copy (HF-only)** | **7852** | 5549777547 |

All 5037 matched files are under `job-model-2026-11-09/` (the whole subtree: 5037 of 5037 files).

HF-only files by top-level directory (full list with sizes and hashes in hf-only-files.tsv):

```
3643.8 MB	40	v6-rebuild-rerun-2026-11-17
872.5 MB	11	ojas-span-extract-2026-11-08
438.2 MB	5	pools
314.7 MB	11	v6-rebuild-ran-2026-11-09
145.8 MB	4528	w2d-scratch-logs
70.4 MB	2302	evidence-2026-10-24
33.0 MB	172	wave9-char
29.2 MB	595	evidence-2026-10-23
0.9 MB	57	(root files)
0.5 MB	66	evidence-2026-10-21
0.4 MB	50	d1-probe-2026-10-18
0.2 MB	3	job-data-v2
0.1 MB	7	armb-probe-2026-10-14
0.0 MB	4	mac-heavy.lock.d.q
0.0 MB	1	mac-heavy.lock.d
```

Among the HF-only files are held-out and validation material: `job-data-v2/heldout/lang-check/{blind,judge-1,key}.jsonl`,
`ojas-span-extract-2026-11-08/val/` and `val-l150/` features, and `pools/pool-v6-decisions-v1/examples.jsonl`.

**Consequence.** The owner's "Delete it" was conditioned (by the lead session's question) on checking contents first.
Deleting the whole repo now would destroy the only copy of 7852 files. Nothing was deleted; the
question goes back to the owner.

## Owner ruling and restore (2026-11-19, ~14:09Z-14:23Z)

The owner chose **"Restore, then delete (Recommended)"** ("Download the 7,852 HF-only files back into build/ (5.5 GB;
67 GB free), verify every hash, then delete the whole HF repo."), recorded in owner-ruling-2026-11-19-next-wave.md.

- Restored with huggingface_hub snapshot_download at revision 4aa65105080479c17c43a09212790df0a6aa9163, allow_patterns = the 7,846 HF-only paths,
  local_dir = build/, after asserting none of them existed locally. Not restored, on purpose: `.gitattributes` (written by
  the HF upload) and the five `mac-heavy.lock.d*` files (a restored lock directory would block every heavy job).
- Re-verified every one of the 12889 archive files against build/ (size, then sha256 / git blob sha1):
  **12882 match.** The other 7: `.gitattributes` and four `mac-heavy.lock.d.q/*` files absent
  (not restored, above); `mac-heavy.lock.d/owner` differs in size (the live lock of the run holding it now);
  `.DS_Store` differs in hash (Finder metadata, rewritten locally). No data file is missing or differs.

## Deleted

`Bharathvbcr/lappi-decision-build-2026` was deleted at about 2026-11-19T14:23:44.518Z with huggingface_hub HfApi.delete_repo, after asserting the
remote head was still 4aa65105080479c17c43a09212790df0a6aa9163 (the revision listed and restored). A follow-up dataset_info call returned
RepositoryNotFoundError. `lappi-decision-data-2026` and `qd-campaign-archive-2026` were not touched and remain uninspected.
