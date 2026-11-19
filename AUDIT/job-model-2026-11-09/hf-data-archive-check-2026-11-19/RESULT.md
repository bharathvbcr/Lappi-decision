# HF data archive inspection, 2026-11-19 (inspect only; nothing deleted)

Owner ruling "Inspect only" (owner-ruling-2026-11-19-after-attribution.md). Dataset `Bharathvbcr/lappi-decision-data-2026` (private),
revision 58d31001986452e13cda4c63910bd1d53de82bcc, created 2026-11-19 04:28:15+00:00. 127 files, 2328786382 bytes. Repo root maps to
`data/` of the main checkout (per data/ARCHIVED_TO_HF.md). Each file compared to data/<path> by size, then sha256 (LFS) or git blob sha1.

| Result | Files |
|---|---|
| Local copy, size and hash match | 48 |
| Size or hash mismatch | 0 |
| **No local copy (HF-only)** | **79** (2327951812 bytes) |

HF-only by directory:

```
648.5 MB	1	pool/own-swift-corpus-v2
396.5 MB	54	pool/.build-b
217.0 MB	5	pool
189.3 MB	1	pool/commitpackft-corpus-v2
184.3 MB	1	pool/commitpackft-corpus
182.8 MB	1	pool/commitpackft-corpus-v3
170.3 MB	4	pool/commitpackft
162.8 MB	1	pool/commitpackft-mutated
52.2 MB	1	pool/own-swift-composed-v2-prefixed
42.0 MB	2	checkpoints/span-head-init
35.3 MB	1	pool/single-file-mutants-v1-prefixed
32.6 MB	1	pool/commitpackft-composed-ts-v1-prefixed
7.7 MB	1	pool/commitpackft-ts-v3
6.7 MB	2	pool/defect-noul-v1
0.0 MB	1	(root)
0.0 MB	1	pool/commitpackft-composed-ts-v1-planbase
0.0 MB	1	pool/own-swift-composed-v2-planbase
```

HF-only files whose path names held-out or validation data (4):

```
pool/.build-b/probe/data/heldout/heldout.json
pool/.build-b/probe/data/pool/val.json
pool/.build-b/shards/swift-composed/data/heldout/heldout.json
pool/.build-b/shards/swift-composed/data/pool/val.json
```

So held-out and val material sits only on HF, off the Mac. That is the class of copy ruling 12 says never leaves the Mac.
The dataset is untouched; deleting it, or restoring and then deleting it, is the owner's call. Full list: hf-only-files.tsv.

## Owner ruling "Restore, then delete" (~20:10Z) and outcome

- Restored the 78 HF-only files (all but the HF upload's .gitattributes) into data/ from revision 58d31001986452e13cda4c63910bd1d53de82bcc with
  huggingface_hub snapshot_download (asserting none existed locally). data/pool/** and data/checkpoints/ are gitignored.
- Re-verified all 127 archive files against data/: **126 match** by size and sha256 / git blob sha1; the one absent is
  .gitattributes (written by the upload). No size or hash mismatch.
- Deleted `Bharathvbcr/lappi-decision-data-2026` at about 2026-11-19T20:12Z after asserting its head was still 58d31001986452e13cda4c63910bd1d53de82bcc:
  GONE RepositoryNotFoundError.
- `qd-campaign-archive-2026` was not touched and remains uninspected.
