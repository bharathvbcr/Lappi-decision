# H1 Haiku census: dry run (2026-11-12T18:34:52Z)

The run follows Fable ruling 2026-11-12c, step B2: a Haiku census over postings d1-ultra read, before the successor
freeze. The values are stored and not read.

The command ran in the lead's session. It spends nothing and needs no key:
`/Users/bharath/Code/apps/Vani/build/vani teacher --model claude-haiku-5-5 --dry-run --json`
(Vani binary built 2026-11-11 23:03).

| Field | Value |
| --- | --- |
| task / first / model / provider | jd_triage / d1-ultra / claude-haiku-5-5 / anthropic |
| candidates (d1-read) | 44,931 (left out: 0 with no text, 250 copied readings) |
| already stored for this model, fixture and prompt | 20,366 |
| to ask | 24,565 |
| input tokens per posting | mean 1,923, min 615, max 15,603; total 47,260,160 |
| price source | Anthropic's published rate table (Manvi llm/anthropic): input $0.10, output $0.50 per million tokens |
| typical / worst-case USD | $6.57 / $40.50 |
| configured daily llm cap | $50.00 |
| draw file | `state/teacher_draws/20261112T183452Z-jd_triage-claude-haiku-5-5-3646ac743cba.keys`, 44,931 keys, sha256 `3646ac743cba21fbac3991c249da67c5a41e3cdd9e4f70a76163854ff948a76d` |

## Findings

- **Bindings: [I], not printed.** The dry-run JSON does not print the prompt hash or the fixture sha. But every
  stored jd row carries prompt `b0c029e66b55` and fixture `0cf04ad791d6`, which are J1's bindings
  (`store-before-H1.json`). The dry run also matched 20,366 of them as "already stored for this model, fixture and
  prompt", and it could match none if the current prompt or fixture differed. So the bindings match by inference,
  not by a printed hash.
- **24,565 to ask, against the lead's 23,157.** The lead counted keys that have no Claude reading at all. The tool
  also re-asks keys whose stored Haiku reading is not current, for example one bound to an older description
  version.
- **Cost estimate.** B2 settled at $0.000594 per Haiku reading (run record), so 24,565 readings is about **$14.6**.
  The tool's "typical" $6.57 assumes 150-token replies, and B2's settled rate is about twice that. Fable's +15%
  stop is therefore read against the settled B2 rate: stop if the settled cost runs over $0.000683 per reading.
- **The daily cap** is the Vani config's $50, which covers the worst case ($40.50) in one day. Whether the new
  organisation has its own console cap is [U] (GAP-JOB-V2-TEACHER-VERSION-READ-AND-PAYING-ORG-UNVERIFIED-2026-11-12).
