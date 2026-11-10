# Vani job-data inventory: provenance (2026-11-09)

The read-only inventory agent counted the Vani ledger on 2026-11-09. This file records which numbers
have a recorded command and which do not, so the pre-registration cites only the first kind or
re-derives the second. No personal data is reproduced here.

Ledger: `/Users/bharath/Library/Application Support/Vani/state/ledger/events.jsonl`
(598,584,500 bytes, 259,958 lines on 2026-11-09). It grows every Vani run, so every count below is
as of that day and must be re-run, not reused, by the pool build.

## Numbers with a recorded command (reproducible)

| Number | Value | Command shape |
| --- | --- | --- |
| events | 259,958 | `wc -l` on the ledger |
| events by status | triaged 31,241, live 77,489, ... | `rg -o '"status":"[a-z_]+"' L \| sort \| uniq -c` |
| keys with a description | 61,180 | Python stream: distinct `key` with non-null `posting.description`, first description per key |
| distinct URLs / description SHA-1 | 60,941 / 54,049 | same stream, over the first description per key |
| seen_at range | 2026-10-18 .. 2026-11-09 | same stream |
| description chars | median 5,561, p90 8,768, p99 11,729, max 22,822 | same stream; tokens (~1.4k / 2.2k / 3k) are [I] at ~4 chars/token, not tokenizer counts |
| triaged keys / by backend | 29,691; d1-ultra 30,897, jev 283, llm 61 | `rg --max-columns 0 '"status":"triaged"' L` piped to a Python counter of `annotations["triage.backend"]` |
| primary label distributions | e.g. sponsorship not_stated 23,660 of 31,241 | same counter over `triage.<slot>` values |

The agent's full command text was returned inline to the lead session and is reproduced in the
session transcript. The two scratch files it wrote (`tri.json`, `first.json`) sit in that session's
scratchpad, outside the repo, and are not evidence.

## Numbers WITHOUT a recorded command (re-derive before citing)

The agent terminated (API error) before it returned these commands, so they are **[U] for
reproducibility** even though they came from a run:

- teachers per key: 1 teacher 14,777; 2 teachers 12,543; 3 teachers 2,199; 4 teachers 741. The
  "15,483 keys with ≥2 teachers" and "30,260 total" figures are the agent's own sums of those bins.
- per-slot agreement among keys with ≥2 answered readings (role_fit 6,907/13,764, seniority
  5,422/7,919, sponsorship 5,896/6,510, work_mode 6,263/9,041; all four agree: 1,598);
- pairwise agreement (primary vs Haiku, primary vs Sonnet, Haiku vs Sonnet);
- Haiku 3,668 keys (`S/teacher_readings.jsonl`), Sonnet 3,508 keys after `clear` ops
  (`S/retriage/readings.jsonl`), the `escalate` shadow pairing of ~9,750 keys.

These are also **biased** [I]: second readers were most likely drawn by sampling or by
disagreement, not at random, so the agreement rates are not population rates.

The pool build's first step re-derives all of them with a committed tool (`qd-prep`'s
`vani_pool` reads the same ledger), and the pre-registration cites that tool's output, not this file.
