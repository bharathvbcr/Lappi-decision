# B6: Haiku on every Sonnet-read posting (pre-registration, written 2026-11-10 before any B6 run)

## Why

Fable's ruling of 2026-11-10 (`AUDIT/job-model-2026-11-09/fable-ruling-2026-11-10.md`, Q1.3) put
this first among further spend: the refuter's ceiling is Claude-tier vs Claude-tier agreement
(Sonnet vs Haiku) on held-out rows, and today that pair exists on B1's 1,000 keys only (B2), about
430 held-out rows and a role_fit CI half-width of about ±3.9 points. Haiku on every Sonnet-read key
(about 21,000 after B5) gives about 8-9k held-out ceiling rows. The owner approved it
("Yes, after B5") on 2026-11-10.

## Design

- Command: `vani teacher --model claude-haiku-5-5 --with-readings-of claude-sonnet-5-5`, no
  `--sample`, the B2 mechanism. It keeps the postings with a current Sonnet reading (fixture
  `0cf04ad791d6`, prompt hash `b0c029e66b55`) and skips keys already stored for Haiku, so B2's 946
  and the 10-22 census overlap are not asked again.
- Runs only after B5 slice 2 exits, never concurrently on one store.
- Price from the dry run (saved beside this file); B2's unit price was $0.000594 per reading, so
  about $12 is expected. `--budget-usd 20`.
- Binary and config: today's ledger is already past Vani's $50 cap after B5, so B6 uses the same
  override as B5 slice 2 (`B5-prereg.md`, amendment): the overlay binary with `MaxDailyUSD = 100.0`
  and the scratch config with `decide.daily_usd.llm = 90`, under the owner's "lift the $50 limit
  again" of 2026-11-10. If the dry run shows the plan cannot fit today's headroom, the remainder
  runs after 00:00 UTC 2026-11-11 under the installed binary and live config.
- Credentials: `anthropic-account exec --repo /Users/bharath/Code/apps/Vani --no-fallback`.

## Not computed here

Agreement is collected, not read. No Sonnet-vs-Haiku figure on these keys is computed until the
J1 pre-registration is committed (Fable, 2026-11-10: "Collecting may precede J1; reading agreement
may not").
