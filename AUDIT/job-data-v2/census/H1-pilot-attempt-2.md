# H1 pilot, attempt 2 (2026-11-12T19:24:37Z): passed

The pilot is the $5 batch from Fable ruling 12b step 1 (and 12d decision 8): it proves the key works, records the
paying account, and checks that J1's bindings hold on new readings.

## Command and account

The lead ran it on the account the owner set up and named (`lappi`):

`anthropic-account exec --account lappi --no-fallback -- /Users/bharath/Code/apps/Vani/build/vani teacher --model claude-haiku-5-5 --sample 500 --seed 20261112 --budget-usd 5 --json`

| | |
| --- | --- |
| Account | `lappi`, workspace `wrkspc_01DcGD6VZyaY5ZcprxdCtixK` (`H1-pilot2-account.json`). The owner named it in chat ("check lappi", with the workspace id) |
| Probe before the run | one Haiku call with 16 max output tokens: http 200, `end_turn` |
| Drawn | 500 (seed 20261112, the same draw as attempt 1). 223 already stored, so 277 asked |
| Stored | 277. 0 with an unusable slot, 0 with no reading |
| Settled | **$0.1143** (Vani budget-ledger delta, provider-reported usage), so **$0.000413 per reading** |
| Exit | 0 (`H1-pilot2-run.json`, `H1-pilot2-run.stderr.txt`) |

## Gates (12b step 1, 12c B)

| Gate | Result |
| --- | --- |
| Cost: stop if over 15% above B2's settled rate ($0.000683 per reading) | $0.000413: **pass** |
| Unusable readings at most 2% | 0%: **pass** |
| Prompt hash and fixture sha equal J1's bindings | all 277 new rows carry prompt `b0c029e66b55` and fixture `0cf04ad791d6` (`store-after-H1-pilot2.json`): **pass**, verified on the rows, not inferred |
| `render_sha256` | absent on all 277. The installed binary predates Vani `51dab37`. 12d decision 5 says the pilot does not wait for it |

## Store

| | Rows | sha256 |
| --- | --- | --- |
| Before | 44,699 | `bbbff332702400c0d8176cb680f564fec6e78db3357e00950f7be469f1846ba0` |
| After | 44,976 (+277) | `f1cc0b151c34ada4cdd9f3fc14fbb693aec3b9b5719b578ccc11d27e17cf5536` |

## Still owed

**The owner confirms the charge in the `lappi` workspace's console** (12d decision 8). The census waits for one of
two things, whichever comes first: the install of Vani main `51dab37`, or the successor freeze.
