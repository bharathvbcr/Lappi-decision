# H1 pilot, attempt 1 (2026-11-12T18:49:41Z): refused by the API, $0 spent

The command ran on the account the owner named (`alt`, workspace `wrkspc_014PBwFCiqfnFNJSa7oy33QN`, recorded in
`H1-pilot-account.json`):

`anthropic-account exec --account alt --no-fallback -- vani teacher --model claude-haiku-5-5 --sample 500 --seed 20261112 --budget-usd 5 --json`

| | |
| --- | --- |
| Drawn | 500 (seed 20261112). 223 already stored, so 277 planned |
| Asked | 6. All 6 got no reading. The run stopped itself after 3 in a row: "llmbackend: anthropic: http 400 … invalid_request" |
| Stored | 0 |
| Settled spend | $0.0000 (Vani's budget ledger delta, provider-reported usage) |
| Exit | 1 (`H1-pilot-run.json`, `H1-pilot-run.stderr.txt`) |

## Cause [V]

Vani cuts the provider's error message short, so the lead sent two minimal Messages requests on the same account,
each through `anthropic-account exec --account alt --no-fallback`. Each was one Haiku call capped at 16 output
tokens, and each printed only the error type and message. The script is in the session scratchpad, not the repo:

1. **Without an `anthropic-workspace-id` header**, the API refused: "This API key is not scoped to a workspace, so
   this request must include the anthropic-workspace-id header…". `anthropic-account` does export
   `ANTHROPIC_WORKSPACE_ID` (31 characters, `wrkspc_014P…`). Vani passes that variable to Manvi's
   `anthropic.NewForWorkspace` (`cmd/vani/providerwire.go:53-58`), so this refusal is not what stopped Vani [I].
2. **With the header**, the API refused: "Your credit balance is too low to access the Anthropic API. Please go to
   Plans & Billing to upgrade or purchase credits."

So the `alt` organisation has no usable credit. The $200 the owner described is in some other organisation, or
not yet in this one. Nothing was stored and nothing was charged.

## Next

The owner adds the funded key as a new `anthropic-account` entry, or funds `alt`, and names the account again.
The pilot is then re-run unchanged. The same draw file resumes it: `--sample 500 --seed 20261112` is
deterministic. Gap: `GAP-JOB-V2-NAMED-ACCOUNT-ALT-HAS-NO-CREDIT-2026-11-12`.
