# Owner rulings, 2026-11-25: the quick2 held-out departures and the wave3 merge (verbatim)

Asked by the lead through AskUserQuestion after the test_employer read and the report row (ledger lines 22-25, wave3/quick2-gate at 14624359). The read was taken before the owner saw these items, so a veto could only have marked the result not accepted.

1. Question: "Fable's report change: the quick2 report covers only test_employer and lists test_time as 'not run' (the original design reported both sets). Accept it?"
   Answer: "Yes (Recommended)"
2. Question: "My gate changes: clippy ran on qd-heads only (--no-deps, skipping an existing qd-prep lint), and the ledger-chain test, which already fails on main for six J-track ledgers, was replaced by a baseline check. Accept both?"
   Answer: "Yes, both (Recommended)"
3. Question: "wave3/quick2-gate is 46 commits ahead of main, and main is already 55 ahead of origin. Merge it?"
   Answer: "Merge, no push (Recommended)"

Effect: the report row at ledger line 25 stands, the two gate substitutions are accepted, and main fast-forwards to wave3/quick2-gate after a gate run on a clean checkout. Main is not pushed. The arm is quick and cannot promote (rule 8).
