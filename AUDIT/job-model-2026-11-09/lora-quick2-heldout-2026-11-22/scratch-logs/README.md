# Scratchpad logs for the quick2 held-out lane (copied 2026-11-24; the scratchpad is not durable)

- q2-all-run1 to run5: the stopped runs of the held-out chain script, before the run that passed (whose logs are ../failfirst-and-gates-a9198a53.txt and ../heldout-chain-a9198a53.txt):
  - run 1: the cargo slot gate refused a build, RC 75 (not run);
  - run 2: a stale build reused through the shared target-j5 directory;
  - run 3: a wrong test expectation, in the 62b0bd50 note assertion;
  - run 4: clippy failed on a pre-existing qd-prep lint;
  - run 5: the ledger-chain test, a pre-existing FAIL on main dc4d7781.
- heldout.log: the 2026-11-20 held-out launch. It is the only record of the death-1 binary, b269699e…, which was built in target-j5.
- rebuild.log: the release rebuild at ba314eb8, made after the scratch target was emptied on 2026-11-20.
- val-forwards-01.log and val-forwards-2.log: the nine val forwards, 2026-11-20.
- q2-all.sh: the final chain script (sha256 below). q2-loop.sh: its requeue loop.

sha256 at copy time:
```
23ff55c8c70b62826c77b2b59898ea39559089465e10e44014baf71b5edb06c6  heldout.log
9c93ea6f06d7d01b4c4e4d99e7ca954c2a24a57b03c812497f16cae5697f20a1  q2-all-run1-2026-11-23-rc75.txt
4b1b49ff0b9f522fd208cd07fe331f7744dd8cd593fe928f70846f448b1d57cd  q2-all-run2-2026-11-24-heads-fail.txt
b135ebf9de6d34ac11ff403f699d0cf910875506a0992b9c2bd21feef7a8bcfa  q2-all-run3-2026-11-24-heads-fail.txt
028f75f7525fb60cacdea5d9a04a1a53fc324575dd63d717d51f623c97655b23  q2-all-run4-2026-11-24-clippy.txt
af7421a72a0beb6f3f79903e325357c69460a6dfae3100baaee434b9d708877e  q2-all-run5-2026-11-24-schema.txt
f0cd4c4691e519bf2d681127975c407f2e9e56734ab9dae90a8bce4dcbc61e55  q2-all.sh
4aaedb16b6699da16af81c5c7c78fce4b6528a4e99092f0c4f97a113f948f18b  q2-loop.sh
40314a4f242c1ec8c3530d5cea33cfa84093321f537c925a9db5f670e1acb1f0  rebuild.log
265ecdf9b0ed26dc9aba3b7756d8ed78cb7b5604609da270cb2f1437801973ad  val-forwards-01.log
11ba8ec570aa084b7ddf014f0e310253f4b6badb78b021a21fdd92b1f3d57ab5  val-forwards-2.log
```
