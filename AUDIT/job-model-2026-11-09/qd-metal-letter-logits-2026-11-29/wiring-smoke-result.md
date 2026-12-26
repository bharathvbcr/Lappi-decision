# Wiring smoke, result (2026-11-29)

Stated before it ran: wiring-smoke-prestated.md. Not a gate, not registered, not a parity result for the registered rows.

- Rows: 64 synthetic-only train rows (16 per slot), sha256 97c53abc...; base weights 928acbf1...; no adapter.
- Torch MPS bf16 (load_base + score_rows): 13.4 s forward. qd-metal (metal (Apple M5 Pro)), release build of the working tree before commit: load 1.3 s, forward 2.9 s.

| comparison | agreement | flips / n | pooled mean abs dlogp | max abs dlogp |
| --- | --- | --- | --- | --- |
| Q (served) vs T (torch) | 1.000 | 0 / 64 | 0.0164 | 0.086 |
| Qb (bf16 state) vs T | 1.000 | 0 / 64 | 0.0162 | 0.087 |
| Qb vs Q | 1.000 | 0 / 64 | 0.0021 | 0.012 |

Reading, as stated beforehand: wired (agreement >= 0.9, mean abs dlogp < 0.1). Descriptive only, beyond that: on base weights and 64 short synthetic rows, the readout's bf16 rounding is about an eighth of the gap; the rest is the tower's kernels. This does not predict the registered measurement (other weights, other rows).

Full per-slot output:

```json
{
 "Q_vs_T": {
  "agreement": 1.0,
  "flips": 0,
  "max_abs_dlogp": 0.08644093320814505,
  "n": 64,
  "per_slot": {
   "career.jd_role_fit": {
    "bound": null,
    "flips": 0,
    "max_abs_dlogp": 0.06812646514005394,
    "mean_abs_dlogp": 0.014862038322785232,
    "n": 16,
    "within": null
   },
   "career.jd_seniority": {
    "bound": null,
    "flips": 0,
    "max_abs_dlogp": 0.08183924367424211,
    "mean_abs_dlogp": 0.020708898190541357,
    "n": 16,
    "within": null
   },
   "career.jd_sponsorship": {
    "bound": null,
    "flips": 0,
    "max_abs_dlogp": 0.05215469609775525,
    "mean_abs_dlogp": 0.013301668196216365,
    "n": 16,
    "within": null
   },
   "career.jd_work_mode": {
    "bound": null,
    "flips": 0,
    "max_abs_dlogp": 0.08644093320814505,
    "mean_abs_dlogp": 0.01686649422779085,
    "n": 16,
    "within": null
   }
  },
  "pooled_mean_abs_dlogp": 0.01643477473433345
 },
 "Qb_vs_Q": {
  "agreement": 1.0,
  "flips": 0,
  "max_abs_dlogp": 0.01201319924444988,
  "n": 64,
  "per_slot": {
   "career.jd_role_fit": {
    "bound": null,
    "flips": 0,
    "max_abs_dlogp": 0.006117278740031651,
    "mean_abs_dlogp": 0.0016125738118429656,
    "n": 16,
    "within": null
   },
   "career.jd_seniority": {
    "bound": null,
    "flips": 0,
    "max_abs_dlogp": 0.008111046173819858,
    "mean_abs_dlogp": 0.0019341681376699338,
    "n": 16,
    "within": null
   },
   "career.jd_sponsorship": {
    "bound": null,
    "flips": 0,
    "max_abs_dlogp": 0.01201319924444988,
    "mean_abs_dlogp": 0.002691009464859895,
    "n": 16,
    "within": null
   },
   "career.jd_work_mode": {
    "bound": null,
    "flips": 0,
    "max_abs_dlogp": 0.0073787455899143595,
    "mean_abs_dlogp": 0.00215079675968044,
    "n": 16,
    "within": null
   }
  },
  "pooled_mean_abs_dlogp": 0.0020971370435133086
 },
 "Qb_vs_T": {
  "agreement": 1.0,
  "flips": 0,
  "max_abs_dlogp": 0.08721174933855735,
  "n": 64,
  "per_slot": {
   "career.jd_role_fit": {
    "bound": null,
    "flips": 0,
    "max_abs_dlogp": 0.06620028292753943,
    "mean_abs_dlogp": 0.01424206957302645,
    "n": 16,
    "within": null
   },
   "career.jd_seniority": {
    "bound": null,
    "flips": 0,
    "max_abs_dlogp": 0.08361870492452894,
    "mean_abs_dlogp": 0.02077249641350849,
    "n": 16,
    "within": null
   },
   "career.jd_sponsorship": {
    "bound": null,
    "flips": 0,
    "max_abs_dlogp": 0.050543835732195674,
    "mean_abs_dlogp": 0.013682746219198072,
    "n": 16,
    "within": null
   },
   "career.jd_work_mode": {
    "bound": null,
    "flips": 0,
    "max_abs_dlogp": 0.08721174933855735,
    "mean_abs_dlogp": 0.016129157919396953,
    "n": 16,
    "within": null
   }
  },
  "pooled_mean_abs_dlogp": 0.01620661753128249
 }
}
```
