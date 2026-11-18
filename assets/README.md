# Brand assets

**Mark:** Calibrated decision fan & reserved `noul` slot · **Palette:** Calibrated Crimson.

Four candidate option blades fan around a split-conformal calibration hub; one
selected slot lights crimson while the others remain dark. Isolated past the
divider rule at the end sits the dashed reserved `noul` abstention slot—always
last (`RESERVED_NOUL_ROWS` in `crates/qd-runtime`), competing in the same
softmax arc without ever occupying an option slot. Shares the `128×128` rounded
plate geometry (`x=6..122, rx=26`) of [tessl](https://github.com/bharathvbcr/tessl)
and [sparsl](https://github.com/bharathvbcr/sparsl).

| | |
| --- | --- |
| Base | Crimson-Obsidian `#110709` |
| Border & Hub | `#3B141C` · `#1E0A0F` |
| Unselected Slots | `#240D12` · stroke `#BE123C` |
| Chosen Option | Crimson-Coral `#F43F5E` · spine `#FFE4E8` |
| Reserved `noul` | Hollow `#110709` · dashed `#FB7185` |
| Wordmark on dark | Rose-Alabaster `#FFE4E8` · on light: `#110709` |

## Files

```
logo-mark.svg                                vector source (128×128)
png/logo-mark@{1024,512,256,128,64,32}.png   icon / avatar / favicon
png/logo@{2048,900}.png                      wordmark lockup for light pages
png/logo-dark@{2048,900}.png                 wordmark lockup for dark pages
build_logo.py                                regenerates every PNG above
```

```bash
python3 build_logo.py
```
