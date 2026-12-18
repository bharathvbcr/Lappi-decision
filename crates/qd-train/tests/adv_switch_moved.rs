//! Adversarial review of card ft-d066187f (lane wA): behaviour the deleted Lappi modules had and
//! the ojas copies must keep. Oracles are the pre-switch code (`git show main:...`), `sha2`, and
//! `serde_json`, none of which the switched crate's own tests compare against.

use ojas_io::json::{JsonValue, parse_json};
use sha2::{Digest, Sha256};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// run_control / trainer digests now come from `ojas_io::sha256`, not `sha2`.
#[test]
fn ojas_sha256_equals_sha2_at_every_block_boundary_and_under_any_chunking() {
    let mut r = Rng(7);
    let big: Vec<u8> = (0..70_000).map(|_| r.next() as u8).collect();
    for len in (0..=300).chain([511, 512, 513, 4095, 4096, 4097, 65_535, 65_536, 69_999]) {
        let data = &big[..len];
        let want: [u8; 32] = Sha256::digest(data).into();
        assert_eq!(ojas_io::sha256::sha256(data), want, "one-shot len {len}");
        let mut h = ojas_io::sha256::Sha256::new();
        let mut i = 0;
        while i < len {
            let n = (1 + r.below(130) as usize).min(len - i);
            h.update(&data[i..i + n]);
            i += n;
        }
        assert_eq!(h.finalize(), want, "chunked len {len}");
    }
}

// ---- LoRA-A draw order: main's lora_init::{draw_position, canonical_draw_order} vs ojas ----

const SUFFIXES: [&str; 10] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.out_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "linear_attn.in_proj_z",
];

fn old_draw_position(module: &str, suffixes: &[&str]) -> Option<(u64, usize)> {
    for (position, suffix) in suffixes.iter().enumerate() {
        let Some(head) = module
            .strip_suffix(suffix)
            .and_then(|h| h.strip_suffix('.'))
        else {
            continue;
        };
        let Some((before, index)) = head.rsplit_once('.') else {
            continue;
        };
        let named_layers = before == "layers" || before.ends_with(".layers");
        if named_layers
            && !index.is_empty()
            && index.bytes().all(|b| b.is_ascii_digit())
            && let Ok(n) = index.parse::<u64>()
        {
            return Some((n, position));
        }
    }
    None
}

#[test]
fn ojas_draw_position_equals_mains_on_hostile_names() {
    use ojas_train::lappi::recipe::{LORA_TARGET_SUFFIXES, draw_position};
    let suffixes: Vec<&str> = LORA_TARGET_SUFFIXES.to_vec();
    let mut names: Vec<String> = Vec::new();
    let prefixes = [
        "",
        "model.",
        "base_model.model.model.",
        "x.layers.",
        ".",
        "xlayers.",
        "layers..",
        "layers.layers.",
    ];
    let layers = [
        "0",
        "1",
        "00",
        "007",
        "+1",
        "-1",
        "",
        "x",
        "18446744073709551615",
        "18446744073709551616",
        "99999999999999999999999",
        "١٢",
        "1_0",
        " 1",
        "1 ",
        "0x1",
    ];
    for p in prefixes {
        for l in layers {
            for s in suffixes.iter().chain(["mlp.up", "up_proj", "proj"].iter()) {
                names.push(format!("{p}layers.{l}.{s}"));
                names.push(format!("{p}{l}.{s}"));
                names.push(format!("{p}layers.{l}{s}"));
                names.push(format!("{p}layers.{l}.{s}.lora_A.weight"));
            }
        }
    }
    assert!(names.len() > 5000);
    for n in &names {
        assert_eq!(
            old_draw_position(n, &suffixes),
            draw_position(n).ok(),
            "{n:?}"
        );
    }
    let _ = SUFFIXES;
}

// ---- checkpoint body: serde_json::from_str (old trainer) vs ojas_io parse_json (new trainer) ----

fn serde_accepts(text: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(text).is_ok()
}

fn as_u64_serde(text: &str) -> Option<u64> {
    serde_json::from_str::<serde_json::Value>(text)
        .ok()?
        .as_u64()
}

/// The switched reader (ojas `parse_json`) refuses exactly two inputs the old `serde_json` reader
/// accepted: a duplicate key (serde kept the last) and an integer beyond u64. Both are kept as
/// intended, stricter, fail-closed behaviour (Fable ruling 3e, 2026-11-09; wA HANDOFF). Any
/// other difference is a regression.
#[test]
fn the_checkpoint_reader_differs_from_the_old_one_only_where_it_is_stricter() {
    let cases = [
        r#"{"a":1,"a":2}"#, // duplicate key
        r#"{"a":1.0}"#,
        r#"{"a":1e2}"#,
        r#"{"a":-0}"#,
        r#"{"a":18446744073709551615}"#,
        r#"{"a":18446744073709551616}"#,
        r#"{"a":"\ud800"}"#, // lone surrogate escape
        r#"{"a":"\u0000"}"#,
        r#"{"a":01}"#,
        r#"{"a":NaN}"#,
        r#"{"a":1} x"#,
        "\u{feff}{\"a\":1}",
        r#"{"a":1e400}"#,
        r#"{"a":[]}  "#,
        r#"{"a":"tab	inside"}"#, // raw control char in a string
        r#"{"a":1,}"#,
        r#"[1,2,3]"#,
        r#""just a string""#,
        "",
    ];
    let mut diffs = Vec::new();
    for c in cases {
        let (s, o) = (serde_accepts(c), parse_json(c).is_ok());
        if s != o {
            diffs.push(format!("{c:?}: serde accepts={s}, ojas accepts={o}"));
        }
    }
    for c in [
        r#"{"a":1.0}"#,
        r#"{"a":1e2}"#,
        r#"{"a":-0}"#,
        r#"{"a":18446744073709551615}"#,
    ] {
        let o = parse_json(c).ok().and_then(|v| {
            v.field_opt("a")
                .ok()
                .flatten()
                .and_then(|x| x.as_u64().ok())
        });
        if as_u64_serde(c).is_some() || o.is_some() {
            let s = serde_json::from_str::<serde_json::Value>(c)
                .ok()
                .and_then(|v| v["a"].as_u64());
            if s != o {
                diffs.push(format!("{c:?}: as_u64 serde={s:?}, ojas={o:?}"));
            }
        }
    }
    let intended = vec![
        format!(
            "{:?}: serde accepts=true, ojas accepts=false",
            r#"{"a":1,"a":2}"#
        ),
        format!(
            "{:?}: serde accepts=true, ojas accepts=false",
            r#"{"a":18446744073709551616}"#
        ),
    ];
    assert_eq!(diffs, intended, "reader differences:\n{}", diffs.join("\n"));
}

/// MAX_LOSS_POINTS admits 5,000,000 optimizer steps; the old reader had no size cap, ojas's
/// default is 100 MB of input. A checkpoint body the trainer itself can write must be readable.
#[test]
#[ignore = "ft-d59c0934: ResumeState::read limit is inside ojas-train; red until that card lands and the pin moves past it"]
fn a_checkpoint_loss_log_at_the_documented_step_ceiling_is_still_parseable() {
    // The shape the trainer writes: {"step":N,"loss_hex":"0x1.0000000000000p-1"} per point.
    let points = 2_200_000usize;
    let mut text = String::with_capacity(points * 52 + 64);
    text.push_str("{\"loss_log\":[");
    for i in 0..points {
        if i > 0 {
            text.push(',');
        }
        text.push_str(&format!(
            "{{\"step\":{},\"loss_hex\":\"0x1.0000000000000p-1\"}}",
            i + 1
        ));
    }
    text.push_str("]}");
    assert!(text.len() > 100_000_000, "body is {} bytes", text.len());
    assert!(
        serde_json::from_str::<serde_json::Value>(&text).is_ok(),
        "serde reads it"
    );
    let parsed = parse_json(&text);
    assert!(
        matches!(parsed, Ok(JsonValue::Object(_))),
        "ojas parse_json refuses a {} byte checkpoint body that Lappi's reader accepted: {:?}",
        text.len(),
        parsed.err().map(|e| e.to_string())
    );
}

/// Nesting: serde_json's recursion limit is 128, ojas's default is 64 and the trainer does not
/// raise it. The trainer's own bodies nest at most 4 deep (wA HANDOFF), so the stricter limit is
/// kept as intended (Fable ruling 3e); this pins the difference so a change to either is seen.
#[test]
fn nesting_depth_100_is_refused_by_ojas_and_was_accepted_by_serde() {
    let text = format!("{}1{}", "[".repeat(100), "]".repeat(100));
    assert!(serde_accepts(&text), "serde_json accepts depth 100");
    assert!(
        parse_json(&text).is_err(),
        "ojas parse_json refuses depth 100"
    );
}
