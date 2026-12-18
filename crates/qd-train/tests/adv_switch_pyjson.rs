//! Adversarial review of card ft-d066187f (lane wA): the `pyjson` serde adapter over ojas's port.
//!
//! `adv/old_pyjson.rs` is `git show main:crates/qd-train/src/pyjson.rs` (Lappi's pre-switch
//! implementation, byte for byte). Every output of the adapter must equal it, and the hostile
//! values must equal what CPython's `json.dumps` printed (recorded below).

#[path = "adv/old_pyjson.rs"]
#[allow(dead_code)]
mod old;

use qd_train::pyjson as new;
use serde_json::{Map, Value, json};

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

const CHARS: [char; 22] = [
    'a',
    'Z',
    ' ',
    '"',
    '\\',
    '\n',
    '\t',
    '\r',
    '\u{0}',
    '\u{1f}',
    '\u{7f}',
    'é',
    '\u{2028}',
    '\u{2029}',
    '\u{ffff}',
    '\u{fffe}',
    '😀',
    '\u{10ffff}',
    '\u{d7ff}',
    '\u{e000}',
    '/',
    '\u{8}',
];

fn rand_string(r: &mut Rng) -> String {
    (0..r.below(6))
        .map(|_| CHARS[r.below(CHARS.len() as u64) as usize])
        .collect()
}

fn rand_float(r: &mut Rng) -> f64 {
    loop {
        let f = match r.below(4) {
            0 => f64::from_bits(r.next()),
            1 => (r.next() as f64) / (1u64 << (r.below(60) as u32)) as f64,
            2 => (r.below(2_000_000) as f64 - 1e6) / 10f64.powi(r.below(25) as i32 - 5),
            _ => f64::from_bits(r.next() & 0x800f_ffff_ffff_ffff), // subnormals, +-0
        };
        if f.is_finite() {
            return f;
        }
    }
}

fn rand_value(r: &mut Rng, depth: u32) -> Value {
    match r.below(if depth == 0 { 7 } else { 9 }) {
        0 => Value::Null,
        1 => Value::Bool(r.below(2) == 0),
        2 => json!(r.next() as i64),
        3 => json!(r.next()),
        4 => old::float(rand_float(r)).unwrap(),
        5 | 6 => Value::String(rand_string(r)),
        7 => Value::Array((0..r.below(4)).map(|_| rand_value(r, depth - 1)).collect()),
        _ => {
            let mut m = Map::new();
            for _ in 0..r.below(5) {
                m.insert(rand_string(r), rand_value(r, depth - 1));
            }
            Value::Object(m)
        }
    }
}

#[test]
fn the_adapter_matches_the_pre_switch_writer_on_100k_random_values_in_all_three_options() {
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let opts = [
        (old::CANONICAL, new::CANONICAL, "CANONICAL"),
        (
            old::CANONICAL_ASCII,
            new::CANONICAL_ASCII,
            "CANONICAL_ASCII",
        ),
        (old::SORTED_DEFAULT, new::SORTED_DEFAULT, "SORTED_DEFAULT"),
    ];
    for case in 0..100_000 {
        let v = rand_value(&mut r, 5);
        for (o, n, name) in &opts {
            let a = old::dumps(&v, *o).unwrap();
            let b = new::dumps(&v, *n).unwrap();
            assert_eq!(a, b, "case {case} {name}: {v:?}");
        }
    }
}

#[test]
fn float_repr_hex_and_fromhex_match_the_pre_switch_functions_on_1m_floats() {
    let mut r = Rng(0xdead_beef_cafe_f00d);
    for case in 0..1_000_000 {
        let f = rand_float(&mut r);
        assert_eq!(old::float_repr(f), new::float_repr(f), "repr {case} {f:e}");
        assert_eq!(
            old::float_hex(f).map_err(|e| e.to_string()),
            new::float_hex(f).map_err(|e| e.to_string()),
            "hex {case} {f:e}"
        );
        let h = old::float_hex(f).unwrap();
        let (a, b) = (
            old::float_fromhex(&h).unwrap(),
            new::float_fromhex(&h).unwrap(),
        );
        assert_eq!(a.to_bits(), b.to_bits(), "fromhex {case} {h}");
        assert_eq!(b.to_bits(), f.to_bits(), "roundtrip {case} {h}");
    }
}

#[test]
fn the_refusals_carry_the_same_variants_and_texts() {
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            old::float(x).unwrap_err().to_string(),
            new::float(x).unwrap_err().to_string()
        );
        assert_eq!(
            old::float_hex(x).map_err(|e| e.to_string()),
            new::float_hex(x).map_err(|e| e.to_string())
        );
    }
    let a = old::obj([("k", Value::Null), ("k", Value::Null)])
        .unwrap_err()
        .to_string();
    let b = new::obj([("k", Value::Null), ("k", Value::Null)])
        .unwrap_err()
        .to_string();
    assert_eq!(a, b);
    for bad in [
        "",
        "0x",
        "1.0",
        "0x1.8p",
        "0x1.8",
        "nan",
        "0X1.8P+0",
        "0x1.8p+0 ",
        "0x1.fffffffffffffp+1024",
    ] {
        assert_eq!(
            old::float_fromhex(bad)
                .map(f64::to_bits)
                .map_err(|e| e.to_string()),
            new::float_fromhex(bad)
                .map(f64::to_bits)
                .map_err(|e| e.to_string()),
            "{bad:?}"
        );
    }
}

fn hostile() -> Value {
    let fl = [
        1e16,
        1e-7,
        0.1 + 0.2,
        -0.0,
        f64::MAX,
        5e-324,
        2.2250738585072014e-308,
        1e22,
        1e21,
        123456789012345680.0,
        0.5,
        100.0,
        1e-5,
        1.5e300,
        9007199254740993.0,
        0.0001,
        1e-4 * 0.1,
        0.9999999999999999,
        4.35,
        2.5e-5,
        1e15,
        123_456_789.123_456_79,
        -1e-300,
    ];
    let flo: Vec<Value> = fl.iter().map(|f| new::float(*f).unwrap()).collect();
    new::obj([
        ("flo", Value::Array(flo)),
        ("u", json!(u64::MAX)),
        ("i", json!(i64::MIN)),
        (
            "s",
            json!(" \u{2028}\u{0}\u{7f}\u{e9}\u{1F600}\u{fffe}\u{10ffff}\"\\\n"),
        ),
        ("é", json!([[[]]])),
        ("b", json!({"z": null, "a": true})),
    ])
    .unwrap()
}

/// Recorded from CPython (`json.dumps(d, sort_keys=True, separators=(",", ":"))` and the default
/// separators, `ensure_ascii` at its default True) on 2026-11-09, ml venv python 3.14. The
/// 2026-11-08 copy of these strings held raw characters where CPython prints `\u` escapes (the
/// expected text was corrupted when the file was written); these are regenerated from the oracle.
#[test]
fn hostile_values_equal_what_cpython_printed() {
    let flo = "[1e+16,1e-07,0.30000000000000004,-0.0,1.7976931348623157e+308,5e-324,2.2250738585072014e-308,1e+22,1e+21,1.2345678901234568e+17,0.5,100.0,1e-05,1.5e+300,9007199254740992.0,0.0001,1e-05,0.9999999999999999,4.35,2.5e-05,1000000000000000.0,123456789.12345679,-1e-300]";
    let s = r#"" \u2028\u0000\u007f\u00e9\ud83d\ude00\ufffe\udbff\udfff\"\\\n""#;
    let want_ascii = format!(
        r#"{{"b":{{"a":true,"z":null}},"flo":{flo},"i":-9223372036854775808,"s":{s},"u":18446744073709551615,"\u00e9":[[[]]]}}"#
    );
    assert_eq!(
        new::dumps(&hostile(), new::CANONICAL_ASCII).unwrap(),
        want_ascii
    );
    assert_eq!(
        old::dumps(&hostile(), old::CANONICAL_ASCII).unwrap(),
        want_ascii
    );
    let want_default = format!(
        r#"{{"b": {{"a": true, "z": null}}, "flo": {}, "i": -9223372036854775808, "s": {s}, "u": 18446744073709551615, "\u00e9": [[[]]]}}"#,
        flo.replace(',', ", ")
    );
    assert_eq!(
        new::dumps(&hostile(), new::SORTED_DEFAULT).unwrap(),
        want_default
    );
}

#[test]
fn nesting_400_deep_is_the_same_bytes() {
    let mut v = json!([1]);
    for _ in 0..400 {
        v = Value::Array(vec![v]);
    }
    let a = old::dumps(&v, old::CANONICAL).unwrap();
    assert_eq!(a, new::dumps(&v, new::CANONICAL).unwrap());
    // Value's own drop recursion is why this is leaked rather than dropped on a 2 MiB stack.
    std::mem::forget(v);
}

#[test]
fn an_unsorted_option_keeps_the_maps_order_in_both() {
    let v = json!({"b": 1, "a": 2, "c": {"z": 1, "y": 2}});
    let mut o = old::CANONICAL;
    o.sort_keys = false;
    let mut n = new::CANONICAL;
    n.sort_keys = false;
    assert_eq!(old::dumps(&v, o).unwrap(), new::dumps(&v, n).unwrap());
}
