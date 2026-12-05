//! Python's `json.dumps`, byte for byte, over `serde_json` values: a thin adapter on ojas's port.
//!
//! The formatting itself (float `repr`, `float.hex`, escapes, key sorting, the three
//! [`DumpOptions`]) has one owner: `ojas_train::lappi::pyjson`, moved there from this crate at
//! Lappi fecfd5d. It is typed on `ojas_io`'s `JsonValue`, while the rest of this crate (the shard
//! manifests, the held-out door, the ledger row, [`crate::tristate::TriState`]) holds
//! `serde_json::Value`. This module is the seam between the two and nothing else: it re-exports
//! everything that does not mention a JSON value, and [`dumps`], [`obj`] and [`float`] convert
//! and delegate. Moving the whole crate off `serde_json` is a separate, larger change.
//!
//! The conversion is exact: an integer stays an integer (`i64` first, then `u64`, the order the
//! pre-adapter writer tested them in) and a `serde_json` float stays a float, so `1.0` is written
//! `1.0` and not `1`. A number that is none of those is refused as
//! [`PyJsonError::UnrepresentableNumber`], as it always was. `tests/pyjson_oracle.rs` checks the
//! bytes against what Python itself dumped, through this adapter.

use ojas_io::json::{JsonNumber, JsonValue};
use serde_json::{Map, Number, Value};

pub use ojas_train::lappi::pyjson::{
    CANONICAL, CANONICAL_ASCII, DumpOptions, PyJsonError, SORTED_DEFAULT, float_fromhex, float_hex,
    float_repr,
};

/// An object from `(key, value)` pairs, refusing a repeated key rather than letting the later
/// value win silently. The refusal is ojas's ([`ojas_train::lappi::pyjson::obj`], run over the
/// keys); this only builds the `serde_json` map once ojas has accepted them.
pub fn obj<K: Into<String>>(
    pairs: impl IntoIterator<Item = (K, Value)>,
) -> Result<Value, PyJsonError> {
    let pairs: Vec<(String, Value)> = pairs.into_iter().map(|(k, v)| (k.into(), v)).collect();
    ojas_train::lappi::pyjson::obj(pairs.iter().map(|(k, _)| (k.as_str(), JsonValue::Null)))?;
    Ok(Value::Object(
        pairs.into_iter().collect::<Map<String, Value>>(),
    ))
}

/// A float as a JSON number Python reads back as a `float` (serde_json keeps it a float even
/// when it is integral, so `1.0` is written `1.0`, not `1`). Refused when not finite, by ojas's
/// [`ojas_train::lappi::pyjson::float`].
pub fn float(x: f64) -> Result<Value, PyJsonError> {
    ojas_train::lappi::pyjson::float(x)?;
    Ok(Value::Number(
        Number::from_f64(x).ok_or_else(|| PyJsonError::NonFinite(format!("{x}")))?,
    ))
}

/// `json.dumps(value, ...)` with the given options.
pub fn dumps(value: &Value, opts: DumpOptions) -> Result<String, PyJsonError> {
    ojas_train::lappi::pyjson::dumps(&to_ojas(value)?, opts)
}

/// `json.dumps(value, indent=indent, sort_keys=True)`: the form `header.json` (indent 2) and
/// `sequence_index.json` (indent 1) are written in. Members go one per line under `indent`
/// spaces per level, `", "` becomes `","` before the newline and keys are followed by `": "`;
/// an empty object or list stays `{}` / `[]`. Keys are sorted and every scalar is written by
/// [`dumps`] under [`SORTED_DEFAULT`] (`ensure_ascii`), so the bytes are Python's.
pub fn dumps_indented(value: &Value, indent: usize) -> Result<String, PyJsonError> {
    fn walk(v: &Value, indent: usize, level: usize, out: &mut String) -> Result<(), PyJsonError> {
        let pad = |n: usize| " ".repeat(indent * n);
        match v {
            Value::Object(map) if !map.is_empty() => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                out.push('{');
                for (i, k) in keys.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('\n');
                    out.push_str(&pad(level + 1));
                    out.push_str(&dumps(&Value::String((*k).clone()), SORTED_DEFAULT)?);
                    out.push_str(": ");
                    walk(&map[*k], indent, level + 1, out)?;
                }
                out.push('\n');
                out.push_str(&pad(level));
                out.push('}');
            }
            Value::Array(items) if !items.is_empty() => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('\n');
                    out.push_str(&pad(level + 1));
                    walk(item, indent, level + 1, out)?;
                }
                out.push('\n');
                out.push_str(&pad(level));
                out.push(']');
            }
            scalar_or_empty => out.push_str(&dumps(scalar_or_empty, SORTED_DEFAULT)?),
        }
        Ok(())
    }
    let mut out = String::new();
    walk(value, indent, 0, &mut out)?;
    Ok(out)
}

/// `value` as ojas's JSON value. Object members keep the map's order; ojas's `dumps` sorts them
/// itself when the options say so, so the order handed over carries no meaning.
fn to_ojas(value: &Value) -> Result<JsonValue, PyJsonError> {
    Ok(match value {
        Value::Null => JsonValue::Null,
        Value::Bool(b) => JsonValue::Bool(*b),
        Value::Number(n) => JsonValue::Number(if let Some(i) = n.as_i64() {
            JsonNumber::I64(i)
        } else if let Some(u) = n.as_u64() {
            JsonNumber::U64(u)
        } else {
            match n.as_f64() {
                Some(f) if f.is_finite() => JsonNumber::F64(f),
                _ => return Err(PyJsonError::UnrepresentableNumber(n.to_string())),
            }
        }),
        Value::String(s) => JsonValue::String(s.clone()),
        Value::Array(items) => JsonValue::Array(
            items
                .iter()
                .map(to_ojas)
                .collect::<Result<Vec<_>, PyJsonError>>()?,
        ),
        Value::Object(map) => JsonValue::Object(
            map.iter()
                .map(|(k, v)| Ok((k.clone(), to_ojas(v)?)))
                .collect::<Result<Vec<_>, PyJsonError>>()?,
        ),
    })
}

/// An ojas JSON value (what ojas's writers, such as `LrSchedule::to_json`, return) as the
/// `serde_json` value this crate holds: the inverse of [`to_ojas`]. An integer stays an integer
/// and a float stays a float, so the value dumps to the same bytes either side of the seam. An
/// object carrying a key twice is refused as [`PyJsonError::DuplicateKey`] (a map would keep only
/// the later value), and a float that is not finite as [`PyJsonError::NonFinite`].
pub fn from_ojas(value: &JsonValue) -> Result<Value, PyJsonError> {
    Ok(match value {
        JsonValue::Null => Value::Null,
        JsonValue::Bool(b) => Value::Bool(*b),
        JsonValue::Number(JsonNumber::I64(i)) => Value::Number(Number::from(*i)),
        JsonValue::Number(JsonNumber::U64(u)) => Value::Number(Number::from(*u)),
        JsonValue::Number(JsonNumber::F64(f)) => float(*f)?,
        JsonValue::String(s) => Value::String(s.clone()),
        JsonValue::Array(items) => Value::Array(
            items
                .iter()
                .map(from_ojas)
                .collect::<Result<Vec<_>, PyJsonError>>()?,
        ),
        JsonValue::Object(pairs) => obj(pairs
            .iter()
            .map(|(k, v)| Ok((k.clone(), from_ojas(v)?)))
            .collect::<Result<Vec<_>, PyJsonError>>()?)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_ascii_escapes_and_obj_refuses_a_repeated_key() {
        let v = obj([
            ("b", float(1e-5).unwrap()),
            ("a", json!([1, null, true])),
            ("é", json!("tab\there \"q\" \u{1}")),
            ("f", float(1.0).unwrap()),
        ])
        .unwrap();
        assert_eq!(
            dumps(&v, CANONICAL).unwrap(),
            "{\"a\":[1,null,true],\"b\":1e-05,\"f\":1.0,\"é\":\"tab\\there \\\"q\\\" \\u0001\"}"
        );
        assert_eq!(
            dumps(&v, CANONICAL_ASCII).unwrap(),
            "{\"a\":[1,null,true],\"b\":1e-05,\"f\":1.0,\"\\u00e9\":\"tab\\there \\\"q\\\" \\u0001\"}"
        );
        assert!(obj([("k", Value::Null), ("k", Value::Null)]).is_err());
        assert!(float(f64::NAN).is_err() && float(f64::INFINITY).is_err());
    }

    #[test]
    fn canonical_is_compact_sorted_and_keeps_non_ascii() {
        let v = json!({"b": [1, 2.5, "é\n"], "a": {"z": null, "y": true}});
        assert_eq!(
            dumps(&v, CANONICAL).unwrap(),
            "{\"a\":{\"y\":true,\"z\":null},\"b\":[1,2.5,\"é\\n\"]}"
        );
    }

    #[test]
    fn sorted_default_spaces_and_escapes_non_ascii_with_surrogates() {
        let v = json!({"k": "é\u{7f}😀", "a": []});
        assert_eq!(
            dumps(&v, SORTED_DEFAULT).unwrap(),
            "{\"a\": [], \"k\": \"\\u00e9\\u007f\\ud83d\\ude00\"}"
        );
    }

    #[test]
    fn control_characters_use_lowercase_four_digit_escapes() {
        let v = json!("\u{01}\u{1f}\u{08}\u{0c}\t\r\"\\");
        assert_eq!(
            dumps(&v, CANONICAL).unwrap(),
            "\"\\u0001\\u001f\\b\\f\\t\\r\\\"\\\\\""
        );
    }

    /// The seam's own contract: integers keep their width and sign, an integral float stays a
    /// float, and a `u64` past `i64::MAX` is written exactly rather than through `f64`.
    #[test]
    fn the_conversion_keeps_integers_integers_and_floats_floats() {
        let v = json!({
            "neg": -7,
            "u": u64::MAX,
            "i": i64::MIN,
            "whole_float": float(3.0).unwrap(),
            "nested": [[], {}, [float(-0.0).unwrap()]],
        });
        assert_eq!(
            dumps(&v, CANONICAL).unwrap(),
            "{\"i\":-9223372036854775808,\"neg\":-7,\"nested\":[[],{},[-0.0]],\"u\":18446744073709551615,\"whole_float\":3.0}"
        );
    }

    /// `from_ojas` is `to_ojas`'s inverse: a round trip dumps to the same bytes, an integer
    /// stays an integer, an integral float stays a float, and an ojas object with a key twice
    /// is refused rather than collapsed.
    #[test]
    fn from_ojas_inverts_to_ojas_and_refuses_a_repeated_key() {
        let v = json!({
            "neg": -7,
            "u": u64::MAX,
            "whole_float": float(3.0).unwrap(),
            "tiny": float(1e-5).unwrap(),
            "nested": [[], {}, [float(-0.0).unwrap(), null, true, "é"]],
        });
        let back = from_ojas(&to_ojas(&v).unwrap()).unwrap();
        assert_eq!(back, v);
        assert_eq!(
            dumps(&back, CANONICAL).unwrap(),
            dumps(&v, CANONICAL).unwrap()
        );
        assert!(back["whole_float"].is_f64() && back["neg"].is_i64() && back["u"].is_u64());

        let twice = JsonValue::Object(vec![
            ("k".into(), JsonValue::Null),
            ("k".into(), JsonValue::Bool(true)),
        ]);
        assert!(matches!(
            from_ojas(&twice),
            Err(PyJsonError::DuplicateKey(_))
        ));
        let inf = JsonValue::Number(JsonNumber::F64(f64::INFINITY));
        assert!(matches!(from_ojas(&inf), Err(PyJsonError::NonFinite(_))));
    }
}
