//! Which tensor names are the span pointer head's, and how a set of them is spelled. This is the one
//! rule both readers apply: the checkpoint export (a trainer checkpoint's host entries,
//! [`crate::checkpoint_export`]) and qd-train's span-head init loader (`ft_data::load_span_head`,
//! which delegates here because qd-train depends on this crate and not the other way round).
//!
//! The head's parameters carry torch's names, [`PARAMETER_NAMES`] (the `state_dict` keys of
//! `SpanPointerHead`). A tensor is a span-head tensor in one of two spellings:
//!
//! * **bare**, exactly one of [`PARAMETER_NAMES`]. qd-train's `HostSpanHead` registers its host
//!   entries this way, so this is what a trainer checkpoint's `host.f32` holds;
//! * **prefixed**, [`SPAN_HEAD_PREFIX`] followed by a non-empty name (`span_head.<n>`), as a
//!   release and an averaged checkpoint spell it.
//!
//! A set of span-head tensors uses one spelling throughout. Two things are refused, each with the
//! entry named: a set that mixes the spellings, and two names that are the same parameter once
//! the prefix is removed. A bare name outside [`PARAMETER_NAMES`] is not a span-head tensor at
//! all; each caller decides what to do with names that are not.

/// The prefix of a span-head tensor's name in a release or an averaged checkpoint.
pub const SPAN_HEAD_PREFIX: &str = "span_head.";

/// torch's names for the head's parameters, in its registration order (the `state_dict` keys of
/// `SpanPointerHead`). qd-train's `span_head::PARAMETER_NAMES` is this constant.
pub const PARAMETER_NAMES: [&str; 4] = [
    "start_proj.weight",
    "end_proj.weight",
    "abstain_start",
    "abstain_end",
];

/// How a span-head tensor's name is spelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spelling {
    /// One of [`PARAMETER_NAMES`], as is.
    Bare,
    /// [`SPAN_HEAD_PREFIX`] and then a name.
    Prefixed,
}

impl Spelling {
    fn describe(self) -> &'static str {
        match self {
            Self::Bare => "bare",
            Self::Prefixed => "under 'span_head.'",
        }
    }
}

/// The span-head parameter `name` stands for, with its spelling. Returns `None` when `name` is
/// not a span-head tensor: a bare name outside [`PARAMETER_NAMES`], or the prefix with nothing
/// after it. A prefixed name's remainder is returned as found; which remainders are acceptable is
/// the caller's check (the loader wants exactly [`PARAMETER_NAMES`]).
pub fn classify(name: &str) -> Option<(Spelling, &str)> {
    if let Some(rest) = name.strip_prefix(SPAN_HEAD_PREFIX) {
        return (!rest.is_empty()).then_some((Spelling::Prefixed, rest));
    }
    PARAMETER_NAMES
        .contains(&name)
        .then_some((Spelling::Bare, name))
}

/// The span-head tensors among `names`, in order, with the spelling they share and each one's
/// unprefixed name. Names that are not span-head tensors ([`classify`] gives `None`) are
/// skipped. Returns `Ok(None)` when there are no span-head tensors. Refused, with the entry named:
/// a name that repeats a parameter already seen (after the prefix is removed), and a name spelled
/// differently from the first one.
pub fn span_head_set<'a>(
    names: impl IntoIterator<Item = &'a str>,
) -> Result<Option<(Spelling, Vec<&'a str>)>, String> {
    let mut first: Option<(&str, Spelling)> = None;
    let mut seen: Vec<(&str, &str)> = Vec::new();
    for name in names {
        let Some((spelling, param)) = classify(name) else {
            continue;
        };
        if let Some((_, earlier)) = seen.iter().find(|(p, _)| *p == param) {
            return Err(format!(
                "span-head entry {name:?} is the parameter {param:?} again (already as \
                 {earlier:?})"
            ));
        }
        match first {
            None => first = Some((name, spelling)),
            Some((head, s)) if s != spelling => {
                return Err(format!(
                    "span-head entry {name:?} is spelled {} but {head:?} is spelled {}: a set of \
                     span-head tensors is all bare or all under 'span_head.'",
                    spelling.describe(),
                    s.describe()
                ));
            }
            Some(_) => {}
        }
        seen.push((param, name));
    }
    Ok(first.map(|(_, s)| (s, seen.into_iter().map(|(p, _)| p).collect())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_names_are_exactly_the_parameter_names() {
        for n in PARAMETER_NAMES {
            assert_eq!(classify(n), Some((Spelling::Bare, n)));
        }
        for n in ["start_proj.bias", "d17.delta", "abstain", "", "span_head."] {
            assert_eq!(classify(n), None, "{n:?}");
        }
        assert_eq!(
            classify("span_head.start"),
            Some((Spelling::Prefixed, "start"))
        );
    }

    #[test]
    fn an_all_bare_and_an_all_prefixed_set_are_read_alike() {
        let bare = span_head_set(["d17.delta", "start_proj.weight", "abstain_end"]).unwrap();
        let pre = span_head_set([
            "span_head.start_proj.weight",
            "d17.delta",
            "span_head.abstain_end",
        ])
        .unwrap();
        assert_eq!(
            bare,
            Some((Spelling::Bare, vec!["start_proj.weight", "abstain_end"]))
        );
        assert_eq!(
            pre,
            Some((Spelling::Prefixed, vec!["start_proj.weight", "abstain_end"]))
        );
        assert_eq!(span_head_set(["d17.delta", "other"]).unwrap(), None);
        assert_eq!(span_head_set([]).unwrap(), None);
    }

    #[test]
    fn a_mixed_set_is_refused_naming_the_entry() {
        let e = span_head_set(["span_head.start_proj.weight", "end_proj.weight"]).unwrap_err();
        assert!(e.contains("\"end_proj.weight\" is spelled bare"), "{e}");
        assert!(e.contains("span_head.start_proj.weight"), "{e}");
        let e = span_head_set(["abstain_start", "span_head.x"]).unwrap_err();
        assert!(
            e.contains("\"span_head.x\" is spelled under 'span_head.'"),
            "{e}"
        );
    }

    #[test]
    fn a_parameter_twice_after_the_prefix_is_removed_is_refused() {
        let e = span_head_set(["start_proj.weight", "span_head.start_proj.weight"]).unwrap_err();
        assert!(
            e.contains(
                "\"span_head.start_proj.weight\" is the parameter \"start_proj.weight\" again"
            ),
            "{e}"
        );
        let e = span_head_set(["abstain_end", "abstain_end"]).unwrap_err();
        assert!(e.contains("again (already as \"abstain_end\")"), "{e}");
    }
}
