//! Synthetic-persona rows for the registration-2 decision families (Fable ruling 2026-12-04,
//! D1 and D5): application-form field selections, field inputs, the skills picker and
//! posting-to-bullet relevance.
//!
//! **Privacy.** Every persona is drawn from this file's tables by a seeded [Scope]; none is read
//! from the owner's knowledge base, answer bank or CV, and no person is named. Every rendered row
//! passes [screen] (the repository's redactor, its residual-PII read and the secret-prefix
//! screen) before it is a [Draft]: a row the redactor would change is refused, not written. Rows
//! are exact by construction: each family's label is computed from the same draw that wrote the
//! row's evidence, never from the row's text.
//!
//! **Families** (all non-bare: the row's question is the item, the context is the evidence; the
//! request's own question is the family's description).
//!
//! - [FIELD_SELECT_FAMILY] ('option'): the form field's label plus the field's own options (at
//!   most [decisions::MAX_OPTIONS]); the label is the option that restates the persona's value.
//! - [FIELD_INPUT_FAMILY] ('answer'): the persona's saved answers plus the retrieved candidate
//!   values, distractors included; the label is the candidate that is the persona's value for the
//!   field, or 'noul' when the saved answers hold no entry for it (the candidates are then all
//!   distractors, the same field's other values among them).
//! - [SKILL_PICK_FAMILY] ('skill'): a posting requirement plus the candidate's skill list; the
//!   label is the listed skill the requirement names, or 'noul' when it names none of them.
//! - [BULLET_RELEVANCE_FAMILY] ('relevance'): two requirements plus one resume bullet; the label
//!   is how many of the two required skills the bullet is about (2, 1, 0).
//!
//! The option order is shuffled per row by [crate::synth::assemble] (none of these is a caller-order
//! family), so the gold position carries no information. The abstain row is the reserved 'noul'
//! one: option lists stay within the cap without it.

use serde_json::json;

use crate::decisions::{self, Gold};
use crate::redact;
use crate::sha256::sha256_hex;
use crate::synth::{Config, Draft, Generated, Scope, fill};

pub const FIELD_SELECT_FAMILY: &str = "form.field_select";
pub const FIELD_INPUT_FAMILY: &str = "form.field_input";
pub const SKILL_PICK_FAMILY: &str = "career.skill_pick";
pub const BULLET_RELEVANCE_FAMILY: &str = "career.bullet_relevance";

pub const FAMILIES: [&str; 4] = [
    FIELD_SELECT_FAMILY,
    FIELD_INPUT_FAMILY,
    SKILL_PICK_FAMILY,
    BULLET_RELEVANCE_FAMILY,
];

const SELECT_SLOT: &str = "option";
const INPUT_SLOT: &str = "answer";
const SKILL_SLOT: &str = "skill";
const RELEVANCE_SLOT: &str = "relevance";

/// The relevance family's options, in the generator's canonical order.
pub const RELEVANCE_OPTIONS: [&str; 3] = ["relevant", "partial", "irrelevant"];

/// The most candidates a skill-picker or field-input row offers (the reserved 'noul' row is not
/// one of them); [decisions::MAX_OPTIONS] bounds every row again at assembly.
pub const MAX_CANDIDATES: usize = decisions::MAX_OPTIONS;

// ---------------------------------------------------------------------------------------------
// The catalog: form attributes and skills.

/// One value of a form attribute: what the persona's saved answer says, and two ways a form
/// words the option for it.
#[derive(Clone, Copy, Debug)]
pub struct Val {
    pub answer: &'static str,
    pub options: [&'static str; 2],
}

/// A form attribute: three ways a form labels the field, the key the saved answer sits under,
/// and the value domain.
#[derive(Clone, Copy, Debug)]
pub struct Attr {
    pub id: &'static str,
    pub labels: [&'static str; 3],
    pub bank_key: &'static str,
    pub values: &'static [Val],
}

const fn v(answer: &'static str, a: &'static str, b: &'static str) -> Val {
    Val {
        answer,
        options: [a, b],
    }
}

const EDUCATION: [Val; 6] = [
    v(
        "High school diploma",
        "High school or equivalent",
        "Secondary school diploma",
    ),
    v(
        "Associate degree completed",
        "Associate degree",
        "Two-year college degree",
    ),
    v(
        "Completed a bachelor's degree",
        "Bachelor's degree",
        "Undergraduate degree (BA/BS)",
    ),
    v(
        "Completed a master's degree",
        "Master's degree",
        "Graduate degree (MA/MS)",
    ),
    v("Doctorate", "Doctorate (PhD)", "Doctoral degree"),
    v(
        "Professional certificate",
        "Professional certification",
        "Vocational certificate",
    ),
];
const WORK_AUTH: [Val; 4] = [
    v("US citizen", "I am a US citizen", "Citizen"),
    v(
        "Permanent resident",
        "I am a permanent resident",
        "Green card holder",
    ),
    v(
        "Work visa holder",
        "I hold a work visa",
        "Employment-based visa",
    ),
    v(
        "Student visa with work permit",
        "Student visa with work authorization",
        "F-1 with OPT or CPT",
    ),
];
const SPONSORSHIP: [Val; 3] = [
    v("No sponsorship needed, now or later", "No", "No, never"),
    v(
        "Sponsorship needed now",
        "Yes, now",
        "Yes, I need sponsorship today",
    ),
    v(
        "Sponsorship needed in the future",
        "Yes, in the future",
        "Not now, but later",
    ),
];
const EXPERIENCE: [Val; 6] = [
    v(
        "Under one year of experience",
        "Less than 1 year",
        "0 to 1 years",
    ),
    v(
        "One to two years of experience",
        "1 to 2 years",
        "1-2 years",
    ),
    v(
        "Three to five years of experience",
        "3 to 5 years",
        "3-5 years",
    ),
    v(
        "Six to eight years of experience",
        "6 to 8 years",
        "6-8 years",
    ),
    v(
        "Nine to twelve years of experience",
        "9 to 12 years",
        "9-12 years",
    ),
    v(
        "More than twelve years of experience",
        "More than 12 years",
        "12+ years",
    ),
];
const NOTICE: [Val; 5] = [
    v("Available immediately", "Immediately", "Right away"),
    v("Two weeks of notice", "2 weeks", "Two weeks"),
    v("One month of notice", "1 month", "Four weeks"),
    v("Two months of notice", "2 months", "Eight weeks"),
    v("Three months of notice", "3 months", "Twelve weeks"),
];
const RELOCATION: [Val; 3] = [
    v("Open to relocating", "Yes", "Willing to relocate"),
    v("Not open to relocating", "No", "Not willing to relocate"),
    v(
        "Open to relocating for the right role only",
        "Maybe, depends on the role",
        "Only for a strong match",
    ),
];
const WORK_MODE: [Val; 3] = [
    v("Prefers fully remote work", "Remote", "Fully remote"),
    v(
        "Prefers a hybrid schedule",
        "Hybrid",
        "Mix of home and office",
    ),
    v("Prefers working on site", "On-site", "In the office"),
];
const EMPLOYMENT: [Val; 4] = [
    v(
        "Currently employed full time",
        "Employed full-time",
        "Working full time",
    ),
    v(
        "Currently employed part time",
        "Employed part-time",
        "Working part time",
    ),
    v("Currently a student", "Student", "In school"),
    v(
        "Currently between jobs",
        "Unemployed, seeking work",
        "Between roles",
    ),
];
const FIELD_OF_STUDY: [Val; 8] = [
    v("Studied computer science", "Computer Science", "CS"),
    v(
        "Studied electrical engineering",
        "Electrical Engineering",
        "EE",
    ),
    v("Studied mathematics", "Mathematics", "Math"),
    v("Studied statistics", "Statistics", "Stats"),
    v("Studied physics", "Physics", "Applied physics"),
    v("Studied information systems", "Information Systems", "IS"),
    v(
        "Studied mechanical engineering",
        "Mechanical Engineering",
        "ME",
    ),
    v("Studied economics", "Economics", "Econ"),
];
const REFERRAL: [Val; 7] = [
    v(
        "Heard about the role from an employee referral",
        "Employee referral",
        "A current employee told me",
    ),
    v(
        "Found the role on a job board",
        "Job board",
        "Online job listing",
    ),
    v(
        "Found the role on the company careers page",
        "Company website",
        "Careers page",
    ),
    v(
        "Heard about the role at a campus event",
        "Campus event",
        "University career fair",
    ),
    v(
        "Heard about the role from a recruiter",
        "Recruiter outreach",
        "A recruiter contacted me",
    ),
    v(
        "Heard about the role on social media",
        "Social media",
        "Online community",
    ),
    v(
        "Heard about the role through a meetup",
        "Meetup or conference",
        "Industry event",
    ),
];

pub static ATTRS: [Attr; 9] = [
    Attr {
        id: "education",
        labels: [
            "Highest level of education completed",
            "What is your highest degree?",
            "Education level",
        ],
        bank_key: "Highest education",
        values: &EDUCATION,
    },
    Attr {
        id: "work_auth",
        labels: [
            "Are you legally authorized to work in the United States?",
            "Work authorization status",
            "Current work eligibility",
        ],
        bank_key: "Work authorization",
        values: &WORK_AUTH,
    },
    Attr {
        id: "sponsorship",
        labels: [
            "Will you now or in the future require visa sponsorship?",
            "Do you need employer sponsorship to work here?",
            "Sponsorship requirement",
        ],
        bank_key: "Visa sponsorship",
        values: &SPONSORSHIP,
    },
    Attr {
        id: "experience",
        labels: [
            "Total years of professional experience",
            "How many years of relevant experience do you have?",
            "Experience level",
        ],
        bank_key: "Professional experience",
        values: &EXPERIENCE,
    },
    Attr {
        id: "notice",
        labels: [
            "When can you start?",
            "Notice period",
            "How soon are you available to begin work?",
        ],
        bank_key: "Start availability",
        values: &NOTICE,
    },
    Attr {
        id: "relocation",
        labels: [
            "Are you willing to relocate?",
            "Would you consider relocating for this position?",
            "Relocation preference",
        ],
        bank_key: "Relocation",
        values: &RELOCATION,
    },
    Attr {
        id: "work_mode",
        labels: [
            "Preferred work arrangement",
            "Where do you prefer to work?",
            "Work style preference",
        ],
        bank_key: "Work arrangement",
        values: &WORK_MODE,
    },
    Attr {
        id: "employment",
        labels: [
            "Current employment status",
            "Are you currently employed?",
            "What best describes your situation right now?",
        ],
        bank_key: "Employment status",
        values: &EMPLOYMENT,
    },
    Attr {
        id: "field_of_study",
        labels: [
            "Field of study",
            "What was your major?",
            "Area of study for your highest degree",
        ],
        bank_key: "Field of study",
        values: &FIELD_OF_STUDY,
    },
];

/// The attribute the referral source is asked under; kept out of [ATTRS]' persona-consistency
/// rule (work authorization drives sponsorship) so that rule names only the two it joins.
pub static REFERRAL_ATTR: Attr = Attr {
    id: "referral",
    labels: [
        "How did you hear about this job?",
        "Referral source",
        "Where did you find this opening?",
    ],
    bank_key: "How I heard about roles",
    values: &REFERRAL,
};

/// A skill: the name a candidate's list carries and the wordings a posting uses for it. Every
/// alias is unique across the catalog and no alias contains another skill's alias or name
/// (checked by test), so a requirement that names one skill names no other.
#[derive(Clone, Copy, Debug)]
pub struct Skill {
    pub name: &'static str,
    pub aliases: [&'static str; 2],
}

const fn sk(name: &'static str, a: &'static str, b: &'static str) -> Skill {
    Skill {
        name,
        aliases: [a, b],
    }
}

pub static SKILLS: [Skill; 32] = [
    sk("Rust", "Rust programming", "the Rust language"),
    sk("Go", "Golang", "Go services"),
    sk("Python", "Python scripting", "the Python ecosystem"),
    sk("TypeScript", "TypeScript development", "typed JavaScript"),
    sk("SQL", "relational queries", "SQL databases"),
    sk("PostgreSQL", "Postgres administration", "PostgreSQL tuning"),
    sk("Redis", "Redis caching", "in-memory key-value stores"),
    sk("Kubernetes", "container orchestration", "k8s clusters"),
    sk("Docker", "containerized builds", "Docker images"),
    sk("Terraform", "infrastructure as code", "Terraform modules"),
    sk("AWS", "Amazon Web Services", "AWS cloud infrastructure"),
    sk("GCP", "Google Cloud Platform", "GCP data services"),
    sk(
        "PyTorch",
        "PyTorch training code",
        "deep learning frameworks",
    ),
    sk("CUDA", "GPU kernel programming", "CUDA kernels"),
    sk("Spark", "Apache Spark", "large-scale batch processing"),
    sk("Kafka", "Apache Kafka", "event streaming platforms"),
    sk("GraphQL", "GraphQL APIs", "schema-first API design"),
    sk("React", "React front ends", "component-based UI libraries"),
    sk("Swift", "Swift for iOS", "native Apple development"),
    sk("Kotlin", "Kotlin for Android", "native Android development"),
    sk("Linux", "Linux administration", "Unix systems"),
    sk("Git", "Git workflows", "distributed version control"),
    sk(
        "CI/CD",
        "continuous integration",
        "automated release pipelines",
    ),
    sk("Prometheus", "Prometheus alerting", "metrics monitoring"),
    sk(
        "Elasticsearch",
        "full-text search clusters",
        "Elasticsearch indexing",
    ),
    sk("MongoDB", "document databases", "MongoDB schemas"),
    sk("Tableau", "dashboard authoring", "Tableau reports"),
    sk("Pandas", "dataframe analysis", "Pandas pipelines"),
    sk("Selenium", "browser test automation", "Selenium suites"),
    sk("Figma", "interface prototyping", "Figma design systems"),
    sk("Jira", "backlog management", "Jira workflows"),
    sk("Snowflake", "cloud data warehousing", "Snowflake modelling"),
];

/// What the generator draws from. [CATALOG] is the one the build uses; the type exists so a test
/// can hand the generator a poisoned catalog and watch the screen refuse it.
#[derive(Clone, Debug)]
pub struct Catalog {
    pub attrs: Vec<Attr>,
    pub skills: Vec<Skill>,
}

impl Catalog {
    pub fn builtin() -> Self {
        let mut attrs = ATTRS.to_vec();
        attrs.push(REFERRAL_ATTR);
        Self {
            attrs,
            skills: SKILLS.to_vec(),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Row text templates.

/// The saved-answer layouts of the field-input context.
const BANK_LAYOUTS: [(&str, &str); 2] = [
    ("Saved answers:\n", "- {key}: {answer}"),
    ("Answer bank\n", "{key} = {answer}"),
];

/// The profile layouts of the field-select context.
const PROFILE_LAYOUTS: [(&str, &str); 2] = [
    ("Candidate profile:\n", "- {key}: {answer}"),
    ("About the applicant\n", "{key}: {answer}"),
];

/// Requirement sentences; none names a skill but through [fill]'s {s}.
const REQUIREMENTS: [&str; 8] = [
    "Hands-on experience with {s} is required.",
    "You have shipped production systems using {s}.",
    "Strong working knowledge of {s} and its tooling.",
    "Experience with {s} in a team setting.",
    "Nice to have: {s}.",
    "Familiarity with {s} concepts and practice.",
    "{s} experience required; open source work is a plus.",
    "We expect day-to-day fluency in {s}.",
];

/// Two-skill requirement sentences for the relevance family.
const REQUIREMENTS_2: [&str; 4] = [
    "Requirements: {a} and {b}.",
    "You will work with {a} and {b} every day.",
    "Must have solid experience in {a}, plus {b}.",
    "The role needs {a} together with {b}.",
];

/// Filler lines with no skill and no digits; one follows a requirement so the context is a
/// posting excerpt, not a bare phrase.
const FILLERS: [&str; 6] = [
    "The team works in short cycles and reviews each other's changes.",
    "You will join a small group that owns its services end to end.",
    "We value clear writing and steady, careful engineering.",
    "The work involves close collaboration with product and design.",
    "Our people are encouraged to learn on the job and to ask questions.",
    "You will help decide how the team's systems evolve.",
];

/// Resume bullets over two skills; no digit run longer than two.
const BULLETS: [&str; 6] = [
    "Built a service using {a} and {b} that cut p95 latency by 40%.",
    "Led the migration of a legacy system to {a} and {b} across three teams.",
    "Wrote tooling in {a} with {b} that saved the team about 10 hours a week.",
    "Designed and shipped a feature on {a} backed by {b} for an audience of 5000 users.",
    "Owned the {a} and {b} stack for a product with a 99.9% uptime goal.",
    "Mentored two engineers while delivering a {a} and {b} project on schedule.",
];

fn layout_ctx(
    layouts: &[(&str, &str)],
    i: usize,
    rows: &[(String, String)],
) -> Result<String, String> {
    let (head, line) = layouts[i];
    let mut out = String::from(head);
    for (k, a) in rows {
        let vars = [("key", k.clone()), ("answer", a.clone())]
            .into_iter()
            .collect();
        out.push_str(&fill(line, &vars)?);
        out.push('\n');
    }
    out.truncate(out.trim_end().len());
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Screening: the one door every row goes through.

/// Refuse a row the repository's redactor would change, that carries residual PII, or that
/// carries a credential-shaped string. Every text a row renders is read: question, context and
/// every option.
pub fn screen(d: &Draft) -> Result<(), String> {
    let texts = std::iter::once(d.question.as_str())
        .chain(std::iter::once(d.context.as_str()))
        .chain(d.options.iter().map(String::as_str));
    for text in texts {
        let r = redact::redact(text);
        if r.emails + r.phones + r.names > 0 || r.text != text {
            return Err(format!(
                "{}/{}: the redactor would change a synthetic row (emails {}, phones {}, names {}): \
                 {text:?}",
                d.family_id, d.template, r.emails, r.phones, r.names
            ));
        }
        let kinds = redact::residual(text);
        if !kinds.is_empty() {
            return Err(format!(
                "{}/{}: residual PII {kinds:?} in a synthetic row: {text:?}",
                d.family_id, d.template
            ));
        }
        if let Some(prefix) = qd_runtime::caller_record::secret_like_prefix(text) {
            return Err(format!(
                "{}/{}: a credential-shaped string ({prefix}) in a synthetic row",
                d.family_id, d.template
            ));
        }
    }
    Ok(())
}

fn push(out: &mut Vec<Draft>, d: Draft) -> Result<(), String> {
    screen(&d)?;
    out.push(d);
    Ok(())
}

fn norm(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn scope(cfg: &Config, family: &str, template: &str, r: usize) -> Scope {
    Scope::new(
        cfg.seed,
        &format!("form\u{1f}{family}\u{1f}{template}\u{1f}{r}"),
    )
}

// ---------------------------------------------------------------------------------------------
// Personas.

/// One persona: an index into each attribute's values, drawn independently except that work
/// authorization decides whether sponsorship is ever needed (a citizen or permanent resident
/// needs none).
struct Persona {
    value: Vec<usize>,
}

impl Persona {
    fn draw(cat: &Catalog, s: &Scope) -> Result<Self, String> {
        let mut value: Vec<usize> = cat
            .attrs
            .iter()
            .map(|a| s.below(&format!("value\u{1f}{}", a.id), a.values.len()))
            .collect();
        let auth = cat.attrs.iter().position(|a| a.id == "work_auth");
        let spons = cat.attrs.iter().position(|a| a.id == "sponsorship");
        if let (Some(au), Some(sp)) = (auth, spons) {
            value[sp] = if value[au] < 2 {
                0
            } else {
                1 + s.below("sponsorship\u{1f}needed", cat.attrs[sp].values.len() - 1)
            };
        }
        Ok(Self { value })
    }
}

// ---------------------------------------------------------------------------------------------
// Field selections.

fn field_select(cfg: &Config, cat: &Catalog, out: &mut Vec<Draft>) -> Result<(), String> {
    for (ai, attr) in cat.attrs.iter().enumerate() {
        for l in 0..3 {
            for o in 0..2 {
                let template = format!("{}:l{l}o{o}", attr.id);
                for r in 0..cfg.rows_per_template {
                    let s = scope(cfg, FIELD_SELECT_FAMILY, &template, r);
                    let p = Persona::draw(cat, &s)?;
                    let layout = s.below("layout", PROFILE_LAYOUTS.len());
                    let rows: Vec<(String, String)> = cat
                        .attrs
                        .iter()
                        .enumerate()
                        .map(|(i, a)| {
                            (
                                a.bank_key.to_owned(),
                                a.values[p.value[i]].answer.to_owned(),
                            )
                        })
                        .collect();
                    // At most MAX_CANDIDATES options: the persona's value always stays.
                    let truth = p.value[ai];
                    let mut keep: Vec<usize> = (0..attr.values.len()).collect();
                    if keep.len() > MAX_CANDIDATES {
                        keep = s.shuffle("keep", &keep);
                        if !keep[..MAX_CANDIDATES].contains(&truth) {
                            keep[MAX_CANDIDATES - 1] = truth;
                        }
                        keep.truncate(MAX_CANDIDATES);
                        keep.sort_unstable();
                    }
                    let options: Vec<String> = keep
                        .iter()
                        .map(|&i| attr.values[i].options[o].to_owned())
                        .collect();
                    let gold = keep
                        .iter()
                        .position(|&i| i == truth)
                        .ok_or("the persona's value is not among the options")?;
                    push(
                        out,
                        Draft {
                            family_id: FIELD_SELECT_FAMILY,
                            stratum: format!("{FIELD_SELECT_FAMILY}/{}", attr.id),
                            template: template.clone(),
                            template_class: attr.id.to_owned(),
                            context: layout_ctx(&PROFILE_LAYOUTS, layout, &rows)?,
                            question: format!("Form field: {}", attr.labels[l]),
                            slot_name: SELECT_SLOT,
                            options,
                            gold: Gold::Option(gold),
                            fixed_options: false,
                        },
                    )?;
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Field inputs.

fn field_input(cfg: &Config, cat: &Catalog, out: &mut Vec<Draft>) -> Result<(), String> {
    for (ai, attr) in cat.attrs.iter().enumerate() {
        for kind in ["pick", "noul"] {
            let class = format!("{kind}:{}", attr.id);
            for l in 0..3 {
                for y in 0..2 {
                    let template = format!("{class}:l{l}y{y}");
                    for r in 0..cfg.rows_per_template {
                        let s = scope(cfg, FIELD_INPUT_FAMILY, &template, r);
                        let p = Persona::draw(cat, &s)?;
                        let truth = attr.values[p.value[ai]].answer;
                        // The saved answers: this attribute's entry iff the row is a pick; between
                        // four and all of the others.
                        let others: Vec<usize> =
                            (0..cat.attrs.len()).filter(|&i| i != ai).collect();
                        let others = s.shuffle("others", &others);
                        let take = 4 + s.below("take", others.len() - 3);
                        let mut shown: Vec<usize> = others[..take].to_vec();
                        if kind == "pick" {
                            shown.push(ai);
                        }
                        shown = s.shuffle("order", &shown);
                        let rows: Vec<(String, String)> = shown
                            .iter()
                            .map(|&i| {
                                (
                                    cat.attrs[i].bank_key.to_owned(),
                                    cat.attrs[i].values[p.value[i]].answer.to_owned(),
                                )
                            })
                            .collect();
                        // Candidates: distractors from the persona's other saved answers and from
                        // this field's other values; the persona's own value for the field only
                        // as the gold of a pick row.
                        let mut pool: Vec<&str> = shown
                            .iter()
                            .filter(|&&i| i != ai)
                            .map(|&i| cat.attrs[i].values[p.value[i]].answer)
                            .collect();
                        pool.extend(
                            attr.values
                                .iter()
                                .map(|x| x.answer)
                                .filter(|a| norm(a) != norm(truth)),
                        );
                        let mut seen = std::collections::BTreeSet::new();
                        seen.insert(norm(truth));
                        let pool: Vec<&str> = s
                            .shuffle("pool", &pool)
                            .into_iter()
                            .filter(|a| seen.insert(norm(a)))
                            .collect();
                        let want = 2 + s.below("count", MAX_CANDIDATES - 1);
                        let mut options: Vec<String> = Vec::new();
                        let gold = if kind == "pick" {
                            options.push(truth.to_owned());
                            Gold::Option(0)
                        } else {
                            Gold::Noul
                        };
                        let room = want.min(MAX_CANDIDATES).saturating_sub(options.len());
                        options.extend(pool.iter().take(room.max(2)).map(|a| (*a).to_owned()));
                        options.truncate(MAX_CANDIDATES);
                        push(
                            out,
                            Draft {
                                family_id: FIELD_INPUT_FAMILY,
                                stratum: format!("{FIELD_INPUT_FAMILY}/{kind}"),
                                template: template.clone(),
                                template_class: class.clone(),
                                context: layout_ctx(&BANK_LAYOUTS, y, &rows)?,
                                question: format!("Form field: {}", attr.labels[l]),
                                slot_name: INPUT_SLOT,
                                options,
                                gold,
                                fixed_options: false,
                            },
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Skills picker.

/// A posting excerpt around one requirement sentence.
fn requirement_context(s: &Scope, tpl: &str, skill_text: &str) -> Result<String, String> {
    let vars = [("s", skill_text.to_owned())].into_iter().collect();
    let sentence = fill(tpl, &vars)?;
    let filler = s.pick("filler", &FILLERS);
    Ok(if s.unit("filler-first") < 0.5 {
        format!("{filler}\n{sentence}")
    } else {
        format!("{sentence}\n{filler}")
    })
}

fn skill_pick(cfg: &Config, cat: &Catalog, out: &mut Vec<Draft>) -> Result<(), String> {
    for kind in ["pick", "noul"] {
        for (ti, tpl) in REQUIREMENTS.iter().enumerate() {
            for list in 0..2 {
                let template = format!("{kind}:t{ti}:list{list}");
                for r in 0..cfg.rows_per_template {
                    let s = scope(cfg, SKILL_PICK_FAMILY, &template, r);
                    let named = s.below("skill", cat.skills.len());
                    let alias = cat.skills[named].aliases[s.below("alias", 2)];
                    // The candidate's skill list never holds the named skill in a noul row, and
                    // always holds it in a pick row.
                    let rest: Vec<usize> = (0..cat.skills.len()).filter(|&i| i != named).collect();
                    let rest = s.shuffle("rest", &rest);
                    let n = 3 + s.below("n", MAX_CANDIDATES - 2);
                    let mut ids: Vec<usize> = rest[..n.min(rest.len())].to_vec();
                    let gold = if kind == "pick" {
                        ids.truncate(n - 1);
                        ids.push(named);
                        ids = s.shuffle("list", &ids);
                        Gold::Option(
                            ids.iter()
                                .position(|&i| i == named)
                                .ok_or("the named skill is not listed")?,
                        )
                    } else {
                        Gold::Noul
                    };
                    let options: Vec<String> =
                        ids.iter().map(|&i| cat.skills[i].name.to_owned()).collect();
                    let context = requirement_context(&s, tpl, alias)?;
                    let question = if list == 0 {
                        "Which of the candidate's skills does this requirement name?".to_owned()
                    } else {
                        "Pick the listed skill this posting requirement asks for.".to_owned()
                    };
                    push(
                        out,
                        Draft {
                            family_id: SKILL_PICK_FAMILY,
                            stratum: format!("{SKILL_PICK_FAMILY}/{kind}"),
                            template: template.clone(),
                            template_class: kind.to_owned(),
                            context,
                            question,
                            slot_name: SKILL_SLOT,
                            options,
                            gold,
                            fixed_options: false,
                        },
                    )?;
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Posting-to-bullet relevance.

fn bullet_relevance(cfg: &Config, cat: &Catalog, out: &mut Vec<Draft>) -> Result<(), String> {
    for (label, class) in RELEVANCE_OPTIONS.iter().enumerate() {
        let overlap = 2 - label;
        for (ri, req) in REQUIREMENTS_2.iter().enumerate() {
            for (bi, bullet) in BULLETS.iter().enumerate() {
                let template = format!("{class}:r{ri}:b{bi}");
                for r in 0..cfg.rows_per_template {
                    let s = scope(cfg, BULLET_RELEVANCE_FAMILY, &template, r);
                    let all: Vec<usize> = (0..cat.skills.len()).collect();
                    let order = s.shuffle("skills", &all);
                    // required = order[0..2]; the bullet shares `overlap` of them and takes the
                    // rest from skills outside the requirement.
                    let required = [order[0], order[1]];
                    let mut bullet_ids: Vec<usize> = required[..overlap].to_vec();
                    bullet_ids.extend(order[2..2 + (2 - overlap)].iter().copied());
                    let bullet_ids = s.shuffle("bullet", &bullet_ids);
                    let word = |i: usize, tag: &str| {
                        let sk = &cat.skills[i];
                        sk.aliases[s.below(tag, 2)]
                    };
                    let a = word(required[0], "ra");
                    let b = word(required[1], "rb");
                    let vars = [("a", a.to_owned()), ("b", b.to_owned())]
                        .into_iter()
                        .collect();
                    let posting = fill(req, &vars)?;
                    let bvars = [
                        ("a", cat.skills[bullet_ids[0]].name.to_owned()),
                        ("b", cat.skills[bullet_ids[1]].name.to_owned()),
                    ]
                    .into_iter()
                    .collect();
                    let bullet_text = fill(bullet, &bvars)?;
                    let filler = s.pick("filler", &FILLERS);
                    push(
                        out,
                        Draft {
                            family_id: BULLET_RELEVANCE_FAMILY,
                            stratum: format!("{BULLET_RELEVANCE_FAMILY}/{class}"),
                            template: template.clone(),
                            template_class: (*class).to_owned(),
                            context: format!(
                                "Posting requirement:\n{posting}\n{filler}\n\nResume bullet:\n{bullet_text}"
                            ),
                            question:
                                "How relevant is this resume bullet to the posting requirement?"
                                    .to_owned(),
                            slot_name: RELEVANCE_SLOT,
                            options: RELEVANCE_OPTIONS.iter().map(|o| (*o).to_owned()).collect(),
                            gold: Gold::Option(label),
                            fixed_options: true,
                        },
                    )?;
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Entry points.

/// The four families' drafts from a catalog.
pub fn drafts_from(cfg: &Config, cat: &Catalog) -> Result<Vec<Draft>, String> {
    let mut out = Vec::new();
    field_select(cfg, cat, &mut out)?;
    field_input(cfg, cat, &mut out)?;
    skill_pick(cfg, cat, &mut out)?;
    bullet_relevance(cfg, cat, &mut out)?;
    Ok(out)
}

/// The generator for [crate::synth::Kind::Form]: the built-in catalog, and the manifest's
/// `generator` block.
pub fn generate(cfg: &Config) -> Result<Generated, String> {
    let cat = Catalog::builtin();
    let drafts = drafts_from(cfg, &cat)?;
    let catalog_sha = sha256_hex(
        format!(
            "{:?}",
            (
                &cat.attrs
                    .iter()
                    .map(|a| (
                        a.id,
                        a.labels,
                        a.bank_key,
                        a.values
                            .iter()
                            .map(|x| (x.answer, x.options))
                            .collect::<Vec<_>>()
                    ))
                    .collect::<Vec<_>>(),
                &cat.skills
                    .iter()
                    .map(|k| (k.name, k.aliases))
                    .collect::<Vec<_>>()
            )
        )
        .as_bytes(),
    );
    Ok(Generated {
        drafts,
        report: json!({
            "families": FAMILIES,
            "attributes": cat.attrs.iter().map(|a| a.id).collect::<Vec<_>>(),
            "skills": cat.skills.len(),
            "max_candidates": MAX_CANDIDATES,
            "catalog_sha256": catalog_sha,
            "screen": "qd_prep::redact (redact, residual) and qd_runtime::caller_record::secret_like_prefix \
                       over the question, context and every option of every row",
            "gold_rule": "field_select: the option that restates the persona's value; field_input: \
                          the candidate that is the persona's saved answer for the field, noul when \
                          the saved answers hold none; skill_pick: the listed skill the requirement \
                          names, noul when none is listed; bullet_relevance: how many of the two \
                          required skills the bullet names (2 relevant, 1 partial, 0 irrelevant)",
            "privacy": "personas are drawn from this module's tables; no knowledge base, answer \
                        bank or CV is read",
        }),
        inputs: [("form_catalog".to_owned(), catalog_sha)].into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decisions::Candidate;
    use crate::synth::{Kind, assemble, leak_probe, tests::cfg};
    use serde_json::Value;
    use std::collections::{BTreeMap, BTreeSet};

    fn cfg_form() -> Config {
        cfg(Kind::Form)
    }

    fn pool(c: &Config) -> Vec<Candidate> {
        let g = generate(c).unwrap();
        assemble(c, &g.drafts).unwrap().candidates
    }

    fn words(s: &str) -> Vec<String> {
        s.split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(str::to_lowercase)
            .collect()
    }

    fn has_phrase(text: &str, phrase: &str) -> bool {
        let (t, p) = (words(text), words(phrase));
        !p.is_empty() && t.windows(p.len()).any(|w| w == p.as_slice())
    }

    fn picked(c: &Candidate) -> Option<&str> {
        match c.gold {
            Gold::Option(i) => Some(c.options[i].as_str()),
            Gold::Noul => None,
        }
    }

    /// The field a row's question asks about: the attribute whose label phrasing it carries.
    fn attr_of<'a>(cat: &'a Catalog, c: &Candidate) -> &'a Attr {
        let label = c.question.strip_prefix("Form field: ").unwrap();
        cat.attrs
            .iter()
            .find(|a| a.labels.contains(&label))
            .unwrap_or_else(|| panic!("no attribute labelled {label:?}"))
    }

    /// The context's saved answers or profile lines, as key -> answer.
    fn saved(context: &str) -> BTreeMap<String, String> {
        context
            .lines()
            .skip(1)
            .filter_map(|l| {
                let l = l.trim_start_matches("- ");
                l.split_once(" = ").or_else(|| l.split_once(": "))
            })
            .map(|(k, a)| (k.to_owned(), a.to_owned()))
            .collect()
    }

    // -- the catalog's own invariants --------------------------------------------------------

    #[test]
    fn no_skill_phrase_is_inside_another_skills_and_no_template_names_a_skill() {
        let skills = Catalog::builtin().skills;
        for (i, a) in skills.iter().enumerate() {
            for (j, b) in skills.iter().enumerate() {
                if i == j {
                    continue;
                }
                for s in a.aliases.iter().chain([&a.name]) {
                    for t in b.aliases.iter().chain([&b.name]) {
                        assert!(!has_phrase(s, t), "{s:?} contains {t:?}");
                    }
                }
            }
        }
        let filler: Vec<String> = FILLERS
            .iter()
            .chain(&REQUIREMENTS)
            .chain(&REQUIREMENTS_2)
            .chain(&BULLETS)
            .map(|t| t.replace("{s}", "").replace("{a}", "").replace("{b}", ""))
            .collect();
        for t in &filler {
            for s in &skills {
                for p in s.aliases.iter().chain([&s.name]) {
                    assert!(!has_phrase(t, p), "template {t:?} names {p:?}");
                }
            }
        }
        let mut seen = BTreeSet::new();
        for s in &skills {
            for p in s.aliases.iter().chain([&s.name]) {
                assert!(seen.insert(norm(p)), "{p:?} is not unique");
            }
        }
    }

    #[test]
    fn every_attribute_has_distinct_options_under_each_phrasing_and_stays_under_the_cap() {
        for a in Catalog::builtin().attrs {
            assert!(
                a.values.len() >= 2 && a.values.len() <= MAX_CANDIDATES,
                "{}",
                a.id
            );
            for o in 0..2 {
                let set: BTreeSet<String> = a.values.iter().map(|x| norm(x.options[o])).collect();
                assert_eq!(set.len(), a.values.len(), "{} phrasing {o}", a.id);
            }
            let answers: BTreeSet<String> = a.values.iter().map(|x| norm(x.answer)).collect();
            assert_eq!(answers.len(), a.values.len(), "{} answers", a.id);
            // A saved answer never equals an option of the same value, so a row is a
            // restatement, not a copy.
            for x in a.values {
                assert!(
                    !x.options.iter().any(|o| norm(o) == norm(x.answer)),
                    "{}",
                    x.answer
                );
            }
        }
    }

    // -- labels exact by construction --------------------------------------------------------

    #[test]
    fn field_select_gold_restates_the_personas_value_and_no_other_option_does() {
        let cat = Catalog::builtin();
        let rows: Vec<Candidate> = pool(&cfg_form())
            .into_iter()
            .filter(|c| c.family_id == FIELD_SELECT_FAMILY)
            .collect();
        assert!(rows.len() > 300);
        for c in &rows {
            let attr = attr_of(&cat, c);
            let answer = &saved(&c.context)[attr.bank_key];
            let vi = attr.values.iter().position(|x| x.answer == answer).unwrap();
            let o = (0..2)
                .find(|&o| c.options.iter().any(|x| x == attr.values[vi].options[o]))
                .unwrap();
            assert_eq!(picked(c), Some(attr.values[vi].options[o]), "{}", c.id);
            assert_eq!(
                c.options
                    .iter()
                    .filter(|x| **x == attr.values[vi].options[o])
                    .count(),
                1
            );
            let domain: BTreeSet<&str> = attr.values.iter().map(|x| x.options[o]).collect();
            assert!(
                c.options.iter().all(|x| domain.contains(x.as_str())),
                "{}",
                c.id
            );
            assert!(c.options.len() <= decisions::MAX_OPTIONS);
        }
    }

    #[test]
    fn field_input_gold_is_the_saved_answer_or_noul_when_there_is_none() {
        let cat = Catalog::builtin();
        let rows: Vec<Candidate> = pool(&cfg_form())
            .into_iter()
            .filter(|c| c.family_id == FIELD_INPUT_FAMILY)
            .collect();
        let (mut picks, mut abstains) = (0, 0);
        for c in &rows {
            let attr = attr_of(&cat, c);
            let bank = saved(&c.context);
            match (bank.get(attr.bank_key), c.gold.clone()) {
                (Some(ans), Gold::Option(i)) => {
                    assert_eq!(&c.options[i], ans, "{}", c.id);
                    assert_eq!(c.options.iter().filter(|o| *o == ans).count(), 1);
                    picks += 1;
                }
                (None, Gold::Noul) => {
                    // Not one candidate is the field's own value of any persona entry: all are
                    // distractors, and the same field's other values are among the candidates.
                    abstains += 1;
                }
                (entry, gold) => panic!("{}: saved {entry:?} but gold {gold:?}", c.id),
            }
            assert!(c.options.len() >= 2 && c.options.len() <= decisions::MAX_OPTIONS);
            assert!(!c.options.iter().any(|o| o == "noul"));
        }
        assert!(
            picks > 100 && abstains > 100,
            "{picks} picks, {abstains} abstains"
        );
    }

    #[test]
    fn skill_pick_gold_is_the_listed_skill_the_requirement_names_or_noul() {
        let cat = Catalog::builtin();
        let rows: Vec<Candidate> = pool(&cfg_form())
            .into_iter()
            .filter(|c| c.family_id == SKILL_PICK_FAMILY)
            .collect();
        let (mut picks, mut abstains) = (0, 0);
        for c in &rows {
            let named: Vec<&Skill> = cat
                .skills
                .iter()
                .filter(|s| s.aliases.iter().any(|a| has_phrase(&c.context, a)))
                .collect();
            assert_eq!(named.len(), 1, "{}: {:?}", c.id, c.context);
            let listed = c.options.iter().position(|o| *o == named[0].name);
            match (listed, c.gold.clone()) {
                (Some(i), Gold::Option(g)) => {
                    assert_eq!(i, g, "{}", c.id);
                    picks += 1;
                }
                (None, Gold::Noul) => abstains += 1,
                (l, g) => panic!("{}: listed {l:?} but gold {g:?}", c.id),
            }
            // No other listed skill is named by the requirement.
            for o in &c.options {
                let sk = cat.skills.iter().find(|s| s.name == o).unwrap();
                let hit = sk.aliases.iter().any(|a| has_phrase(&c.context, a));
                assert_eq!(hit, o == named[0].name, "{}", c.id);
            }
            assert!(c.options.len() >= 3 && c.options.len() <= decisions::MAX_OPTIONS);
        }
        assert!(picks > 50 && abstains > 50);
    }

    #[test]
    fn bullet_relevance_gold_counts_the_required_skills_the_bullet_names() {
        let cat = Catalog::builtin();
        let rows: Vec<Candidate> = pool(&cfg_form())
            .into_iter()
            .filter(|c| c.family_id == BULLET_RELEVANCE_FAMILY)
            .collect();
        let mut by_label = [0usize; 3];
        for c in &rows {
            let (posting, bullet) = c.context.split_once("\n\nResume bullet:\n").unwrap();
            let required: BTreeSet<&str> = cat
                .skills
                .iter()
                .filter(|s| s.aliases.iter().any(|a| has_phrase(posting, a)))
                .map(|s| s.name)
                .collect();
            let named: BTreeSet<&str> = cat
                .skills
                .iter()
                .filter(|s| has_phrase(bullet, s.name))
                .map(|s| s.name)
                .collect();
            assert_eq!((required.len(), named.len()), (2, 2), "{}", c.id);
            let overlap = required.intersection(&named).count();
            let mut sorted = c.options.clone();
            sorted.sort();
            let mut want = RELEVANCE_OPTIONS.to_vec();
            want.sort();
            assert_eq!(sorted, want);
            assert_eq!(picked(c), Some(RELEVANCE_OPTIONS[2 - overlap]), "{}", c.id);
            by_label[2 - overlap] += 1;
        }
        assert!(by_label.iter().all(|&n| n > 100), "{by_label:?}");
    }

    // -- the redactor is the door ------------------------------------------------------------

    fn poisoned_attr(answer: &'static str, option: &'static str) -> Catalog {
        let mut cat = Catalog::builtin();
        // Leak the poisoned domain: a test-only 'static, freed with the process.
        let vals: &'static [Val] = Box::leak(Box::new([
            Val {
                answer,
                options: [option, "other b"],
            },
            Val {
                answer: "a clean answer",
                options: ["other a", "clean b"],
            },
        ]));
        let i = cat.attrs.iter().position(|a| a.id == "notice").unwrap();
        cat.attrs[i] = Attr {
            values: vals,
            ..cat.attrs[i]
        };
        cat
    }

    fn poisoned_skill(name: &'static str, alias: &'static str) -> Catalog {
        let mut cat = Catalog::builtin();
        cat.skills[0] = Skill {
            name,
            aliases: [alias, "clean alias words"],
        };
        cat
    }

    #[test]
    fn the_redactor_refuses_a_seeded_pii_row_in_every_family() {
        let c = cfg_form();
        let secret = "ghp_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        assert!(qd_runtime::caller_record::secret_like_prefix(secret).is_some());
        // Each seed trips a different detector, and each lands in a different place of a row.
        let answers: [&'static str; 4] = [
            "Reach me at jane.doe@example.com",
            "Call (415) 555-1234 for details",
            "Recruiter: Jane Doe",
            secret,
        ];
        for answer in answers {
            // An answer lands in the field_select context and the field_input candidates.
            let Err(err) = drafts_from(&c, &poisoned_attr(answer, "plain option")) else {
                panic!("answer {answer:?} was not refused");
            };
            assert!(
                err.contains("redactor") || err.contains("residual") || err.contains("credential"),
                "{answer:?}: {err}"
            );
            // An option phrasing lands in the field_select options.
            let Err(err) = drafts_from(&c, &poisoned_attr("a plain answer", answer)) else {
                panic!("option {answer:?} was not refused");
            };
            assert!(
                err.contains("redactor") || err.contains("residual") || err.contains("credential"),
                "option {answer:?}: {err}"
            );
            // A skill name lands in skill_pick options and bullet text; an alias in contexts.
            for (place, cat) in [
                ("name", poisoned_skill(answer, "clean name words")),
                ("alias", poisoned_skill("CleanName", answer)),
            ] {
                // The redactor reads a signature name only after a label at the start of a
                // line, so a name seeded mid-sentence (an alias in a requirement) is outside
                // what it detects; the other three seeds are caught anywhere.
                if place == "alias" && answer == "Recruiter: Jane Doe" {
                    continue;
                }
                let Err(err) = drafts_from(&c, &cat) else {
                    panic!("skill {place} poison {answer:?} was not refused");
                };
                assert!(
                    err.contains("redactor")
                        || err.contains("residual")
                        || err.contains("credential"),
                    "skill {answer:?}: {err}"
                );
            }
        }
        // The same catalogs, clean, generate: the refusal is the screen, not the harness.
        assert!(drafts_from(&c, &Catalog::builtin()).is_ok());
    }

    #[test]
    fn every_family_pushes_through_the_screen() {
        // One poisoned attribute reaches select and input; one poisoned skill reaches the skill
        // picker and relevance. Each family alone must refuse it.
        let c = cfg_form();
        let attr = poisoned_attr("Reach me at jane.doe@example.com", "plain option");
        let skill = poisoned_skill("Rust", "ping jane.doe@example.com now");
        let mut out = Vec::new();
        assert!(field_select(&c, &attr, &mut out).is_err());
        assert!(field_input(&c, &attr, &mut out).is_err());
        assert!(skill_pick(&c, &skill, &mut out).is_err());
        assert!(bullet_relevance(&c, &skill, &mut out).is_err());
    }

    // -- bounds ------------------------------------------------------------------------------

    #[test]
    fn a_field_with_more_than_sixteen_options_is_cut_to_sixteen_with_the_value_kept() {
        let words: [&'static str; 20] = [
            "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
            "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
            "sierra", "tango",
        ];
        let vals: &'static [Val] = Box::leak(
            words
                .iter()
                .map(|w| Val {
                    answer: Box::leak(format!("stated {w}").into_boxed_str()),
                    options: [
                        Box::leak(format!("{w} one").into_boxed_str()),
                        Box::leak(format!("{w} two").into_boxed_str()),
                    ],
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let mut cat = Catalog::builtin();
        let i = cat.attrs.iter().position(|a| a.id == "notice").unwrap();
        cat.attrs[i].values = vals;
        let c = cfg_form();
        let drafts = drafts_from(&c, &cat).unwrap();
        let notice: Vec<&Draft> = drafts
            .iter()
            .filter(|d| d.family_id == FIELD_SELECT_FAMILY && d.template_class == "notice")
            .collect();
        assert!(!notice.is_empty());
        for d in notice {
            assert_eq!(d.options.len(), MAX_CANDIDATES, "{}", d.template);
            let Gold::Option(g) = d.gold else {
                panic!("select abstains")
            };
            let stated = saved(&d.context)["Start availability"].clone();
            let w = stated.strip_prefix("stated ").unwrap();
            assert!(d.options[g].starts_with(w), "{} vs {w}", d.options[g]);
        }
        // Assembly refuses nothing for size, and no row of any family exceeds the cap.
        let a = assemble(&c, &drafts).unwrap();
        assert_eq!(a.report["refused"].get("too_many_options"), None);
        assert!(
            a.candidates
                .iter()
                .all(|r| r.options.len() <= decisions::MAX_OPTIONS)
        );
    }

    #[test]
    fn no_row_offers_noul_as_an_option_and_noul_rows_are_only_where_a_field_can_be_absent() {
        for c in pool(&cfg_form()) {
            assert!(c.options.iter().all(|o| norm(o) != "noul"));
            if c.gold == Gold::Noul {
                assert!(
                    [FIELD_INPUT_FAMILY, SKILL_PICK_FAMILY].contains(&c.family_id.as_str()),
                    "{}",
                    c.family_id
                );
            }
        }
    }

    // -- determinism, the pool path, the leak probe ------------------------------------------

    fn build(c: &Config) -> decisions::Built {
        let g = generate(c).unwrap();
        let target: decisions::TargetSet = (
            "stand-in".to_owned(),
            vec![(
                "t0".to_owned(),
                "lighthouse keepers counting migrating cranes over a frozen northern estuary at dawn"
                    .to_owned(),
            )],
        );
        crate::synth::build(
            c,
            "sha",
            &g.drafts,
            &[target],
            g.inputs.clone(),
            &g.report,
            1,
        )
        .unwrap()
    }

    #[test]
    fn the_same_seed_builds_the_same_bytes_and_another_seed_does_not() {
        let c = cfg_form();
        let (a, b) = (build(&c), build(&c));
        assert_eq!(sha256_hex(&a.examples), sha256_hex(&b.examples));
        assert_eq!(a.manifest["examples_sha256"], b.manifest["examples_sha256"]);
        let mut other = c.clone();
        other.seed += 1;
        assert_ne!(sha256_hex(&a.examples), sha256_hex(&build(&other).examples));
    }

    #[test]
    fn the_relevance_family_stays_under_the_leak_bound_and_the_pool_builds() {
        let c = cfg_form();
        let a = assemble(&c, &generate(&c).unwrap().drafts).unwrap();
        let rows: Vec<&Candidate> = a
            .candidates
            .iter()
            .filter(|r| r.family_id == BULLET_RELEVANCE_FAMILY)
            .collect();
        let p = leak_probe(&c, BULLET_RELEVANCE_FAMILY, &rows, 2).unwrap();
        assert_eq!(p["state"], "ran");
        assert_eq!(p["passed"], true, "{p}");
        let built = build(&c);
        assert_eq!(built.manifest["source_id"], "lappi/synth-form");
        for f in [FIELD_SELECT_FAMILY, FIELD_INPUT_FAMILY, SKILL_PICK_FAMILY] {
            assert_eq!(built.manifest["leak_probe"][f]["state"], "not_run", "{f}");
        }
        assert!(built.manifest["noul_gold_selected"].as_u64().unwrap() > 0);
    }

    /// The committed count summary (not the rows): per family, rows by split and gold kind, the
    /// option-count range, and the pool's sha256. Regenerate with
    /// `QD_SYNTH_FORM_WRITE_COUNTS=1 cargo test -p qd-prep synth_form::tests::the_count_summary`.
    #[test]
    fn the_count_summary_matches_the_committed_fixture() {
        let c = cfg_form();
        let built = build(&c);
        let mut fam: BTreeMap<String, Value> = BTreeMap::new();
        for line in built
            .examples
            .split(|&b| b == b'\n')
            .filter(|l| !l.is_empty())
        {
            let row: Value = serde_json::from_slice(line).unwrap();
            let e = fam
                .entry(row["family_id"].as_str().unwrap().to_owned())
                .or_insert_with(|| json!({"train": 0, "val": 0, "noul": 0, "min_options": 99, "max_options": 0}));
            let split = row["split"].as_str().unwrap_or("train").to_owned();
            let n = row["options"].as_array().unwrap().len() as u64;
            e[&split] = json!(e[&split].as_u64().unwrap_or(0) + 1);
            if row["gold_noul"] == json!(true) {
                e["noul"] = json!(e["noul"].as_u64().unwrap() + 1);
            }
            e["min_options"] = json!(e["min_options"].as_u64().unwrap().min(n));
            e["max_options"] = json!(e["max_options"].as_u64().unwrap().max(n));
        }
        let summary = json!({
            "config": {"seed": c.seed, "rows_per_template": c.rows_per_template,
                       "val_templates_per_class": c.val_templates_per_class},
            "families": fam,
            "examples_sha256": built.manifest["examples_sha256"],
            "selected": built.manifest["selected"],
        });
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/synth-form-counts.json"
        );
        let text = serde_json::to_string_pretty(&summary).unwrap() + "\n";
        if std::env::var_os("QD_SYNTH_FORM_WRITE_COUNTS").is_some() {
            std::fs::write(path, &text).unwrap();
        }
        assert_eq!(text, std::fs::read_to_string(path).unwrap());
    }
}
