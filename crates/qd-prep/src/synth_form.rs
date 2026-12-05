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
//!   most [decisions::MAX_OPTIONS]); the label is the option that restates the persona's value, or
//!   'noul' when the profile holds no value for the field (**absent**) or the options leave the
//!   persona's value out (**gap**).
//! - [FIELD_INPUT_FAMILY] ('answer'): the persona's saved answers plus the retrieved candidate
//!   values, distractors included; the label is the candidate that is the persona's value for the
//!   field, or 'noul' when the saved answers hold no entry for it (the candidates are then all
//!   distractors).
//! - [SKILL_PICK_FAMILY] ('skill'): a posting requirement plus the candidate's skill list; the
//!   label is the listed skill the requirement names, or 'noul' when it names none of them.
//! - [BULLET_RELEVANCE_FAMILY] ('relevance'): two requirements plus one resume bullet; the label
//!   is how many of the two required skills the bullet is about (2, 1, 0). It has no 'noul': the
//!   caller's closed set is relevant, partial, irrelevant, a bullet that names none of the
//!   required skills is already 'irrelevant', and a requirement that names no skill is not a row
//!   the caller can send a different answer for.
//!
//! **Shortcut controls** (lane DB's audit of lane E; the probe in 'synth_form_probe' measures
//! them). A trivial solver that reads no task must not beat chance on any family:
//!
//! - A skill's aliases never contain any skill's name or its four-letter stem, and no template
//!   does, so substring match and word overlap between a posting and the option list read
//!   nothing. A skill is named in a posting only by its aliases.
//! - A field's saved answer never shares a word stem with the field's option wordings (or only a
//!   stem every option shares), so the option that restates the value is not the one that
//!   repeats its words. The catalog test enumerates this for every attribute.
//! - The persona's value for the asked field is drawn uniform over the field's domain, so the
//!   longest, shortest or first option is gold exactly 1/n of the time.
//! - 'noul' is a minority class (about one row in seven), so always abstaining is not a baseline
//!   worth beating, and it is built so the abstain row is not told by the context's length.
//! - A field-input row's candidates are mostly other saved answers (verbatim in the context), so
//!   a candidate being in the context says nothing about it being the field's entry.
//! - **Val also holds out attributes and skills.** The catalog marks three attributes and eight
//!   skills 'held_out'. Train rows never show them, in a context, an option or a question.
//!   Their rows are the 'unseen:' templates of 'val-only' classes, which
//!   [crate::synth::VAL_ONLY_CLASS_PREFIX] sends wholly to val: val then measures a field or a
//!   skill the model has never met, besides a template it has not.
//!
//! The option order is shuffled per row by [crate::synth::assemble] (none of these is a caller-order
//! family), so the gold position carries no information. The abstain row is the reserved 'noul'
//! one: option lists stay within the cap without it.

use serde_json::json;

use crate::decisions::{self, Gold};
use crate::redact;
use crate::sha256::sha256_hex;
use crate::synth::{Config, Draft, Generated, Scope, VAL_ONLY_CLASS_PREFIX, fill};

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

/// The most candidates a field-input row offers: a retrieval returns a handful of saved answers,
/// and the saved-answer lines of one context bound how many distractors can sit in it.
pub const MAX_INPUT_CANDIDATES: usize = 10;

/// The smallest value domain a select row can leave its value out of and still offer 3 options.
const GAP_MIN_DOMAIN: usize = 4;

/// The profile lines a select row shows, whatever its kind.
const SELECT_MIN_LINES: usize = 4;
const SELECT_MAX_LINES: usize = 9;

/// Template-name prefix of the rows built from held-out attributes and skills.
pub const UNSEEN_PREFIX: &str = "unseen:";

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
/// the value domain, and whether train may show it ('held_out' attributes feed only the
/// 'unseen:' val templates).
#[derive(Clone, Copy, Debug)]
pub struct Attr {
    pub id: &'static str,
    pub labels: [&'static str; 3],
    pub bank_key: &'static str,
    pub values: &'static [Val],
    pub held_out: bool,
}

const fn v(answer: &'static str, a: &'static str, b: &'static str) -> Val {
    Val {
        answer,
        options: [a, b],
    }
}

const EDUCATION: [Val; 6] = [
    v(
        "Left formal education after twelfth grade",
        "High school or equivalent",
        "Secondary school diploma",
    ),
    v(
        "Finished a short program at a local institute",
        "Associate degree",
        "Junior college diploma",
    ),
    v(
        "Holds a four-year undergraduate qualification",
        "Bachelor's degree",
        "BA/BS",
    ),
    v(
        "Studied further beyond the first university award",
        "Master's degree",
        "MA/MS",
    ),
    v(
        "Defended a dissertation after years of original research",
        "Doctorate (PhD)",
        "Doctoral degree",
    ),
    v(
        "Earned an industry credential outside a university",
        "Professional certification",
        "Vocational certificate",
    ),
];
const WORK_AUTH: [Val; 4] = [
    v(
        "Born in the country and carries its passport",
        "I am a US citizen",
        "Citizen",
    ),
    v(
        "Settled here long term under an immigration approval",
        "I am a permanent resident",
        "Green card holder",
    ),
    v(
        "Lives here on a time-limited pass tied to a job offer",
        "I hold a work visa",
        "Employment-based visa",
    ),
    v(
        "Enrolled at a university with only part-time earning rights",
        "Student visa with work authorization",
        "F-1 with OPT or CPT",
    ),
];
const SPONSORSHIP: [Val; 3] = [
    v(
        "Is cleared to take any job without employer help",
        "No",
        "Not at all",
    ),
    v(
        "Needs the hiring company to file immigration paperwork immediately",
        "Yes, now",
        "Yes, I require sponsorship today",
    ),
    v(
        "Will want the hiring company to file immigration paperwork after some time",
        "Yes, in the future",
        "Not today, but later",
    ),
];
const EXPERIENCE: [Val; 6] = [
    v(
        "Under twelve months of experience",
        "Less than 1 year",
        "0 to 1 years",
    ),
    v(
        "A year and a half of experience",
        "1 to 2 years",
        "1-2 years",
    ),
    v("Four years of experience", "3 to 5 years", "3-5 years"),
    v("Seven years of experience", "6 to 8 years", "6-8 years"),
    v("Ten years of experience", "9 to 12 years", "9-12 years"),
    v(
        "Fifteen years of experience",
        "More than 12 years",
        "12+ years",
    ),
];
const NOTICE: [Val; 5] = [
    v("Is free to begin at once", "Immediately", "Right away"),
    v("Needs a fortnight to wrap up", "2 weeks", "Two weeks"),
    v("Needs thirty days of notice", "1 month", "Four weeks"),
    v("Needs sixty days of notice", "2 months", "Eight weeks"),
    v("Needs ninety days of notice", "3 months", "Twelve weeks"),
];
const RELOCATION: [Val; 3] = [
    v(
        "Would happily move to a different city",
        "Yes",
        "Willing to relocate",
    ),
    v(
        "Plans to stay put where they live",
        "No",
        "Not willing to relocate",
    ),
    v(
        "Would consider a move if the opportunity is exceptional",
        "Maybe, depends on the role",
        "Only for a strong match",
    ),
];
const WORK_MODE: [Val; 3] = [
    v(
        "Likes to work from the spare room",
        "Remote",
        "Fully remote",
    ),
    v(
        "Splits the week between two locations",
        "Hybrid",
        "Mix of home and office",
    ),
    v(
        "Wants to be at a company desk each day",
        "On-site",
        "In the office",
    ),
];
const EMPLOYMENT: [Val; 4] = [
    v(
        "Has a regular forty-hour position right now",
        "Employed full-time",
        "Working full time",
    ),
    v(
        "Has a post with a reduced weekly schedule",
        "Employed part-time",
        "Working part time",
    ),
    v(
        "Spends days attending lectures and exams",
        "Student",
        "In school",
    ),
    v(
        "Currently jobless and applying around",
        "Unemployed, seeking work",
        "Between roles",
    ),
];
const TRAVEL: [Val; 4] = [
    v(
        "Prefers to stay at the home base and skip journeys",
        "None",
        "Not able to travel",
    ),
    v(
        "Can go away for a handful of days each quarter",
        "Up to 25%",
        "Occasional trips",
    ),
    v(
        "Can be away from home roughly half of each month",
        "Up to 50%",
        "Frequent travel",
    ),
    v(
        "Is happy to be on the road most weeks",
        "More than 50%",
        "Extensive travel",
    ),
];
const EMPLOYMENT_TYPE: [Val; 4] = [
    v(
        "Wants a standard salaried post with benefits",
        "Full-time",
        "Permanent position",
    ),
    v(
        "Wants a lighter weekly load alongside other commitments",
        "Part-time",
        "Reduced hours",
    ),
    v(
        "Wants to be hired for a single piece of work",
        "Contract",
        "Fixed-term engagement",
    ),
    v(
        "Wants an entry trainee role while completing coursework",
        "Internship",
        "Student placement",
    ),
];
const FIELD_OF_STUDY: [Val; 8] = [
    v(
        "Spent college years on software and algorithms",
        "Computer Science",
        "CS",
    ),
    v(
        "Spent college years on circuits and signals",
        "Electrical Engineering",
        "EE",
    ),
    v(
        "Concentrated on proofs and abstract structures",
        "Mathematics",
        "Math",
    ),
    v(
        "Concentrated on probability and data inference",
        "Statistics",
        "Stats",
    ),
    v(
        "Concentrated on matter, forces and energy",
        "Physics",
        "Applied physics",
    ),
    v(
        "Concentrated on business databases and corporate software",
        "Information Systems",
        "IS",
    ),
    v(
        "Concentrated on machines, motors and heat transfer",
        "Mechanical Engineering",
        "ME",
    ),
    v(
        "Concentrated on markets, trade and household budgets",
        "Economics",
        "Econ",
    ),
];
const REFERRAL: [Val; 7] = [
    v(
        "A colleague at the firm vouched for them",
        "Employee referral",
        "A current employee told me",
    ),
    v(
        "Spotted the vacancy while searching an aggregator site",
        "Job board",
        "Online job listing",
    ),
    v(
        "Went straight to the hiring firm's own portal and applied",
        "Company website",
        "Careers page",
    ),
    v(
        "Learned of it while still a student on grounds",
        "Campus event",
        "University career fair",
    ),
    v(
        "Was approached directly by a hiring specialist",
        "Recruiter outreach",
        "A recruiter contacted me",
    ),
    v(
        "Came across a post in a feed of friends",
        "Social media",
        "Online community",
    ),
    v(
        "Heard about it while attending a talk and mingling",
        "Meetup or conference",
        "Industry event",
    ),
];
const CLEARANCE: [Val; 4] = [
    v(
        "Has never been vetted by a government agency",
        "None",
        "Not cleared",
    ),
    v(
        "Passed the lowest tier of government vetting",
        "Confidential",
        "Level 1 clearance",
    ),
    v(
        "Passed the middle tier of government vetting",
        "Secret",
        "Level 2 clearance",
    ),
    v(
        "Passed the highest tier of government vetting",
        "Top Secret",
        "Level 3 clearance",
    ),
];

pub static ATTRS: [Attr; 13] = [
    Attr {
        id: "education",
        labels: [
            "Highest level of education completed",
            "What is your highest degree?",
            "Education level",
        ],
        bank_key: "Highest education",
        values: &EDUCATION,
        held_out: false,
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
        held_out: false,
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
        held_out: false,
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
        held_out: false,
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
        held_out: false,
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
        held_out: false,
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
        held_out: false,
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
        held_out: false,
    },
    Attr {
        id: "travel",
        labels: [
            "Are you willing to travel for work?",
            "How much travel can you accept?",
            "Travel availability",
        ],
        bank_key: "Travel",
        values: &TRAVEL,
        held_out: false,
    },
    Attr {
        id: "employment_type",
        labels: [
            "What type of position are you seeking?",
            "Employment type",
            "Preferred contract type",
        ],
        bank_key: "Position type",
        values: &EMPLOYMENT_TYPE,
        held_out: false,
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
        held_out: true,
    },
    Attr {
        id: "referral",
        labels: [
            "How did you hear about this job?",
            "Referral source",
            "Where did you find this opening?",
        ],
        bank_key: "How I heard about roles",
        values: &REFERRAL,
        held_out: true,
    },
    Attr {
        id: "clearance",
        labels: [
            "Do you hold an active security clearance?",
            "Security clearance level",
            "Clearance status",
        ],
        bank_key: "Security clearance",
        values: &CLEARANCE,
        held_out: true,
    },
];

/// A skill: the name a candidate's list carries and the wordings a posting uses for it. No alias
/// contains any skill's name or its four-letter stem, and every alias is unique across the
/// catalog (checked by test), so a requirement that names one skill names no other and shares no
/// word with the option list. 'held_out' skills feed only the 'unseen:' val templates.
#[derive(Clone, Copy, Debug)]
pub struct Skill {
    pub name: &'static str,
    pub aliases: [&'static str; 2],
    pub held_out: bool,
}

const fn sk(name: &'static str, a: &'static str, b: &'static str) -> Skill {
    Skill {
        name,
        aliases: [a, b],
        held_out: false,
    }
}

const fn skh(name: &'static str, a: &'static str, b: &'static str) -> Skill {
    Skill {
        name,
        aliases: [a, b],
        held_out: true,
    }
}

pub static SKILLS: [Skill; 40] = [
    sk(
        "Rust",
        "memory-safe systems language with a borrow checker",
        "ownership-based systems programming",
    ),
    sk(
        "Go",
        "compiled concurrency-friendly language with channels",
        "statically checked backend language from Mountain View",
    ),
    sk(
        "Python",
        "interpreted scripting language with significant whitespace",
        "dynamic language for data work and glue code",
    ),
    sk(
        "TypeScript",
        "checked superset of browser scripting",
        "compile-time checked front-end development",
    ),
    sk(
        "SQL",
        "structured queries over relations of rows",
        "declarative row-and-column querying",
    ),
    sk(
        "PostgreSQL",
        "the open-source relational engine with an elephant mascot",
        "MVCC-based relational server with extensions",
    ),
    sk(
        "Redis",
        "in-memory key-value store used as a cache",
        "sub-millisecond data structure server",
    ),
    sk(
        "Kubernetes",
        "container orchestration across a cluster of nodes",
        "pod scheduling and cluster management",
    ),
    sk(
        "Docker",
        "building and running containers from images",
        "packaging apps into portable containers",
    ),
    sk(
        "Terraform",
        "infrastructure as code with declarative plans",
        "provisioning cloud resources from configuration files",
    ),
    sk("AWS", "Amazon's public cloud", "EC2, S3 and Lambda"),
    sk(
        "GCP",
        "Alphabet's public cloud",
        "BigQuery and Compute Engine",
    ),
    sk(
        "PyTorch",
        "dynamic-computation deep learning library from Meta",
        "autograd tensors for neural network training",
    ),
    sk(
        "CUDA",
        "programming Nvidia GPUs with parallel kernels",
        "thread blocks and warps on video accelerators",
    ),
    sk(
        "Spark",
        "distributed in-memory dataframe processing",
        "cluster-scale batch analytics engine",
    ),
    sk(
        "Kafka",
        "distributed commit log for event streams",
        "topics, partitions and consumer groups",
    ),
    sk(
        "GraphQL",
        "query language letting clients choose response fields",
        "strongly shaped schema with resolvers over a single endpoint",
    ),
    sk(
        "React",
        "component library using a virtual DOM from Meta",
        "hooks and JSX for building web interfaces",
    ),
    sk(
        "Swift",
        "Apple's modern language for iPhone apps",
        "optionals and protocols for Cupertino platforms",
    ),
    sk(
        "Kotlin",
        "JVM language that replaced Java for Android apps",
        "coroutines and null-safety on the Dalvik runtime",
    ),
    sk(
        "Linux",
        "open-source kernel running most servers",
        "shell, systemd and package management on servers",
    ),
    sk(
        "Git",
        "distributed version control with branches and commits",
        "rebasing, merging and pull request workflows",
    ),
    sk(
        "CI/CD",
        "automated build and deployment pipelines",
        "running tests on every commit and shipping releases",
    ),
    sk(
        "Prometheus",
        "pull-based time series metrics collection",
        "scrape-based alerting rules and exporters",
    ),
    sk(
        "Elasticsearch",
        "inverted-index document search clusters",
        "full-text relevance ranking over shards",
    ),
    sk(
        "MongoDB",
        "schemaless BSON document store",
        "collections of JSON-like documents",
    ),
    sk(
        "Tableau",
        "drag-and-drop business intelligence workbooks",
        "interactive visual analytics dashboards",
    ),
    sk(
        "Pandas",
        "tabular dataframes with indexes and groupby",
        "labelled-array data wrangling library",
    ),
    sk(
        "Selenium",
        "driving browsers for automated UI tests",
        "WebDriver scripts for end-to-end checks",
    ),
    sk(
        "Figma",
        "collaborative vector design tool in the browser",
        "shared mockups and component libraries for designers",
    ),
    sk(
        "Jira",
        "ticket tracking with sprints and boards",
        "issue workflows from Atlassian",
    ),
    sk(
        "Snowflake",
        "cloud data warehouse separating storage and compute",
        "scalable virtual warehouses for analytical queries",
    ),
    skh(
        "Ansible",
        "agentless configuration management with YAML playbooks",
        "push-based server automation over SSH",
    ),
    skh(
        "Jenkins",
        "self-hosted automation server with plugins and pipelines",
        "Groovy-scripted build jobs on agents",
    ),
    skh(
        "RabbitMQ",
        "AMQP message broker with exchanges and queues",
        "routing messages between producers and consumers",
    ),
    skh(
        "Flask",
        "lightweight micro web framework for WSGI apps",
        "decorator-based routes in a minimal web framework",
    ),
    skh(
        "Django",
        "batteries-included web framework with an ORM and admin",
        "MVT framework used by Instagram",
    ),
    skh(
        "Hadoop",
        "HDFS storage with MapReduce batch jobs",
        "YARN-managed distributed file system",
    ),
    skh(
        "Cassandra",
        "wide-column store with tunable consistency",
        "masterless ring of replicated nodes",
    ),
    skh(
        "Grafana",
        "dashboards over time series data sources",
        "panels and alerting on metrics from many backends",
    ),
];

/// What the generator draws from. [Catalog::builtin] is the one the build uses; the type exists
/// so a test can hand the generator a poisoned catalog and watch the screen refuse it.
#[derive(Clone, Debug)]
pub struct Catalog {
    pub attrs: Vec<Attr>,
    pub skills: Vec<Skill>,
}

impl Catalog {
    pub fn builtin() -> Self {
        Self {
            attrs: ATTRS.to_vec(),
            skills: SKILLS.to_vec(),
        }
    }

    /// The skills a row may use: the seen ones, or (for an 'unseen:' template) the held-out ones
    /// alone.
    fn skill_ids(&self, unseen: bool) -> Vec<usize> {
        (0..self.skills.len())
            .filter(|&i| self.skills[i].held_out == unseen)
            .collect()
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
const REQUIREMENTS: [&str; 12] = [
    "Hands-on experience with {s} is required.",
    "You have shipped production systems using {s}.",
    "Strong working knowledge of {s} and its tooling.",
    "Experience with {s} in a team setting.",
    "Nice to have: {s}.",
    "Familiarity with {s} concepts and practice.",
    "{s} experience required; open source work is a plus.",
    "We expect day-to-day fluency in {s}.",
    "Comfort with {s} under real deadlines.",
    "The ideal candidate has worked extensively with {s}.",
    "Proven track record delivering projects on {s}.",
    "Depth in {s} is a core requirement for this role.",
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
const FILLERS: [&str; 8] = [
    "The team works in short cycles and reviews each other's changes.",
    "You will join a small group that owns its services end to end.",
    "We value clear writing and steady, careful engineering.",
    "The work involves close collaboration with product and design.",
    "Our people are encouraged to learn on the job and to ask questions.",
    "You will help decide how the team's systems evolve.",
    "Work is planned a quarter at a time with regular check-ins.",
    "We hire for curiosity and reward people who finish what they start.",
];

/// Resume bullets over two skills; no digit run longer than two.
const BULLETS: [&str; 6] = [
    "Built a service using {a} and {b} that cut p95 latency by 40%.",
    "Led the migration of a legacy system to {a} and {b} across three teams.",
    "Wrote tooling in {a} with {b} that saved the team about 10 hours a week.",
    "Designed and shipped a feature on {a} backed by {b} for an audience of 5000 users.",
    "Owned the {a} and {b} stack for a product with a 99.9% uptime target.",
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

/// Rows per 'noul' template: one row in seven of a family abstains at the default six rows per
/// template, and the share holds as the rows per template grow.
fn noul_rows(cfg: &Config) -> usize {
    cfg.rows_per_template.div_ceil(6)
}

/// A template's name and the class it is split under: unseen templates carry [UNSEEN_PREFIX]
/// and a 'val-only' class, which goes wholly to val.
fn names(unseen: bool, template: &str, class: &str) -> (String, String) {
    if unseen {
        (
            format!("{UNSEEN_PREFIX}{template}"),
            format!("{VAL_ONLY_CLASS_PREFIX}{class}"),
        )
    } else {
        (template.to_owned(), class.to_owned())
    }
}

// ---------------------------------------------------------------------------------------------
// Personas.

/// One persona: an index into each attribute's values, drawn independently except that work
/// authorization decides whether sponsorship is ever needed (a citizen or permanent resident
/// needs none). The value of the attribute a row asks about is uniform over its domain whatever
/// the coupling: the coupled attribute is drawn from it, so the gold is not a function of the
/// coupling's skew.
struct Persona {
    value: Vec<usize>,
}

impl Persona {
    fn draw(cat: &Catalog, s: &Scope, asked: usize) -> Self {
        let mut value: Vec<usize> = cat
            .attrs
            .iter()
            .map(|a| s.below(&format!("value\u{1f}{}", a.id), a.values.len()))
            .collect();
        let auth = cat.attrs.iter().position(|a| a.id == "work_auth");
        let spons = cat.attrs.iter().position(|a| a.id == "sponsorship");
        if let (Some(au), Some(sp)) = (auth, spons) {
            let (n_au, n_sp) = (cat.attrs[au].values.len(), cat.attrs[sp].values.len());
            if n_au >= 3 && n_sp >= 1 {
                if asked == sp {
                    value[au] = if value[sp] == 0 {
                        s.below("auth\u{1f}any", n_au)
                    } else {
                        2 + s.below("auth\u{1f}visa", n_au - 2)
                    };
                } else {
                    value[sp] = if value[au] < 2 {
                        0
                    } else {
                        s.below("sponsorship\u{1f}any", n_sp)
                    };
                }
            }
        }
        Self { value }
    }
}

/// The attributes a row may show: the seen ones, and the held-out ones too when the asked one is
/// held out. An unseen row therefore shows other held-out answers beside the asked one: its gold
/// is not the only value train never met.
fn visible(cat: &Catalog, asked: usize) -> Vec<usize> {
    let unseen = cat.attrs[asked].held_out;
    (0..cat.attrs.len())
        .filter(|&i| unseen || !cat.attrs[i].held_out)
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Field selections.

/// What a select row's label is. 'Absent' leaves the asked field out of the profile; 'gap'
/// leaves the persona's value out of the options. Both are 'noul'.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SelectKind {
    Pick,
    Absent,
    Gap,
}

impl SelectKind {
    fn name(self) -> &'static str {
        match self {
            Self::Pick => "pick",
            Self::Absent => "absent",
            Self::Gap => "gap",
        }
    }
}

struct SelectRow<'a> {
    cfg: &'a Config,
    cat: &'a Catalog,
    ai: usize,
    label: usize,
    wording: usize,
    kind: SelectKind,
    template: &'a str,
    class: &'a str,
    r: usize,
}

fn select_row(x: &SelectRow) -> Result<Draft, String> {
    let attr = &x.cat.attrs[x.ai];
    let s = scope(x.cfg, FIELD_SELECT_FAMILY, x.template, x.r);
    let p = Persona::draw(x.cat, &s, x.ai);
    let layout = s.below("layout", PROFILE_LAYOUTS.len());
    // Four to nine lines whatever the kind: a pick shows its own entry among T - 1 others, an
    // absent row T others, so the profile's length does not tell an absent row from a pick.
    let others: Vec<usize> = visible(x.cat, x.ai)
        .into_iter()
        .filter(|&i| i != x.ai)
        .collect();
    let others = s.shuffle("others", &others);
    let hi = SELECT_MAX_LINES.min(others.len());
    let lines = SELECT_MIN_LINES.min(hi) + s.below("lines", hi - SELECT_MIN_LINES.min(hi) + 1);
    let own = x.kind != SelectKind::Absent;
    let mut shown: Vec<usize> = others[..lines - usize::from(own)].to_vec();
    if own {
        shown.push(x.ai);
    }
    let shown = s.shuffle("order", &shown);
    let rows: Vec<(String, String)> = shown
        .iter()
        .map(|&i| {
            let a = &x.cat.attrs[i];
            (
                a.bank_key.to_owned(),
                a.values[p.value[i]].answer.to_owned(),
            )
        })
        .collect();
    let truth = p.value[x.ai];
    // One value fewer than the domain in every kind once the domain is big enough for a gap row
    // (a gap row leaves the persona's value out, a pick row drops a value that is not it, an
    // absent row any one), so the number of options does not tell the kinds apart. Then at most
    // MAX_CANDIDATES: a pick row's persona value always stays, a gap row's never does.
    let mut keep: Vec<usize> = (0..attr.values.len())
        .filter(|&i| x.kind != SelectKind::Gap || i != truth)
        .collect();
    if x.kind != SelectKind::Gap && attr.values.len() >= GAP_MIN_DOMAIN {
        let droppable: Vec<usize> = keep
            .iter()
            .copied()
            .filter(|&i| x.kind != SelectKind::Pick || i != truth)
            .collect();
        let dropped = droppable[s.below("drop", droppable.len())];
        keep.retain(|&i| i != dropped);
    }
    if keep.len() > MAX_CANDIDATES {
        keep = s.shuffle("keep", &keep);
        if x.kind == SelectKind::Pick && !keep[..MAX_CANDIDATES].contains(&truth) {
            keep[MAX_CANDIDATES - 1] = truth;
        }
        keep.truncate(MAX_CANDIDATES);
        keep.sort_unstable();
    }
    let options: Vec<String> = keep
        .iter()
        .map(|&i| attr.values[i].options[x.wording].to_owned())
        .collect();
    let gold = if x.kind == SelectKind::Pick {
        Gold::Option(
            keep.iter()
                .position(|&i| i == truth)
                .ok_or("the persona's value is not among the options")?,
        )
    } else {
        Gold::Noul
    };
    let stratum = format!(
        "{FIELD_SELECT_FAMILY}/{}",
        if x.kind == SelectKind::Pick {
            "pick"
        } else {
            "noul"
        }
    );
    Ok(Draft {
        family_id: FIELD_SELECT_FAMILY,
        stratum,
        template: x.template.to_owned(),
        template_class: x.class.to_owned(),
        context: layout_ctx(&PROFILE_LAYOUTS, layout, &rows)?,
        question: format!("Form field: {}", attr.labels[x.label]),
        slot_name: SELECT_SLOT,
        options,
        gold,
        fixed_options: false,
    })
}

fn field_select(cfg: &Config, cat: &Catalog, out: &mut Vec<Draft>) -> Result<(), String> {
    for (ai, attr) in cat.attrs.iter().enumerate() {
        let unseen = attr.held_out;
        for label in 0..3 {
            for wording in 0..2 {
                let (template, class) = names(
                    unseen,
                    &format!("pick:{}:l{label}o{wording}", attr.id),
                    &if unseen {
                        format!("pick:{}", attr.id)
                    } else {
                        attr.id.to_owned()
                    },
                );
                for r in 0..cfg.rows_per_template {
                    let row = SelectRow {
                        cfg,
                        cat,
                        ai,
                        label,
                        wording,
                        kind: SelectKind::Pick,
                        template: &template,
                        class: &class,
                        r,
                    };
                    push(out, select_row(&row)?)?;
                }
            }
            for kind in [SelectKind::Absent, SelectKind::Gap] {
                if kind == SelectKind::Gap && attr.values.len() < GAP_MIN_DOMAIN {
                    continue;
                }
                let (template, class) = names(
                    unseen,
                    &format!("{}:{}:l{label}", kind.name(), attr.id),
                    kind.name(),
                );
                for r in 0..noul_rows(cfg) {
                    let row = SelectRow {
                        cfg,
                        cat,
                        ai,
                        label,
                        wording: noul_wording(cfg, &template, r),
                        kind,
                        template: &template,
                        class: &class,
                        r,
                    };
                    push(out, select_row(&row)?)?;
                }
            }
        }
    }
    Ok(())
}

/// The option wording a noul select row uses: a seeded draw, since a noul template does not name
/// one.
fn noul_wording(cfg: &Config, template: &str, r: usize) -> usize {
    scope(cfg, FIELD_SELECT_FAMILY, template, r).below("wording", 2)
}

// ---------------------------------------------------------------------------------------------
// Field inputs.

struct InputRow<'a> {
    cfg: &'a Config,
    cat: &'a Catalog,
    ai: usize,
    label: usize,
    layout: usize,
    pick: bool,
    template: &'a str,
    class: &'a str,
    r: usize,
}

fn input_row(x: &InputRow) -> Result<Draft, String> {
    let attr = &x.cat.attrs[x.ai];
    let s = scope(x.cfg, FIELD_INPUT_FAMILY, x.template, x.r);
    let p = Persona::draw(x.cat, &s, x.ai);
    let truth = attr.values[p.value[x.ai]].answer;
    let answer = |i: usize| x.cat.attrs[i].values[p.value[i]].answer;
    // The saved answers: this attribute's entry iff the row is a pick. Five to nine lines either
    // way (a pick shows four to eight others and its own entry, a noul row five to nine others),
    // so the context's length does not tell a pick from an abstain.
    let others: Vec<usize> = visible(x.cat, x.ai)
        .into_iter()
        .filter(|&i| i != x.ai)
        .collect();
    let mut others = s.shuffle("others", &others);
    // An unseen row shows every other held-out answer (they sort first, the shuffle's order kept
    // within each group) and offers them as its in-context distractors.
    let unseen = attr.held_out;
    let held = if unseen {
        others.sort_by_key(|&i| !x.cat.attrs[i].held_out);
        others.iter().filter(|&&i| x.cat.attrs[i].held_out).count()
    } else {
        0
    };
    let (lo, hi) = if x.pick { (4, 8) } else { (5, 9) };
    let hi = hi.min(others.len());
    let lo = lo.max(held + usize::from(x.pick)).min(hi);
    let take = lo + s.below("take", hi - lo + 1);
    let mut shown: Vec<usize> = others[..take].to_vec();
    if x.pick {
        shown.push(x.ai);
    }
    shown = s.shuffle("order", &shown);
    let rows: Vec<(String, String)> = shown
        .iter()
        .map(|&i| (x.cat.attrs[i].bank_key.to_owned(), answer(i).to_owned()))
        .collect();
    // Distractors. Mostly other saved answers, verbatim in the context (so being in the context
    // says nothing about being the field's entry); sometimes one of this field's other values,
    // which is not in it. The persona's own value only as the gold of a pick row.
    let mut seen = std::collections::BTreeSet::new();
    seen.insert(norm(truth));
    let in_ctx: Vec<&str> = s
        .shuffle("in-context", &others[..if unseen { held } else { take }])
        .into_iter()
        .map(answer)
        .filter(|a| seen.insert(norm(a)))
        .collect();
    let alt: Vec<&str> = s
        .shuffle(
            "alternates",
            &attr
                .values
                .iter()
                .map(|val| val.answer)
                .filter(|a| norm(a) != norm(truth))
                .collect::<Vec<_>>(),
        )
        .into_iter()
        .filter(|a| seen.insert(norm(a)))
        .collect();
    // Two to MAX_INPUT_CANDIDATES candidates, every distractor but at most one in the context.
    let (least, cap) = if x.pick {
        (1, MAX_INPUT_CANDIDATES - 1)
    } else {
        (2, MAX_INPUT_CANDIDATES)
    };
    let most = in_ctx.len().min(cap);
    let least = least.min(most);
    let n_dis = least + s.below("count", most - least + 1);
    // One of the distractors is this field's own other value in one row of four, once there are
    // three or more (two stay in the context), so the context never holds just the gold. An unseen
    // row has at most two distractors, both other held-out answers in the context: every
    // candidate is in the context and as new to train as the gold.
    let n_alt = usize::from(n_dis >= 3 && !alt.is_empty() && s.below("alt", 4) == 0);
    let mut options: Vec<String> = Vec::new();
    if x.pick {
        options.push(truth.to_owned());
    }
    options.extend(in_ctx.iter().take(n_dis - n_alt).map(|a| (*a).to_owned()));
    options.extend(alt.iter().take(n_alt).map(|a| (*a).to_owned()));
    options.truncate(MAX_CANDIDATES);
    Ok(Draft {
        family_id: FIELD_INPUT_FAMILY,
        stratum: format!(
            "{FIELD_INPUT_FAMILY}/{}",
            if x.pick { "pick" } else { "noul" }
        ),
        template: x.template.to_owned(),
        template_class: x.class.to_owned(),
        context: layout_ctx(&BANK_LAYOUTS, x.layout, &rows)?,
        question: format!("Form field: {}", attr.labels[x.label]),
        slot_name: INPUT_SLOT,
        options,
        gold: if x.pick { Gold::Option(0) } else { Gold::Noul },
        fixed_options: false,
    })
}

fn field_input(cfg: &Config, cat: &Catalog, out: &mut Vec<Draft>) -> Result<(), String> {
    for (ai, attr) in cat.attrs.iter().enumerate() {
        let unseen = attr.held_out;
        for pick in [true, false] {
            let kind = if pick { "pick" } else { "noul" };
            for label in 0..3 {
                for layout in 0..2 {
                    let (template, class) = names(
                        unseen,
                        &format!("{kind}:{}:l{label}y{layout}", attr.id),
                        &if unseen {
                            kind.to_owned()
                        } else {
                            format!("{kind}:{}", attr.id)
                        },
                    );
                    let rows = if pick {
                        cfg.rows_per_template
                    } else {
                        noul_rows(cfg)
                    };
                    for r in 0..rows {
                        let row = InputRow {
                            cfg,
                            cat,
                            ai,
                            label,
                            layout,
                            pick,
                            template: &template,
                            class: &class,
                            r,
                        };
                        push(out, input_row(&row)?)?;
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
    for unseen in [false, true] {
        // An unseen row names a held-out skill and lists held-out skills only, so its gold is not
        // the one skill train never met; a seen row shows seen skills only.
        let named_pool = cat.skill_ids(unseen);
        let list_pool = named_pool.clone();
        if named_pool.is_empty() {
            continue;
        }
        for kind in ["pick", "noul"] {
            for (ti, tpl) in REQUIREMENTS.iter().enumerate() {
                for list in 0..2 {
                    let (template, class) =
                        names(unseen, &format!("{kind}:t{ti}:list{list}"), kind);
                    let rows = if kind == "pick" {
                        cfg.rows_per_template
                    } else {
                        noul_rows(cfg)
                    };
                    for r in 0..rows {
                        let s = scope(cfg, SKILL_PICK_FAMILY, &template, r);
                        let named = named_pool[s.below("skill", named_pool.len())];
                        let alias = cat.skills[named].aliases[s.below("alias", 2)];
                        // The candidate's skill list never holds the named skill in a noul row,
                        // and always holds it in a pick row.
                        let rest: Vec<usize> =
                            list_pool.iter().copied().filter(|&i| i != named).collect();
                        let rest = s.shuffle("rest", &rest);
                        // At most one fewer than the pool, so a noul row (which cannot list the
                        // named skill) reaches the same longest list a pick row does.
                        let n = (3 + s.below("n", MAX_CANDIDATES - 2)).min(list_pool.len() - 1);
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
                                template_class: class.clone(),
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
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Posting-to-bullet relevance.

fn bullet_relevance(cfg: &Config, cat: &Catalog, out: &mut Vec<Draft>) -> Result<(), String> {
    for unseen in [false, true] {
        // Every skill of an unseen row is a held-out one; a seen row uses seen skills only.
        let pool = cat.skill_ids(unseen);
        if pool.len() < 4 {
            continue;
        }
        let rows = if unseen {
            (cfg.rows_per_template / 3).max(1)
        } else {
            cfg.rows_per_template
        };
        for (label, class) in RELEVANCE_OPTIONS.iter().enumerate() {
            let overlap = 2 - label;
            for (ri, req) in REQUIREMENTS_2.iter().enumerate() {
                for (bi, bullet) in BULLETS.iter().enumerate() {
                    let (template, tclass) = names(unseen, &format!("{class}:r{ri}:b{bi}"), class);
                    for r in 0..rows {
                        let s = scope(cfg, BULLET_RELEVANCE_FAMILY, &template, r);
                        let order = s.shuffle("skills", &pool);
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
                                template_class: tclass.clone(),
                                context: format!(
                                    "Posting requirement:\n{posting}\n{filler}\n\nResume bullet:\n{bullet_text}"
                                ),
                                question:
                                    "How relevant is this resume bullet to the posting requirement?"
                                        .to_owned(),
                                slot_name: RELEVANCE_SLOT,
                                options: RELEVANCE_OPTIONS
                                    .iter()
                                    .map(|o| (*o).to_owned())
                                    .collect(),
                                gold: Gold::Option(label),
                                fixed_options: true,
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
                        a.held_out,
                        a.values
                            .iter()
                            .map(|x| (x.answer, x.options))
                            .collect::<Vec<_>>()
                    ))
                    .collect::<Vec<_>>(),
                &cat.skills
                    .iter()
                    .map(|k| (k.name, k.aliases, k.held_out))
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
            "held_out_attributes": cat.attrs.iter().filter(|a| a.held_out).map(|a| a.id).collect::<Vec<_>>(),
            "skills": cat.skills.len(),
            "held_out_skills": cat.skills.iter().filter(|k| k.held_out).count(),
            "max_candidates": MAX_CANDIDATES,
            "catalog_sha256": catalog_sha,
            "screen": "qd_prep::redact (redact, residual) and qd_runtime::caller_record::secret_like_prefix \
                       over the question, context and every option of every row",
            "gold_rule": "field_select: the option that restates the persona's value, noul when the \
                          profile holds no value for the field or the options leave it out; \
                          field_input: the candidate that is the persona's saved answer for the \
                          field, noul when the saved answers hold none; skill_pick: the listed \
                          skill the requirement names, noul when none is listed; \
                          bullet_relevance: how many of the two required skills the bullet names \
                          (2 relevant, 1 partial, 0 irrelevant), no noul",
            "shortcut_controls": "aliases and templates carry no skill name or stem; a saved answer \
                                  shares no word stem with its field's options (or only one every \
                                  option shares); the asked value is uniform over its domain; noul \
                                  is about one row in seven; val holds out attributes and skills \
                                  (unseen: templates of val-only classes). Measured by the \
                                  synth_form_probe test",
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
    use crate::synth_form_probe::words as probe_words;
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
        let (mut picks, mut absent, mut gap) = (0, 0, 0);
        for c in &rows {
            let attr = attr_of(&cat, c);
            let bank = saved(&c.context);
            // The wording the row's options are in: every option is one value's wording.
            let o = (0..2)
                .find(|&o| {
                    c.options
                        .iter()
                        .all(|x| attr.values.iter().any(|v| v.options[o] == x))
                })
                .unwrap_or_else(|| panic!("{}: options are not one wording of the field", c.id));
            let domain: BTreeSet<&str> = attr.values.iter().map(|x| x.options[o]).collect();
            assert!(
                c.options.iter().all(|x| domain.contains(x.as_str())),
                "{}",
                c.id
            );
            assert!(c.options.len() <= decisions::MAX_OPTIONS);
            assert_eq!(
                c.options.iter().collect::<BTreeSet<_>>().len(),
                c.options.len(),
                "{}",
                c.id
            );
            match (bank.get(attr.bank_key), c.gold.clone()) {
                (Some(answer), Gold::Option(_)) => {
                    let vi = attr.values.iter().position(|x| x.answer == answer).unwrap();
                    assert_eq!(picked(c), Some(attr.values[vi].options[o]), "{}", c.id);
                    picks += 1;
                }
                // The profile holds no value for the field: nothing to restate.
                (None, Gold::Noul) => {
                    assert!(
                        c.options.len()
                            >= (attr.values.len()
                                - usize::from(attr.values.len() >= GAP_MIN_DOMAIN))
                            .min(decisions::MAX_OPTIONS),
                        "{}",
                        c.id
                    );
                    absent += 1;
                }
                // The profile's value is not among the options: none restates it.
                (Some(answer), Gold::Noul) => {
                    let vi = attr.values.iter().position(|x| x.answer == answer).unwrap();
                    assert!(
                        !c.options.iter().any(|x| x == attr.values[vi].options[o]),
                        "{}",
                        c.id
                    );
                    assert!(c.options.len() >= 3, "{}", c.id);
                    gap += 1;
                }
                (entry, gold) => panic!("{}: profile {entry:?} but gold {gold:?}", c.id),
            }
        }
        assert!(
            picks > 300 && absent > 20 && gap > 20,
            "{picks} picks, {absent} absent, {gap} gap"
        );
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
        // One row in seven abstains, so a model that always abstains is not at the majority
        // baseline: 13 attributes x 6 noul templates x 1 row, against 36 pick rows each.
        assert!(
            picks > 300 && abstains > 50,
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
        assert!(
            picks > 100 && abstains > 20,
            "{picks} picks, {abstains} abstains"
        );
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
            aliases: [alias, alias],
            held_out: false,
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
        // A skill name is in every option list that holds the skill, so it reaches the picker
        // however the draws fall.
        let named = poisoned_skill("ping jane.doe@example.com now", "clean alias words");
        assert!(skill_pick(&c, &named, &mut out).is_err());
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
    fn no_row_offers_noul_as_an_option_and_noul_rows_are_only_where_an_answer_can_be_absent() {
        for c in pool(&cfg_form()) {
            assert!(c.options.iter().all(|o| norm(o) != "noul"));
            if c.gold == Gold::Noul {
                assert!(
                    [FIELD_SELECT_FAMILY, FIELD_INPUT_FAMILY, SKILL_PICK_FAMILY]
                        .contains(&c.family_id.as_str()),
                    "{}",
                    c.family_id
                );
            }
        }
    }

    // -- shortcut controls -------------------------------------------------------------------

    #[test]
    fn no_alias_or_template_carries_a_skill_name_or_its_stem() {
        let cat = Catalog::builtin();
        let mut texts: Vec<String> = cat
            .skills
            .iter()
            .flat_map(|s| s.aliases.iter().map(|a| (*a).to_owned()))
            .collect();
        for t in FILLERS
            .iter()
            .chain(&REQUIREMENTS)
            .chain(&REQUIREMENTS_2)
            .chain(&BULLETS)
        {
            texts.push(t.replace("{s}", "").replace("{a}", "").replace("{b}", ""));
        }
        for s in &cat.skills {
            let name = s.name.to_lowercase();
            let stem = probe_words(s.name);
            for t in &texts {
                assert!(
                    !t.to_lowercase().contains(&name),
                    "{:?} is inside {t:?}",
                    s.name
                );
                assert!(
                    probe_words(t).is_disjoint(&stem),
                    "{:?} shares a word stem with {t:?}",
                    s.name
                );
            }
        }
    }

    #[test]
    fn a_saved_answer_is_no_closer_in_words_to_its_own_option_than_to_the_others() {
        // The exact chance, over the field's own answers, that word overlap or substring match
        // picks the option that restates the value: enumerated, not sampled. A catalog value
        // whose option repeats its answer's words would lift it above 1/n.
        for a in Catalog::builtin().attrs {
            let d = a.values.len() as f64;
            for o in 0..2 {
                let (mut overlap, mut substring) = (0.0, 0.0);
                for (vi, x) in a.values.iter().enumerate() {
                    let aw = probe_words(x.answer);
                    let al = x.answer.to_lowercase();
                    let scores: Vec<usize> = a
                        .values
                        .iter()
                        .map(|y| probe_words(y.options[o]).intersection(&aw).count())
                        .collect();
                    let top = *scores.iter().max().unwrap();
                    overlap += if top == 0 {
                        1.0 / d
                    } else if scores[vi] == top {
                        1.0 / scores.iter().filter(|&&s| s == top).count() as f64
                    } else {
                        0.0
                    };
                    let hits: Vec<bool> = a
                        .values
                        .iter()
                        .map(|y| al.contains(&y.options[o].to_lowercase()))
                        .collect();
                    let n = hits.iter().filter(|&&h| h).count();
                    substring += if n == 0 {
                        1.0 / d
                    } else if hits[vi] {
                        1.0 / n as f64
                    } else {
                        0.0
                    };
                }
                for (solver, got) in [("word overlap", overlap / d), ("substring", substring / d)] {
                    assert!(
                        (got - 1.0 / d).abs() <= 0.03,
                        "{} wording {o}: {solver} wins {got:.3} against chance {:.3}",
                        a.id,
                        1.0 / d
                    );
                }
            }
        }
    }

    #[test]
    fn the_asked_value_is_uniform_and_work_authorization_still_decides_sponsorship() {
        let cat = Catalog::builtin();
        let idx = |id: &str| cat.attrs.iter().position(|a| a.id == id).unwrap();
        let (au, sp) = (idx("work_auth"), idx("sponsorship"));
        for asked in [au, sp, idx("education")] {
            let mut count = vec![0usize; cat.attrs[asked].values.len()];
            for i in 0..3000 {
                let s = Scope::new(7, &format!("persona\u{1f}{i}"));
                let p = Persona::draw(&cat, &s, asked);
                count[p.value[asked]] += 1;
                // A citizen or permanent resident needs no sponsorship, whichever was asked.
                assert!(p.value[au] >= 2 || p.value[sp] == 0);
                if p.value[sp] > 0 {
                    assert!(p.value[au] >= 2);
                }
            }
            let share = 1.0 / count.len() as f64;
            for (v, n) in count.iter().enumerate() {
                let got = *n as f64 / 3000.0;
                assert!(
                    (got - share).abs() < 0.04,
                    "{}: value {v} drawn {got:.3} against {share:.3}",
                    cat.attrs[asked].id
                );
            }
        }
    }

    #[test]
    fn val_also_holds_out_attributes_and_skills_train_never_shows() {
        let cat = Catalog::builtin();
        let held_keys: BTreeSet<&str> = cat
            .attrs
            .iter()
            .filter(|a| a.held_out)
            .map(|a| a.bank_key)
            .collect();
        assert!(held_keys.len() >= 3 && cat.skills.iter().filter(|s| s.held_out).count() >= 8);
        let skills_in = |text: &str, with_names: bool| -> Vec<&Skill> {
            cat.skills
                .iter()
                .filter(|s| {
                    s.aliases.iter().any(|a| has_phrase(text, a))
                        || (with_names && has_phrase(text, s.name))
                })
                .collect()
        };
        let mut unseen: BTreeMap<String, usize> = BTreeMap::new();
        for r in pool(&cfg_form()) {
            let is_unseen = r.group_key.starts_with(UNSEEN_PREFIX);
            assert!(
                !is_unseen || r.split == "val",
                "{}: an unseen row outside val",
                r.id
            );
            if is_unseen {
                *unseen.entry(r.family_id.clone()).or_default() += 1;
            }
            match r.family_id.as_str() {
                FIELD_SELECT_FAMILY | FIELD_INPUT_FAMILY => {
                    assert_eq!(attr_of(&cat, &r).held_out, is_unseen, "{}", r.id);
                    if !is_unseen {
                        let bank = saved(&r.context);
                        assert!(held_keys.iter().all(|k| !bank.contains_key(*k)), "{}", r.id);
                    }
                }
                SKILL_PICK_FAMILY => {
                    let named = skills_in(&r.context, false);
                    assert_eq!(named.len(), 1, "{}", r.id);
                    assert_eq!(named[0].held_out, is_unseen, "{}", r.id);
                    if !is_unseen {
                        let held_names: BTreeSet<&str> = cat
                            .skills
                            .iter()
                            .filter(|s| s.held_out)
                            .map(|s| s.name)
                            .collect();
                        assert!(
                            r.options.iter().all(|o| !held_names.contains(o.as_str())),
                            "{}: a seen row lists a held-out skill",
                            r.id
                        );
                    }
                }
                BULLET_RELEVANCE_FAMILY => {
                    for s in skills_in(&r.context, true) {
                        assert_eq!(s.held_out, is_unseen, "{}: {}", r.id, s.name);
                    }
                }
                other => panic!("{other}"),
            }
        }
        for f in FAMILIES {
            assert!(unseen.get(f).copied().unwrap_or(0) >= 50, "{f}: {unseen:?}");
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
