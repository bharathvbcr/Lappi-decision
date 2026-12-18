//! `qd-window-rows`: fit a JSONL file of rows to a registration's context window, before the shard
//! writer tokenizes them (ruling D4; `qd_metal::window::run_rows` documents the files).
//!
//! ```text
//! qd-window-rows --registration campaign/<registration>.json --path train|eval --tokenizer <snapshot>/tokenizer.json \
//!     --rows <rows.jsonl> --out <dir>
//! ```
//!
//! Prints the summary (counts and sha256 only). Exit 1 when any row cannot be fitted; nothing is
//! written then.

#[cfg(target_os = "macos")]
mod imp {
    use std::path::PathBuf;
    use std::process::ExitCode;

    use clap::Parser;

    #[derive(Parser, Debug)]
    #[command(
        name = "qd-window-rows",
        about = "Fit rows to a registration's context window"
    )]
    struct Cli {
        /// The registration whose `window.<path>.tokens` is the window.
        #[arg(long)]
        registration: PathBuf,
        /// `train` (training rows, the registration's train window) or `eval` (val and held-out rows,
        /// its eval window). There is no default: the path is always named.
        #[arg(long)]
        path: String,
        /// The snapshot's `tokenizer.json`: the tokenizer `qd serve` prefills with.
        #[arg(long)]
        tokenizer: PathBuf,
        /// Input rows, one JSON object per line with `row_id` and a wire `request`.
        #[arg(long)]
        rows: PathBuf,
        /// Output directory; must not exist.
        #[arg(long)]
        out: PathBuf,
    }

    pub fn main() -> ExitCode {
        let cli = Cli::parse();
        let path = match qd_runtime::window::WindowPath::parse(&cli.path) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("qd-window-rows: {e}");
                return ExitCode::FAILURE;
            }
        };
        let inp = qd_metal::window::RowsInputs {
            registration: &cli.registration,
            path,
            tokenizer: &cli.tokenizer,
            rows: &cli.rows,
            out: &cli.out,
        };
        match qd_metal::window::run_rows(&inp) {
            Ok(s) => {
                println!("{:#}", s.summary);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("qd-window-rows: {e}");
                ExitCode::FAILURE
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    imp::main()
}

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("qd-metal-window-rows: refused: tessl Metal kernels build only on macOS");
    std::process::ExitCode::from(1)
}
