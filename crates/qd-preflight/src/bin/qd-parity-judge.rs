//! `qd-parity-judge OJAS_LOG TORCH_MPS_LOG TORCH_CPU_LOG OUT_JSON`: judge the 0.8B LoRA smoke's
//! three loss logs against bound d' ([`qd_preflight::parity_judge`]). Exit 0 PASS, 1 FAILED,
//! 3 NOT_RUN (a log missing, short or non-finite), 2 a bad command line. The last stdout line is
//! `RESULT: PASS|FAILED|NOT_RUN`.

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (report, code) = qd_preflight::parity_judge::run(&args);
    if code == 2 {
        eprint!("{report}");
    } else {
        print!("{report}");
    }
    ExitCode::from(code)
}
