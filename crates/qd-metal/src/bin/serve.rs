//! `qd-metal-serve` — `qd serve` answering from a release through the Metal backend.
//!
//! ```text
//! cargo run --release -p qd-metal --bin qd-metal-serve -- --release <qd-export release dir>
//! ```
//!
//! Same socket, same JSON-lines protocol, same lifecycle as `qd serve`: every line goes through
//! `qd_runtime::Service::handle_line`. The difference is the runtime it builds: a
//! `MetalBackend` loaded from `--release`, bound to that release by `Runtime::from_release`. The
//! wiring is `qd_metal::serve` ([`qd_metal::serve::release_factory`]).
//!
//! **This loads the model on the GPU** (3.8 GB of bf16 weights) on the first request and again
//! after every idle eviction. The release is opened and checked at startup; a directory that is
//! not a release is refused and nothing binds.
//!
//! # `--idle-timeout-ms`
//!
//! The default is qd-runtime's (`ServiceConfig::default`, ten minutes, `docs/hardening.md` §6).
//! A resident 3.8 GB model is a different trade-off from the 1.1 GB that figure was set for; a
//! longer default is the human's decision (Fable's ruling, item 5), so it is only a flag here.
//!
//! # Exit codes
//!
//! 0 after a clean shutdown; 1 when the release is refused, the socket cannot bind, or the
//! server fails.

#[cfg(target_os = "macos")]
mod imp {
    use std::num::{NonZeroU64, NonZeroUsize};
    use std::path::PathBuf;
    use std::process::ExitCode;
    use std::sync::Arc;
    use std::time::Duration;

    use clap::Parser;

    use qd_metal::lora::{LoraConfig, LoraPins};
    use qd_metal::serve::{MetalBounds, metal_starter, open_release, release_factory};
    use qd_runtime::registry::HeadRegistry;
    use qd_runtime::render::RenderCaps;
    use qd_runtime::runtime::RuntimeConfig;
    use qd_runtime::serve::{ServeOptions, Server};
    use qd_runtime::service::{Service, ServiceConfig};

    /// `--max-tokens`'s default. The digest scratch the Metal model keeps between digests is bounded
    /// by a state of `qd_metal::model::DIGEST_SCRATCH_RETAIN_TOKENS` tokens, so a test holds this
    /// default at or below that, or the default context would re-fault its scratch on every digest.
    const DEFAULT_MAX_TOKENS: NonZeroUsize = NonZeroUsize::new(16_384).unwrap();

    /// A qd-runtime duration default in whole milliseconds. Its defaults are minutes and seconds; a
    /// zero one is a bug in the default, said loudly rather than coerced (the class this file's flags
    /// close for callers).
    fn nonzero_ms(d: Duration, what: &str) -> NonZeroU64 {
        NonZeroU64::new(u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
            .unwrap_or_else(|| panic!("qd-runtime's default {what} is zero milliseconds"))
    }

    /// qd-runtime's idle eviction, in milliseconds: the flag's default is read from it, not copied.
    fn default_idle_timeout_ms() -> NonZeroU64 {
        nonzero_ms(ServiceConfig::default().idle_timeout, "idle_timeout")
    }

    fn default_request_timeout_ms() -> NonZeroU64 {
        nonzero_ms(ServiceConfig::default().request_timeout, "request_timeout")
    }

    fn default_max_in_flight() -> NonZeroUsize {
        NonZeroUsize::new(ServiceConfig::default().max_in_flight)
            .expect("qd-runtime's default max_in_flight is non-zero")
    }

    #[derive(Parser, Debug)]
    #[command(
        name = "qd-metal-serve",
        about = "qd serve with the Metal backend: one warm runtime over a qd-export release, behind a Unix socket"
    )]
    pub struct Cli {
        /// The release directory `qd-export` wrote (release_manifest.json, config.json,
        /// model.safetensors, tokenizer.json, calibration.json).
        #[arg(long, value_name = "DIR")]
        pub release: PathBuf,

        /// Socket to listen on. Defaults to $HOME/Library/Caches/qd/qd.sock, as `qd serve`.
        #[arg(long, value_name = "PATH")]
        pub socket: Option<PathBuf>,

        /// Drop the warm runtime (and the model) after this long with no request. Defaults to
        /// qd-runtime's 10 minutes unless `--keep-warm` is set (which disables idle eviction
        /// unless `--idle-timeout-ms` is also explicitly specified).
        #[arg(long, value_name = "MS")]
        pub idle_timeout_ms: Option<NonZeroU64>,

        /// Eagerly load the model at startup before accepting requests and disable idle eviction
        /// (unless `--idle-timeout-ms` is explicitly set) so cold ~4.7s loads never breach caller
        /// timeouts.
        #[arg(long, default_value_t = false)]
        pub keep_warm: bool,

        /// Wall clock for one request, end to end.
        #[arg(long, value_name = "MS", default_value_t = default_request_timeout_ms())]
        pub request_timeout_ms: NonZeroU64,

        /// Concurrent in-flight requests. Beyond this the runtime replies `overloaded`.
        #[arg(long, value_name = "N", default_value_t = default_max_in_flight())]
        pub max_in_flight: NonZeroUsize,

        /// Concurrent connections. Beyond this a connection is told `overloaded` and closed.
        #[arg(long, value_name = "N", default_value_t = NonZeroUsize::new(64).unwrap())]
        pub max_connections: NonZeroUsize,

        /// Backend jobs that may wait for the GPU thread. Beyond this a job is refused `overloaded`.
        #[arg(long, value_name = "N", default_value_t = NonZeroUsize::new(8).unwrap())]
        pub queue_capacity: NonZeroUsize,

        /// Prefills and snapshots the backend holds at once (LRU beyond this). Defaults above
        /// `max_in_flight` (32 > 8) so concurrent requests sharing contexts do not thrash cache.
        #[arg(long, value_name = "N", default_value_t = NonZeroUsize::new(32).unwrap())]
        pub max_entries: NonZeroUsize,

        /// Longest prefix + continuation the backend serves, in tokens.
        #[arg(long, value_name = "TOKENS", default_value_t = DEFAULT_MAX_TOKENS)]
        pub max_tokens: NonZeroUsize,

        /// Explicit byte cap on thread-local `DIGEST_SCRATCH` retention (defaults to 256 MiB).
        #[arg(long, value_name = "BYTES")]
        pub digest_scratch_cap_bytes: Option<NonZeroUsize>,

        /// How long one backend job (a prefill or a decode) may take before it is `deadline_exceeded`.
        #[arg(long, value_name = "MS", default_value_t = NonZeroU64::new(30_000).unwrap())]
        pub job_timeout_ms: NonZeroU64,

        /// Optional adapter-only LoRA safetensors file served at runtime without mutating base weights.
        #[arg(long, value_name = "PATH")]
        pub lora_adapter: Option<PathBuf>,

        /// Pinned LoRA rank `r` (required with `--lora-adapter`).
        #[arg(long, value_name = "N")]
        pub lora_rank: Option<NonZeroUsize>,

        /// Pinned LoRA scaling `alpha` (required with `--lora-adapter`).
        #[arg(long, value_name = "F32")]
        pub lora_alpha: Option<f32>,

        /// Pinned base model weight hash (defaults to the release's `weight_hash` when omitted).
        #[arg(long, value_name = "HEX")]
        pub lora_base_hash: Option<String>,

        /// Optional expected SHA-256 hex digest of `--lora-adapter`.
        #[arg(long, value_name = "HEX")]
        pub lora_sha256: Option<String>,

        /// The registration whose `window.serve.tokens` this release serves at (ruling R8: the
        /// eval and serve window, 4,096 for registration 1). Every request's context is then cut from
        /// its end to that window, by the rule the training rows were cut by (`qd_runtime::window`).
        /// Without it nothing is cut.
        #[arg(long, value_name = "JSON")]
        pub window_registration: Option<PathBuf>,
    }

    impl Cli {
        fn effective_idle_timeout(&self) -> Duration {
            match self.idle_timeout_ms {
                Some(ms) => Duration::from_millis(ms.get()),
                None if self.keep_warm => Duration::MAX,
                None => Duration::from_millis(default_idle_timeout_ms().get()),
            }
        }

        fn resolve_lora(&self, release_weight_hash: &str) -> Result<Option<LoraConfig>, String> {
            let Some(adapter_path) = self.lora_adapter.clone() else {
                if self.lora_rank.is_some()
                    || self.lora_alpha.is_some()
                    || self.lora_base_hash.is_some()
                    || self.lora_sha256.is_some()
                {
                    return Err(
                        "--lora-rank/--lora-alpha/--lora-base-hash/--lora-sha256 require --lora-adapter"
                            .into(),
                    );
                }
                return Ok(None);
            };
            let rank = self
                .lora_rank
                .ok_or("--lora-adapter requires --lora-rank")?
                .get();
            let alpha = self
                .lora_alpha
                .ok_or("--lora-adapter requires --lora-alpha")?;
            let base_hash = self
                .lora_base_hash
                .clone()
                .unwrap_or_else(|| release_weight_hash.to_string());
            let pins = LoraPins {
                base_hash,
                adapter_sha256: self.lora_sha256.clone(),
                rank,
                alpha,
            };
            pins.validate().map_err(|e| e.to_string())?;
            Ok(Some(LoraConfig { adapter_path, pins }))
        }
    }

    fn default_socket_path() -> Option<PathBuf> {
        let home = std::env::var_os("HOME")?;
        Some(
            PathBuf::from(home)
                .join("Library")
                .join("Caches")
                .join("qd")
                .join("qd.sock"),
        )
    }

    fn run(cli: Cli) -> Result<(), String> {
        let release = open_release(&cli.release).map_err(|e| format!("{e}; nothing was served"))?;
        // Full precision only. A present but unbound head refuses startup; a release with no
        // choice-head files serves letter slots as before.
        let choice = qd_metal::choice::load(release.dir(), release.calibration())
            .map_err(|e| format!("{e}; nothing was served"))?;
        let socket = cli.socket.clone().or_else(default_socket_path).ok_or(
            "no --socket given and $HOME is unset, so there is no default path to listen on",
        )?;
        let lora = cli
            .resolve_lora(release.weight_hash())
            .map_err(|e| format!("{e}; nothing was served"))?;
        let bounds = MetalBounds {
            queue_capacity: cli.queue_capacity.get(),
            max_entries: cli.max_entries.get(),
            max_tokens: cli.max_tokens.get(),
            job_timeout: Duration::from_millis(cli.job_timeout_ms.get()),
            digest_scratch_cap_bytes: cli.digest_scratch_cap_bytes.map(NonZeroUsize::get),
        };
        let caps = RenderCaps::DEFAULT;
        let window = cli
            .window_registration
            .as_deref()
            .map(|p| {
                qd_runtime::window::Window::from_registration_file(
                    p,
                    qd_runtime::window::WindowPath::Serve,
                )
            })
            .transpose()
            .map_err(|e| format!("{e}; nothing was served"))?;
        let factory = release_factory(
            release.clone(),
            HeadRegistry::new(),
            caps,
            window,
            metal_starter(bounds, choice, lora),
        );
        let idle_timeout = cli.effective_idle_timeout();
        let cfg = ServiceConfig {
            runtime: RuntimeConfig {
                caps,
                enable_reference_backend: false,
            },
            idle_timeout,
            request_timeout: Duration::from_millis(cli.request_timeout_ms.get()),
            max_in_flight: cli.max_in_flight.get(),
        };
        let service = Arc::new(Service::with_factory(cfg, factory));
        if cli.keep_warm {
            service
                .warm_up()
                .map_err(|e| format!("keep-warm startup failed: {e}; nothing was served"))?;
        }
        let mut options = ServeOptions::new(socket);
        options.max_connections = cli.max_connections.get();
        let server = Server::bind(Arc::clone(&service), options)
            .map_err(|e| format!("could not bind the socket: {e}"))?;
        let idle_desc = if idle_timeout == Duration::MAX {
            "disabled (keep-warm)".to_string()
        } else {
            format!("{} ms", idle_timeout.as_millis())
        };
        let load_desc = if cli.keep_warm {
            "model pre-warmed at startup"
        } else {
            "the model loads on the first request"
        };
        eprintln!(
            "qd-metal-serve: listening on {} (release {}, weight_hash {}, calibration {}; idle \
         eviction {idle_desc}, request timeout {} ms; {load_desc})",
            server.socket_path().display(),
            release.dir().display(),
            release.weight_hash(),
            release.calibration().hash(),
            cli.request_timeout_ms,
        );
        match release.trained_families() {
            Some(families) => eprintln!(
                "qd-metal-serve: admits the tasks the release was trained on: {}",
                families.join(", ")
            ),
            None => eprintln!(
                "qd-metal-serve: the release does not record trained_families, so every request is \
             refused as task_not_trained; re-export it with qd-export --train-manifest"
            ),
        }
        server.run().map_err(|e| format!("serve failed: {e}"))
    }

    pub fn main() -> ExitCode {
        match run(Cli::parse()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("qd-metal-serve: {e}");
                ExitCode::from(1)
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn the_idle_timeout_default_is_qd_runtimes_not_a_new_one() {
            let cli = Cli::try_parse_from(["qd-metal-serve", "--release", "/r"]).unwrap();
            assert!(!cli.keep_warm);
            assert_eq!(cli.idle_timeout_ms, None);
            assert_eq!(
                cli.effective_idle_timeout(),
                ServiceConfig::default().idle_timeout
            );
            assert_eq!(
                Duration::from_millis(cli.request_timeout_ms.get()),
                ServiceConfig::default().request_timeout
            );
            assert_eq!(
                cli.max_in_flight.get(),
                ServiceConfig::default().max_in_flight
            );
            assert!(
                cli.max_entries.get() > cli.max_in_flight.get(),
                "default max_entries ({}) must exceed max_in_flight ({})",
                cli.max_entries.get(),
                cli.max_in_flight.get()
            );
            assert_eq!(
                (
                    cli.queue_capacity.get(),
                    cli.max_entries.get(),
                    cli.max_tokens.get(),
                    cli.job_timeout_ms.get()
                ),
                (8, 32, 16_384, 30_000)
            );
        }

        #[test]
        fn keep_warm_disables_idle_eviction_unless_explicitly_overridden() {
            let cli =
                Cli::try_parse_from(["qd-metal-serve", "--release", "/r", "--keep-warm"]).unwrap();
            assert!(cli.keep_warm);
            assert_eq!(cli.effective_idle_timeout(), Duration::MAX);

            let with_timeout = Cli::try_parse_from([
                "qd-metal-serve",
                "--release",
                "/r",
                "--keep-warm",
                "--idle-timeout-ms",
                "3600000",
            ])
            .unwrap();
            assert!(with_timeout.keep_warm);
            assert_eq!(
                with_timeout.effective_idle_timeout(),
                Duration::from_millis(3_600_000)
            );
        }

        #[test]
        fn the_release_is_required() {
            assert!(Cli::try_parse_from(["qd-metal-serve"]).is_err());
            let cli = Cli::try_parse_from([
                "qd-metal-serve",
                "--release",
                "/r",
                "--idle-timeout-ms",
                "3600000",
            ])
            .unwrap();
            assert_eq!(cli.idle_timeout_ms.map(NonZeroU64::get), Some(3_600_000));
        }

        /// Fail-first (audit 2026-10-03, M4): a zero bound used to parse. `--max-in-flight 0` and
        /// `--max-connections 0` were then coerced to 1, `--queue-capacity/--max-entries/--max-tokens 0`
        /// were refused only by the first request after the socket was bound, and a zero timeout was
        /// refused nowhere (`--idle-timeout-ms 0` reloads the model on every request).
        #[test]
        fn a_zero_bound_is_refused_before_anything_binds() {
            for flag in [
                "--idle-timeout-ms",
                "--request-timeout-ms",
                "--max-in-flight",
                "--max-connections",
                "--queue-capacity",
                "--max-entries",
                "--max-tokens",
                "--digest-scratch-cap-bytes",
                "--job-timeout-ms",
            ] {
                assert!(
                    Cli::try_parse_from(["qd-metal-serve", "--release", "/r", flag, "0"]).is_err(),
                    "{flag} 0 was accepted"
                );
                assert!(
                    Cli::try_parse_from(["qd-metal-serve", "--release", "/r", flag, "1"]).is_ok(),
                    "{flag} 1 was refused"
                );
            }
        }

        /// The default context must keep its digest scratch between digests (Fable ruling 2, #1):
        /// a default above the model's retain bound re-faults a ~423 MB scratch three times per
        /// decision. Guards the two numbers against drifting apart.
        #[test]
        fn the_default_max_tokens_is_within_the_digest_scratch_retain_bound() {
            let cli = Cli::try_parse_from(["qd-metal-serve", "--release", "/r"]).unwrap();
            assert_eq!(cli.max_tokens, DEFAULT_MAX_TOKENS);
            let retain = usize::try_from(qd_metal::model::DIGEST_SCRATCH_RETAIN_TOKENS).unwrap();
            assert!(
                DEFAULT_MAX_TOKENS.get() <= retain,
                "--max-tokens defaults to {DEFAULT_MAX_TOKENS}, past the {retain}-token retain bound"
            );
        }

        #[test]
        fn a_directory_that_is_not_a_release_binds_nothing() {
            let dir =
                std::env::temp_dir().join(format!("qdm-serve-notrelease-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let socket = dir.join("s.sock");
            let cli = Cli::try_parse_from([
                "qd-metal-serve",
                "--release",
                dir.to_str().unwrap(),
                "--socket",
                socket.to_str().unwrap(),
            ])
            .unwrap();
            let e = run(cli).unwrap_err();
            assert!(e.contains("release refused (manifest)"), "{e}");
            assert!(
                !socket.exists(),
                "a refused release must not leave a socket behind"
            );
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }
}

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    imp::main()
}

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("qd-metal-serve: refused: tessl Metal kernels build only on macOS");
    std::process::ExitCode::from(1)
}
