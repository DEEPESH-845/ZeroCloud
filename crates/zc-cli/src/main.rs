mod api;
mod check;
mod doctor;
mod fit_cmd;
mod gate_cmd;
mod hf;
mod machine;
mod mcp;
mod plan_cmd;
mod serve;
mod share;
mod verify;

const HELP: &str = "\
zc - what can this machine run, and how fast?

EXAMPLES
    zc                    browse what this machine can run  (arrows, ? for keys)
    zc check --top 5      the five best fits, as plain text
    zc check --json       the same data, for a script or an agent
    zc check --card       a link to a shareable card of the result
    zc verify qwen3:1.7b  run the model for real and compare
    zc check Qwen/Qwen3-4B  will a model outside the catalog fit? (fetches)
    zc plan qwen3-8b --context 32K
                          what would it take to run this well?
    zc serve              the same answers over HTTP on 127.0.0.1
    zc serve --mcp        ...or as MCP tools for an AI agent (stdio)
    zc doctor             a paste-ready report for a bug

USAGE
    zc [check] [--json | --card] [--kv f16|q8|q4] [--top N] [--all]
               [--tui | --no-tui]
                          probe hardware and predict model performance
    zc check <hf-repo-id> will one model that is not in the catalog fit?
                          the only command that touches the network
    zc plan MODEL [--context N] [--quant Q] [--kv f16|q8|q4] [--target-tps T]
            [--json]
                          how much memory and bandwidth would this model need?
    zc serve [--port N | --mcp]
                          answer check and plan for other programs, locally
    zc verify [MODEL] [--runtime NAME]
                          run a real model and compare against the prediction
    zc fit                fitted coefficients, and the evidence behind them
    zc gate               how wrong have we been? (non-zero until it passes)
    zc share [--record FILE] [--print]
                          submit your last `zc verify` measurement upstream
    zc doctor             everything probed, measured and concluded, as Markdown
    zc --help

Both commands benchmark the hardware first: ~2s on a fast laptop, longer
where the disk is slow. Nothing leaves this machine and no connection is
opened, with one exception you have to ask for by name: `zc check
<hf-repo-id>` reads that repo's public metadata from huggingface.co, and
prints each URL before fetching it. `zc serve` listens on 127.0.0.1 only and
still opens no outbound connection. `zc verify` writes only to
crates/zc-model/data/calibration/local.jsonl.

zc check
    PRECONDITIONS  none. No runtime and no model files required, and no
                   network unless you pass an <hf-repo-id>.
    SIDE EFFECTS   reads a large existing file on the model volume to measure
                   uncached disk. Creates a scratch file only if none is found.
                   Runs nvidia-smi / lspci / powershell read-only to find GPUs,
                   each abandoned after 4s.
    EXIT CODES     0 always.
    AGENT USAGE    One row per model by default: the highest-fidelity
                   quantisation with the best verdict, since bytes per
                   parameter is measured and model quality is not.
                   Rows are ranked verdict, then decode speed, then context -
                   every term measured or derived, never a blended score.
                   `--all` lists every quantisation; `--top N` (default 20)
                   sets the row limit and applies on top of it, so
                   `--all --top 3` is three rows drawn from every
                   quantisation. The cut applies to `--json` identically, and
                   `.assumptions.total_rows` reports how many rows existed
                   before it.
    INTERACTIVE    On a terminal, `zc check` opens a browsable table:
                   arrows or j/k move, enter shows how a number was derived,
                   / filters by name, s sorts, a toggles every quantisation,
                   ? lists the keys, q quits and leaves the report in your
                   scrollback. Piped, redirected, or with --json it prints
                   plain text instead -- byte for byte what it always has.
                   --tui forces it on where the terminal is not detected,
                   --no-tui forces it off, and ZC_ASCII=1 swaps the
                   box-drawing glyphs for ASCII on terminals that need it.
                   `zc check --json` emits one object:
                   .schema                     integer, bumped when this breaks
                   .machine.{cpu,memory,env,storage,gpus,budget}
                   .machine.storage.{model_dir,mount}
                                               home-relative (`~/...`), so a
                                                report you attach carries no
                                                account name. Schema 2.
                   .machine.gpus[]             name, vendor, vram_bytes (0 for
                                                integrated - it shares system
                                                memory rather than adding any),
                                                bw_gbs, bw_measured
                   .measured.{ram,compute,disk} disk is null if unmeasurable
                   .assumptions                backend, bandwidths, prompt len
                   .models[]                    id, quant, verdict, decode_tok_s
                                                {low,high}, max_context, ttft_s,
                                                confidence, resident_fraction
                   verdict is one of good|usable|slow|wont_fit|unknown.
                   unknown: it fits, but its speed needs a bandwidth this
                   machine did not yield, so decode_tok_s holds nulls.
                   `--card` prints one URL instead: a page on the project site
                   that draws the top rows (at most 8) as a card to share. The
                   result rides in the part after `#`, which a browser never
                   sends to the server; it carries the CPU, memory, backend,
                   bandwidth and rows, and no path, hostname or serial.
                   ttft_s and prefill_tok_s are null until `zc verify` has
                   measured this backend - they are never derived.

zc plan MODEL [--context N] [--quant Q] [--kv f16|q8|q4] [--target-tps T]
    PRECONDITIONS  none. No network, no runtime, no model files required.
    SIDE EFFECTS   benchmarks memory and compute, in order to say how far short
                   of the requirement this machine falls. The disk is measured,
                   as `zc check` does, only if --context is under 2048 and a
                   model that just fits would still read from it.
    EXIT CODES     0 planned, 1 no such model or quantisation, 2 bad argument
                   or a context past what the model was trained for.
    AGENT USAGE    The inverse of `zc check`: starts from a model and reports
                   what running it would take, rather than starting from the
                   machine. One row per quantisation, or one with --quant.
                   MODEL is an exact catalog id or an unambiguous substring;
                   an ambiguous one is refused rather than guessed.
                   --context accepts 4096 or 32K, and defaults to 4096, which
                   is Ollama's default. --target-tps defaults to 10, the rate
                   `zc check` treats as the floor of comfortable.
                   'needs' is memory bandwidth in GB/s, derived by inverting
                   decode = eta x bandwidth / active_bytes. It is deliberately
                   not a GPU model name: a name is a lookup, and a bandwidth
                   is checkable against a spec sheet.

zc serve [--port N | --mcp]
    PRECONDITIONS  none. Port 8765 by default; --port 0 picks a free one.
    SIDE EFFECTS   benchmarks this machine once -- at start-up over HTTP, on
                   the first tool call over MCP -- and answers every request
                   from that one measurement until it exits. Binds 127.0.0.1
                   only; a request whose Host is not a loopback name is
                   refused (DNS rebinding), and no CORS header is sent.
    EXIT CODES     1 if the port cannot be bound; otherwise runs until stopped.
    AGENT USAGE    HTTP, GET only, JSON bodies, errors as {\"error\": \"...\"}:
                   /v1/check  ?model= &top= &all_quants= &kv=
                              the `zc check --json` document; model narrows
                              to ids containing it (404 if none do)
                   /v1/plan   ?model= &context= &quant= &kv= &target_tps=
                              the `zc plan --json` document
                   /health    {\"ok\": true, \"version\": ...}
                   Unknown parameters are 400, like unknown flags.
                   --mcp speaks Model Context Protocol over stdio (revisions
                   2024-11-05 through 2026-07-28) with two tools, `check` and
                   `plan`, taking the same parameters and returning the same
                   JSON. For a client config: {\"command\": \"zc\",
                   \"args\": [\"serve\", \"--mcp\"]}.
                   The listening address goes to stderr, stdout stays empty.

zc doctor
    PRECONDITIONS  none. Same probe and benchmark as `zc check`.
    SIDE EFFECTS   same as `zc check`.
    EXIT CODES     0 always.
    AGENT USAGE    Markdown for a bug report: raw probe readings alongside the
                   struct derived from them, the full bandwidth-vs-threads
                   curve, and the fitted coefficients. Carries no hostname,
                   username, serial, MAC or IP; paths are rewritten to `~`.

zc verify [MODEL] [--runtime NAME]
    PRECONDITIONS  a local runtime that reports its own prefill/decode timings:
                   ollama (:11434), llamacpp (:8080), lmstudio (:1234).
                   Override with OLLAMA_HOST, LLAMA_SERVER_HOST or
                   LMSTUDIO_HOST.
                   vLLM, MLX and Docker Model Runner are detected and reported
                   but refused: their APIs report no timing split, so a rate
                   measured through them would include HTTP and scheduling.
    SIDE EFFECTS   runs one warm-up and one measured generation, then appends
                   one line to data/calibration/local.jsonl. Nothing is sent
                   anywhere.
    EXIT CODES     0 measured, 1 runtime error, 2 nothing usable to measure.
    AGENT USAGE    MODEL is a name prefix; the smallest installed model is the
                   default. Ollama can measure any model it has; the others
                   report no attention geometry, so their models must match a
                   catalog entry or the run is refused rather than guessed.";

/// Version, printed by `--version`. Comes from the workspace `Cargo.toml`, so
/// a released binary can never disagree with the tag it was built from.
const VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() {
    // Rust ignores SIGPIPE so writes fail with EPIPE, and `println!` panics on
    // a failed write. `zc check | head` therefore ended in a panic message and
    // a backtrace hint -- for a tool whose output is meant to be piped into
    // `head`, `less` and `grep`, that reads as a crash. Restoring the default
    // disposition makes the process exit quietly when the reader goes away,
    // which is what every other CLI does.
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }

    let mut args: Vec<String> = std::env::args().skip(1).collect();
    // Global flags are stripped before dispatch so they may appear anywhere.
    let as_json = take_flag(&mut args, "--json");
    let runtime = take_value(&mut args, "--runtime");
    let kv_arg = take_value(&mut args, "--kv");
    let kv = match &kv_arg {
        Some(v) => match zc_model::KvPrecision::parse(v) {
            Some(p) => p,
            None => {
                eprintln!("unknown --kv value '{v}' (expected f16, q8 or q4)");
                std::process::exit(2);
            }
        },
        None => zc_model::KvPrecision::DEFAULT,
    };
    // `--all` means both: every quantisation, and no row limit.
    let show_all = take_flag(&mut args, "--all");
    let top_arg = take_value(&mut args, "--top");
    let top = match &top_arg {
        Some(v) => match v.parse::<usize>() {
            Ok(n) if n > 0 => Some(n),
            _ => {
                eprintln!("--top needs a positive number, got '{v}'");
                std::process::exit(2);
            }
        },
        None if show_all => None,
        None => Some(check::DEFAULT_TOP),
    };
    // `share` reads a record file rather than measuring, so both of its flags
    // are stripped here with the other globals and never reach the probe.
    let record = take_value(&mut args, "--record");
    let print_only = take_flag(&mut args, "--print");
    let context = take_value(&mut args, "--context");
    let quant = take_value(&mut args, "--quant");
    let target_tps = take_value(&mut args, "--target-tps");
    let force_tui = take_flag(&mut args, "--tui");
    let no_tui = take_flag(&mut args, "--no-tui");
    let card = take_flag(&mut args, "--card");
    let port = take_value(&mut args, "--port");
    let mcp = take_flag(&mut args, "--mcp");
    let cmd = args.first().map(String::as_str).unwrap_or("check");

    if matches!(cmd, "-h" | "--help" | "help") {
        println!("{HELP}");
        return;
    }
    if matches!(cmd, "-V" | "--version" | "version") {
        println!("zc {VERSION}");
        return;
    }
    // Anything still starting with `-` was not a flag we know. Silently
    // ignoring it is the worse failure: `zc check --josn` would print a normal
    // report and the user would never learn the flag did nothing.
    if let Some(bad) = args.iter().find(|a| a.starts_with('-')) {
        eprintln!("unknown option '{bad}' -- run `zc --help`");
        std::process::exit(2);
    }
    // A known flag on a command that ignores it fails exactly the way an
    // unknown flag did: `zc doctor --json` printed Markdown and exited 0, so
    // an agent piping it into `jq` got a parse error rather than being told
    // the flag does not apply there. Same rule, same message shape.
    let supplied = [
        ("--json", as_json),
        ("--runtime", runtime.is_some()),
        ("--kv", kv_arg.is_some()),
        ("--top", top_arg.is_some()),
        ("--all", show_all),
        ("--record", record.is_some()),
        ("--print", print_only),
        ("--context", context.is_some()),
        ("--quant", quant.is_some()),
        ("--target-tps", target_tps.is_some()),
        ("--tui", force_tui),
        ("--no-tui", no_tui),
        ("--card", card),
        ("--port", port.is_some()),
        ("--mcp", mcp),
    ];
    for (flag, present) in supplied {
        if present && !accepts(cmd, flag) {
            eprintln!("`zc {cmd}` does not take {flag} -- run `zc --help`");
            std::process::exit(2);
        }
    }

    // `fit` and `gate` read a file; no hardware probe needed.
    if cmd == "fit" {
        std::process::exit(fit_cmd::run());
    }
    if cmd == "gate" {
        std::process::exit(gate_cmd::run());
    }
    if cmd == "share" {
        std::process::exit(share::run(record.as_deref(), print_only));
    }
    if cmd == "serve" {
        let fit = zc_model::Fit::from_text(&fit_cmd::read_text(&fit_cmd::sources()));
        if mcp {
            if port.is_some() {
                eprintln!("--mcp speaks over stdio and takes no --port");
                std::process::exit(2);
            }
            std::process::exit(mcp::run(&fit));
        }
        let port = match port.as_deref().map(str::parse::<u16>) {
            None => serve::DEFAULT_PORT,
            Some(Ok(p)) => p,
            Some(Err(_)) => {
                eprintln!("--port wants a number from 0 to 65535, got '{}'", port.unwrap_or_default());
                std::process::exit(2);
            }
        };
        // Bind before benchmarking: a port already in use should cost the
        // user nothing but the message.
        let listener = match serve::bind(port) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("cannot listen on 127.0.0.1:{port}: {e}");
                std::process::exit(1);
            }
        };
        let m = machine::probe();
        std::process::exit(serve::run(listener, &m, &fit));
    }
    if !matches!(cmd, "check" | "verify" | "doctor" | "plan") {
        match did_you_mean(cmd) {
            Some(c) => eprintln!("unknown command '{cmd}' -- did you mean `zc {c}`?"),
            None => eprintln!("unknown command '{cmd}' -- run `zc --help`"),
        }
        std::process::exit(2);
    }

    // Fail before benchmarking, not after: a user without a runtime should not
    // sit through the benchmark only to be told to install one.
    let runtime = if cmd == "verify" {
        match verify::precheck(runtime.as_deref()) {
            Ok(rt) => Some(rt),
            Err(code) => std::process::exit(code),
        }
    } else {
        None
    };

    // The TUI opens only when a human is at both ends of the pipe. Every other
    // path -- a pipe, a redirect, --json, CI, an agent -- takes the static
    // renderer and gets exactly what it always got. stdin matters as much as
    // stdout: raw mode needs a real terminal to read keys from, and `zc < /dev/null`
    // would otherwise open a screen nobody can drive.
    let interactive = std::io::IsTerminal::is_terminal(&std::io::stdout())
        && std::io::IsTerminal::is_terminal(&std::io::stdin())
        && !as_json
        && !no_tui
        && !std::env::var("TERM").is_ok_and(|t| t == "dumb");
    // Requested and impossible is an error, never a silent downgrade -- the
    // standing rule about substituting a fallback for the thing that was asked
    // for applies to the interface as much as to a measurement.
    if card && (as_json || force_tui) {
        eprintln!("--card prints a link; it does not combine with --json or --tui");
        std::process::exit(2);
    }
    if force_tui && !interactive {
        eprintln!("--tui needs an interactive terminal on both stdin and stdout");
        std::process::exit(2);
    }
    // A repository id after `check` asks about a model the catalog does not
    // have. It is the one path that opens an outbound connection, so it never
    // opens the TUI -- the fetch and its two URLs must be visible.
    let hf_repo = args
        .get(1)
        .filter(|_| cmd == "check")
        .filter(|a| hf::looks_like_repo_id(a))
        .cloned();
    if hf_repo.is_some() && (as_json || card) {
        eprintln!("`zc check <hf-repo-id>` has no --json or --card output yet -- it reports memory");
        eprintln!("only, and the shape is not settled. Drop --json, or use a catalog id.");
        std::process::exit(2);
    }
    let tui = cmd == "check" && interactive && hf_repo.is_none() && !card;

    // `zc plan` needs a model, and its own flags parsed before the benchmark
    // runs -- a typo should not cost the user two seconds of probing first.
    let plan_args = if cmd == "plan" {
        let Some(model) = args.get(1).cloned() else {
            eprintln!("`zc plan` needs a model: `zc plan qwen3-8b --context 32K`");
            std::process::exit(2);
        };
        let ctx = match context.as_deref().map(plan_cmd::parse_ctx) {
            Some(None) => {
                eprintln!(
                    "--context wants a token count like 4096 or 32K, got '{}'",
                    context.unwrap_or_default()
                );
                std::process::exit(2);
            }
            other => other.flatten(),
        };
        let tps = match target_tps.as_deref().map(str::parse::<f64>) {
            Some(Ok(v)) if v > 0.0 && v.is_finite() => Some(v),
            None => None,
            _ => {
                eprintln!(
                    "--target-tps wants a positive number, got '{}'",
                    target_tps.unwrap_or_default()
                );
                std::process::exit(2);
            }
        };
        if let Err((code, msg)) = plan_cmd::precheck(&model, ctx, quant.as_deref()) {
            eprintln!("{msg}");
            std::process::exit(code);
        }
        Some((model, ctx, tps))
    } else {
        None
    };

    // Fetched before the benchmark: a mistyped repository, or no network,
    // should cost a request and not two seconds of measuring first.
    let fetched = hf_repo.as_deref().map(|id| {
        hf::fetch_model(id).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1)
        })
    });

    // Both subcommands need the same measured facts, and measuring twice could
    // give two different answers if thermal state shifted between them.
    let mut m = if plan_args.is_some() { machine::probe_without_disk() } else { machine::probe() };

    let fit = zc_model::Fit::from_text(&fit_cmd::read_text(&fit_cmd::sources()));

    let code = match runtime {
        Some(rt) => verify::run(&m, rt.as_ref(), &fit, kv, args.get(1).map(String::as_str)),
        None if cmd == "doctor" => doctor::run(&m, &fit, kv),
        None if cmd == "plan" => {
            let (model, ctx, tps) = plan_args.expect("plan args parsed above");
            plan_cmd::run(&mut m, &fit, kv, &model, ctx, quant.as_deref(), tps, as_json)
        }
        None if fetched.is_some() => check::run_hf(&m, kv, &fetched.expect("fetched above")),
        None => check::run(&m, &fit, kv, top, show_all, as_json, tui, card),
    };
    std::process::exit(code);
}

/// The closest command name, if one is close enough to be worth suggesting.
///
/// Plain Levenshtein over a six-item list; a fuzzy-match dependency for this
/// would be absurd. The distance cap is the point: suggesting `share` for
/// `xyzzy` is worse than saying nothing at all.
fn did_you_mean(input: &str) -> Option<&'static str> {
    const CMDS: &[&str] = &["check", "verify", "fit", "gate", "share", "doctor", "plan", "serve"];
    CMDS.iter()
        .map(|c| (*c, distance(input, c)))
        .filter(|(c, d)| *d <= 2 && *d < c.len())
        .min_by_key(|(_, d)| *d)
        .map(|(c, _)| c)
}

fn distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            let sub = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + sub);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Which flags each command actually reads.
///
/// Kept as one table rather than a check at each use site, because the failure
/// this prevents is a *missing* check: every flag is stripped globally so it
/// may appear anywhere, and a command that never looks at one would otherwise
/// accept it in silence.
fn accepts(cmd: &str, flag: &str) -> bool {
    let ok: &[&str] = match cmd {
        "check" => &["--json", "--card", "--kv", "--top", "--all", "--tui", "--no-tui"],
        "verify" => &["--runtime", "--kv"],
        "doctor" => &["--kv"],
        "share" => &["--record", "--print"],
        "plan" => &["--context", "--quant", "--kv", "--target-tps", "--json"],
        // Parameters arrive per request; only the transport is chosen here.
        "serve" => &["--port", "--mcp"],
        // `fit` and `gate` read the calibration file and report it. Neither
        // predicts anything, so no prediction flag applies.
        _ => &[],
    };
    ok.contains(&flag)
}

/// Remove `flag` and the value after it, if present.
///
/// A flag with nothing after it is an error, not an absent flag: `zc check
/// --top` used to fall through to the default of 20, so a user who meant
/// `--top 50` got 20 rows and no indication that anything was wrong.
fn take_value(args: &mut Vec<String>, flag: &str) -> Option<String> {
    let i = args.iter().position(|a| a == flag)?;
    args.remove(i);
    if i >= args.len() {
        eprintln!("{flag} needs a value");
        std::process::exit(2);
    }
    Some(args.remove(i))
}

/// Remove `flag` from `args` if present, reporting whether it was there.
fn take_flag(args: &mut Vec<String>, flag: &str) -> bool {
    match args.iter().position(|a| a == flag) {
        Some(i) => {
            args.remove(i);
            true
        }
        None => false,
    }
}

#[cfg(test)]
mod tests {
    /// Every flag the help text lists for a command must be accepted by it,
    /// and flags it does not read must be refused. `zc doctor --json` used to
    /// print Markdown and exit 0.
    /// clig.dev: if the user did something wrong and you can guess what they
    /// meant, suggest it.
    #[test]
    fn a_near_miss_command_is_suggested() {
        assert_eq!(super::did_you_mean("chekc"), Some("check"));
        assert_eq!(super::did_you_mean("verift"), Some("verify"));
        assert_eq!(super::did_you_mean("doctr"), Some("doctor"));
        assert_eq!(super::did_you_mean("gat"), Some("gate"));
        assert_eq!(super::did_you_mean("shre"), Some("share"));
        // Nothing close enough is worse than no suggestion at all.
        assert_eq!(super::did_you_mean("xyzzy"), None);
        assert_eq!(super::did_you_mean(""), None);
    }

    #[test]
    fn flags_are_scoped_to_the_commands_that_read_them() {
        for (cmd, flag) in [
            ("check", "--json"),
            ("check", "--all"),
            ("check", "--tui"),
            ("check", "--no-tui"),
            ("verify", "--runtime"),
            ("verify", "--kv"),
            ("doctor", "--kv"),
            ("share", "--record"),
            ("share", "--print"),
            ("plan", "--json"),
            ("serve", "--port"),
            ("serve", "--mcp"),
        ] {
            assert!(super::accepts(cmd, flag), "{cmd} should accept {flag}");
        }
        for (cmd, flag) in [
            ("doctor", "--json"),
            ("doctor", "--top"),
            ("doctor", "--tui"),
            ("gate", "--no-tui"),
            ("fit", "--json"),
            ("fit", "--kv"),
            ("gate", "--json"),
            ("share", "--json"),
            ("check", "--runtime"),
            ("check", "--print"),
            ("verify", "--top"),
            ("serve", "--json"),
            ("serve", "--kv"),
            ("check", "--mcp"),
        ] {
            assert!(!super::accepts(cmd, flag), "{cmd} must refuse {flag}");
        }
    }
}
