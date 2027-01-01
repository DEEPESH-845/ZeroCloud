# Changelog

Notable changes to `zc`. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses [semantic versioning](https://semver.org/) — pre-1.0, so
the minor number carries breaking changes.

Entries name the *symptom*, because that is what a user recognises.

## [Unreleased]

## [0.2.0] — 2027-01-02

Numbers that were guessed are now measured or left blank, and AI agents can ask
`zc` directly.

### Changed

- The crates are published as `zerocloud-*` (`zc-tui` was taken on
  crates.io). The binary is still `zc`, and `rust-version` is now declared as
  1.88, the version the code has actually needed.
- **`--json` can now hold `null` where it held a number, and a new verdict
  `unknown`.** `decode_tok_s.low`/`high`, `raw_seconds_per_token`,
  `vram_bw_gbs`, `disk_gbs` and `gpus[].bw_gbs` are null when the value is not
  known. See the first three fixes below.
- **`zc plan` answers in about 0.35 s instead of 2.3 s on an M5**, because it no
  longer benchmarks the disk when the answer cannot depend on it. It also stops
  writing a 512 MiB scratch file on machines with no large file to read. A
  mistyped model is refused before the benchmark instead of after it.

### Fixed

- **Laptop GPUs were predicted at desktop speed.** A GeForce RTX 4070 Laptop was
  given the desktop card's 504 GB/s; its memory delivers 256. Laptop parts now
  have figures of their own, several desktop cards that shared a neighbour's
  figure are corrected, and an Arc `A770M` is no longer taken for an integrated
  GPU.
- **A GPU that `zc` did not recognise got a made-up speed.** It was assumed to
  have 192 GB/s of bandwidth. It now reports whether a model fits and how much
  context is left, and prints `-` for the speed.
- **A failed disk benchmark still produced streaming speeds.** They assumed
  0.5 GB/s. Models that stream from the disk now print `-`; the rest are
  unaffected.
- **Windows reported no AVX support and an 8 MiB cache on every machine**, and
  counted the middle tier of a three-tier CPU as performance cores. On those
  CPUs the hardware fingerprint changes with the core counts. Not yet run on
  real Windows hardware.
- **Compute speed read about 100 times too low on Intel and AMD machines.** The
  f32 benchmark asked for a fused multiply-add, which the x86-64 baseline a
  released binary targets does not have, so it timed a software emulation
  instead. A four-thread Xeon read 2.5 GFLOPS and now reads about 330. Apple
  Silicon was always right. Decode speed predictions never used this number and
  do not move.
- **Time to first token could be many times too optimistic on ARM CPUs.** It was
  scaled by records from x86 machines whose compute speed was wrong as above.
  Records now name the benchmark that produced them (`f32_kernel`), and older
  ones without a name no longer set time to first token outside Metal. Until a
  machine runs the fixed `zc verify`, CPU rows print `-` there, as the project's
  rule requires.
- **Interrupting `zc check` no longer leaves 512 MiB on your disk.** The disk
  benchmark creates a scratch file when it cannot find a large existing one,
  and removed it with a `Drop` guard — which does not run when a signal kills
  the process. Ctrl-C during the benchmark, the slowest phase and so the one
  people interrupt, left a hidden `.zc-bench-scratch.tmp` in the model
  directory. Cleanup now also happens from a signal handler, and the exit
  status still reports the signal rather than pretending success.
- **`zc share` opened an empty page on Windows.** The browser was launched
  through `cmd /C start`, which treats `&` as a command separator — and the
  share URL carries exactly one, right before `value=`, which is the entire
  payload. Contributors got a GitHub "new file" page with the filename filled
  in and nothing in it. It now launches through `rundll32
  url.dll,FileProtocolHandler`, which has no shell to re-parse the argument.
- **`zc plan` and `zc check <hf-repo-id>` ignored the memory on a discrete
  GPU**, so a model that fitted on the card was reported as over budget.
- **`zc verify` could record a perfect prediction from a run that reported no
  speed.** The error was stored as 0%, which `zc gate` counted in its favour.
  Such a run is now refused, and nothing is recorded.
- **`zc verify` misread some replies from local runtimes.** Chunked replies were
  not decoded, and a reply cut short was accepted as complete.
- **`zc verify` misread some Ollama models.** Escaped quotes in a chat template
  could hide the metadata after it, a model that does not state its KV heads got
  a KV cache many times too small, and Mixtral was treated as a dense model.
- **A model name without its size could match the wrong catalog entry.**
  `qwen3` alone was compared with an arbitrary Qwen3.
- **Impossible model metadata produced a prediction.** Numbers no model could
  have, in a catalog file, a GGUF header or a Hugging Face config, are now
  refused, as is an unreadable mixture-of-experts block.

### Added

- **`zc serve`: the same answers over HTTP, and as MCP tools for AI agents.**
  `GET /v1/check` and `/v1/plan` on `127.0.0.1` return exactly what `--json`
  prints; `zc serve --mcp` exposes `check` and `plan` over stdio and speaks
  every MCP revision from 2024-11-05 to the stateless 2026-07-28. Loopback
  only, GET only, and a non-loopback `Host` is refused against DNS rebinding.
- `zc plan --json`.
- **`skills/zerocloud/SKILL.md`: instructions a coding agent can load**, so it
  measures the machine before suggesting a local model and reports an unmeasured
  value as unknown. The contract test runs its commands and checks its fields.
- **`zc check --card` prints a link to a shareable card of your result.** The
  page is static, on GitHub Pages, and reads the result from the link's `#`
  fragment, which browsers never send to a server -- so nothing is uploaded.
- **`zc check` says when the numbers were taken on battery, in low-power mode,
  or while the CPU was throttled.** Each distorts a laptop's measurements
  without changing its hardware, so a slow result now says whether the machine
  is slow or was measured slowly. Nothing is adjusted; `--json` carries
  `machine.power` and `zc doctor` lists all three.
- **Intel Macs list their discrete Radeon, with its VRAM.** It is not used for
  predictions, and the report says so: Ollama is CPU-only on Intel Macs and
  LM Studio does not ship for them.
- **Firmware-reserved memory is reported on Windows and on Linux AMD APUs**,
  explaining a total below the RAM that was bought.
- `SECURITY.md`, `CODE_OF_CONDUCT.md`, a pull-request template, and Dependabot.
- `cargo-deny` in CI: advisories, licences, sources, and a rule asserting
  `crossterm` stays reachable from `zerocloud-tui` alone.
- `scripts/signal_smoke.py` and `crates/zc-model/tests/fuzz.rs`.
- Accuracy evals: the error on machines left out of the fit, how often the
  published range holds, and every recorded run reproduced.

### Known limitations

- **The accuracy gate is still open: 1 of 2 bare-metal machines.** `zc gate`
  prints the current figures. Closing it takes a second physical computer
  running `zc verify`, then `zc share`.
- The new Windows hardware detection passes CI on a Windows runner. Nobody has
  compared what it reports with a physical Windows PC.

## [0.1.0] — 2026-08-20

First release. `zc` measures your machine and predicts what local models will
do on it.

### Added

- **`zc check`** — measures RAM bandwidth, compute and uncached disk, then
  predicts decode speed, time to first token and maximum context for 26 models
  across their quantisations. Opens an interactive table when a terminal is
  attached; prints plain text when piped, redirected, or given `--json`.
- **`zc plan`** — the inverse: given a model and a context length, what memory
  and how much memory *bandwidth* would running it take.
- **`zc check <hf-repo-id>`** — answers for a model the catalog does not have,
  from that repository's own published metadata. The only command that opens a
  connection, and it prints every URL before fetching it.
- **`zc verify`** — runs a model through Ollama, llama.cpp or LM Studio and
  compares the measurement against the prediction.
- **`zc share`** — turns that measurement into a pull request, without a token,
  an account, or anything leaving the machine that you have not seen first.
- **`zc fit`**, **`zc gate`**, **`zc doctor`** — the fitted coefficients and
  their evidence, the published accuracy number, and a paste-ready bug report.
- Binaries for macOS, Linux and Windows. The crates are packaged and verified
  for publishing, but nothing is on crates.io yet — the Rust route is
  `cargo install --git`.

### Known limitations

- **The Phase 0 gate is open: 1 of 2 bare-metal machines.** The accuracy number
  is computed and printed, but the dataset is thinner than it should be, and
  hypervisors run 10–30% below real hardware. `zc gate` says so on every run.
  Only a contributed physical laptop closes it.
- Time to first token is reported as `-` until a run on your backend has
  measured it. It is not derived from the CPU benchmark, because doing so was
  measured to be wrong by 10–40×.
- GPU memory bandwidth is a family table rather than a measurement, so any
  prediction resting on it is capped at `low` confidence.
- The interactive table has never been run by a human on Windows or Linux. CI
  exercises the unit tests and the non-terminal contracts on both.

[Unreleased]: https://github.com/DEEPESH-845/ZeroCloud/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/DEEPESH-845/ZeroCloud/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/DEEPESH-845/ZeroCloud/releases/tag/v0.1.0
