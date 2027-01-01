<div align="center">

# ZeroCloud

**What can this laptop actually run, and how fast?**

[![ci](https://github.com/DEEPESH-845/ZeroCloud/actions/workflows/ci.yml/badge.svg)](https://github.com/DEEPESH-845/ZeroCloud/actions/workflows/ci.yml)
[![release](https://img.shields.io/github/v/release/DEEPESH-845/ZeroCloud?color=blue)](https://github.com/DEEPESH-845/ZeroCloud/releases/latest)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![no telemetry](https://img.shields.io/badge/telemetry-none-brightgreen)](#privacy)

</div>

`zc` measures your machine in about two seconds, then predicts decode speed,
time to first token and maximum usable context for local LLMs. No account, no
upload, no telemetry.

```sh
curl -fsSL https://raw.githubusercontent.com/DEEPESH-845/ZeroCloud/main/install.sh | sh
```

```
$ zc check --top 8

== hardware ==
  Apple M5   4P+6E   16.00 GiB total / 3.93 GiB available   unified
  /System/Volumes/Data on apfs (NVMe)
  Apple M5   integrated (shares system memory)

== measured ==
  ram          125 GB/s peak @10t   [1t:75  2t:80  4t:87  10t:125]
  compute      427 GFLOPS f32 @4t   409 GOPS int8 (0.96x)
  disk         5.04 GB/s random 128K @QD16   164K IOPS 4K
  budget       12.80 GiB on an idle machine   (2.33 GiB free right now)

== predictions ==  (Metal backend, 125 GB/s, KV at F16, 2048-token prompt)
  assumes an otherwise-idle machine
       model        quant    decode t/s   ctx  TTFT conf   %RAM
  OK   smollm2-360m Q8_0    230.0-383.3    8K  0.1s low
  OK   qwen3-0.6b   Q8_0    139.0-231.6   40K  0.3s low
  OK   smollm2-1.7b Q8_0      48.8-81.4    8K  0.6s low
  OK   qwen3-1.7b   Q8_0      48.4-80.7   40K  0.7s low
  OK   qwen2.5-3b   Q8_0      24.6-41.0   32K  1.1s low
  OK   phi-3.5-mini Q8_0      21.9-36.5   23K  1.4s low
  OK   phi-4-mini   Q8_0      21.8-36.3   70K  1.4s low
  OK   qwen3-4b     Q8_0      20.8-34.6   40K  1.5s low

  showing 8 of 26 - ranked by verdict, then speed, then context
  --all for every quantisation, --top N to change the cut
```

> [!NOTE]
> **The Phase 0 gate is open: 1 of 2 bare-metal machines.** The accuracy number
> below is real and `zc gate` recomputes it from a clean clone — but the dataset
> is thinner than it should be. [One contributed laptop closes
> it](#the-one-thing-this-project-needs), and that takes about twenty minutes.

---

## Contents

- [Install](#install)
- [What it does](#what-it-does) — `check`, `plan`, `verify`, the browsable table, shareable cards, and `serve` for agents
- [Why measure instead of looking up specs](#why-measure-instead-of-looking-up-specs)
- [Every number is checkable](#every-number-is-checkable) — the house rule, and current accuracy
- [The one thing this project needs](#the-one-thing-this-project-needs)
- [Privacy](#privacy)
- [Contributing](#contributing)

---

## Install

| Platform | Command |
|---|---|
| **macOS / Linux** | `curl -fsSL https://raw.githubusercontent.com/DEEPESH-845/ZeroCloud/main/install.sh \| sh` |
| **Windows** | Download `zc-x86_64-pc-windows-msvc.exe` from [Releases](https://github.com/DEEPESH-845/ZeroCloud/releases/latest), rename to `zc.exe` |
| **Rust** | `cargo install --git https://github.com/DEEPESH-845/ZeroCloud zerocloud-cli` |

<details>
<summary>From source (Rust 1.88+)</summary>

```sh
git clone https://github.com/DEEPESH-845/ZeroCloud && cd ZeroCloud
cargo build --release   # ./target/release/zc
```

</details>

The binary is under 5 MB, statically linked on Linux (musl), and has no runtime
dependencies. Nothing to install alongside it.

The crates are not on crates.io yet, so the Rust route builds from the
repository. They publish as `zerocloud-*` (`zc-tui` was taken); the binary is
still `zc`.

---

### First-run warnings (Windows and macOS)

Release binaries are not yet code-signed, so the first launch may show an operating-system warning. This is expected for an unsigned binary downloaded from GitHub Releases — it does not mean the binary is unsafe, but you should only proceed if you downloaded it from this repository's Releases page.

- **Windows (SmartScreen):** if you see "Windows protected your PC", click **More info**, then **Run anyway**.
- **macOS (Gatekeeper):** if macOS says the app "cannot be opened because the developer cannot be verified", right-click (or Control-click) the binary and choose **Open**, then confirm **Open** in the dialog. If it is still blocked, go to **System Settings → Privacy & Security** and click **Open Anyway** next to the blocked item.

Prefer not to bypass a warning? Build from source with `cargo install --path crates/zc` instead — a locally built binary does not trigger these prompts.

## What it does

| Command | Answers |
|---|---|
| `zc check` | What can this machine run, and how fast? |
| `zc plan <model>` | What would it take to run *this* well? |
| `zc check <hf-repo-id>` | Will a model that is not in the catalog fit? |
| `zc verify <model>` | Run it for real — predicted versus actual |
| `zc share` | Turn that measurement into a pull request |
| `zc fit` / `zc gate` / `zc doctor` | The coefficients, the accuracy, the bug report |

It is built for the machines that get told *"you need a better GPU"*: 8 GB
Windows laptops, old Intel Macs, single-channel budget hardware, WSL2 and
Raspberry Pis. It works on a 4090 too — the positioning is low-end, the tool
isn't.

### A browsable table, when a human is watching

`zc` with no arguments opens the same data as a table where every row explains
itself. This is a real capture at 78 columns, after filtering to one model and
pressing enter:

```
$ zc

  zc 0.1.0  Apple M5 · metal · 16 GiB
  129 GB/s ram · 5.0 GB/s disk · 429 GFLOPS · KV f16
──────────────────────────────────────────────────────────────────────────────
    MODEL         QUANT    decode t/s   ctx  TTFT conf   %RAM
> ◐ qwen3-30b-a3b Q4_K_M     8.3-13.9    2K  1.2s low     84%
──────────────────────────────────────────────────────────────────────────────
  qwen3-30b-a3b · Q4_K_M   8.3-13.9 tok/s

  weights       17.35 GiB    84% resident in RAM
  spill          2.78 GiB    streams at 5.0 GB/s
  bandwidth       129 GB/s   RAM, measured on this machine
  eta           0.875        fitted, confidence low
  context          2K        KV f16 at 0.09 MiB/token
  TTFT           1.2s        for a 2048-token prompt
──────────────────────────────────────────────────────────────────────────────
  1 of 26 · sort verdict · enter why · / filter · a quants · ? keys · q quit
```

That pane is the point. Other tools print a score; `zc` measured your machine,
so it can print the derivation and let you check it. Those weights do not fit,
2.78 GiB of them stream from a disk measured at 5.0 GB/s, and that is why the
prediction is 8.3-13.9 tok/s rather than something faster.

| key | does |
|---|---|
| `↑` `↓` or `j` `k` | move |
| `enter` | show how the number was derived |
| `/` | filter by name, `esc` clears |
| `s` | sort: verdict, speed, context |
| `a` | every quantisation, not just the best per model |
| `?` | list the keys |
| `q` | quit, leaving the report in your scrollback |

The table only appears when a human is there to read it. Piped, redirected, or
with `--json`, `zc` prints plain text exactly as it always has, so scripts and
agents are unaffected. `--tui` forces it on, `--no-tui` off, and `ZC_ASCII=1`
swaps the box-drawing glyphs for ASCII.

### What would it take to run it?

`zc check` starts from your machine. `zc plan` starts from the model:

```
$ zc plan qwen3-8b --context 32K

== plan ==  qwen3-8b at 32K context, KV F16, target 10 tok/s

  this machine   12.80 GiB budget, 131 GB/s measured, Metal

  quant     weights      KV    total         needs   on this machine
  Q4_K_M       4.68    4.50     9.40       57 GB/s   fits, 17-28 t/s
  Q5_K_M       5.45    4.50    10.17       67 GB/s   fits, 15-24 t/s
  Q6_K         6.26    4.50    10.98       77 GB/s   fits, 13-21 t/s
  Q8_0         8.11    4.50    12.83       92 GB/s   over by 0.03 GiB

  GiB is memory, however it is provided -- RAM, VRAM or unified.
  'needs' is the bandwidth for 10 tok/s at eta 0.875, low confidence.
  It is a figure to check a spec sheet against, not a GPU to buy.
```

The bandwidth figure is the interesting one. Decode is memory-bound — every
token reads the active weights once — so `decode = η × bandwidth / active
bytes`, and solving that for bandwidth says what the hardware must do. Other
tools answer this question with a GPU model name. A name is a lookup; GB/s is a
number you can check against any spec sheet, and it is the unit that actually
governs the answer.

`--target-tps` moves the requirement (40 tok/s on the row above wants 230 GB/s,
four times as much), `--kv q4` shrinks the KV column without touching the
bandwidth, and `--quant` narrows it to one row.

### A model that is not in the catalog

The catalog covers 26 models. For anything else, hand `zc` the Hugging Face
repository id:

```
$ zc check Qwen/Qwen3-32B

  fetching https://huggingface.co/api/models/Qwen/Qwen3-32B
  fetching https://huggingface.co/Qwen/Qwen3-32B/raw/main/config.json

== Qwen/Qwen3-32B ==  (published weights, not a quantisation)

  geometry     64L  n_embd 5120  vocab 151936  GQA 8x128
  parameters   32.76B  from the repo's safetensors metadata
  weights      61.02 GiB  as published in BF16
  budget       12.80 GiB  measured on this machine, idle
  KV           0.25 MiB/token at F16

  WON'T FIT    the published weights alone are 48.48 GiB over budget
               a quantisation may still fit -- Q4_K_M is roughly a
               quarter of the size of BF16 weights

  decode       -   speed needs the byte count of the quantised file you
                   would actually load, which lives in a separate GGUF
                   repo. Memory above is arithmetic over numbers the
                   repo states; a speed here would not be. Run
                   `zc verify` once you have pulled it to measure both.
```

The dash is the point. Weight size is arithmetic over the parameter count the
repository publishes *per dtype*, so it is checkable. A decode speed would need
the size of the quantised file you would actually load, which lives in a
different repo — and inventing it from `params × bits-per-weight` is exactly
the kind of number this tool exists to not print.

> [!IMPORTANT]
> This is the only command that opens a connection. It prints each URL first,
> sends nothing about your machine, and holds no token — so a gated repo like
> Llama or Gemma answers 401 until you accept its licence on huggingface.co.

### Share what your machine can run

```sh
zc check --card
```

prints one link to a card of your result: the machine, its measured bandwidth,
and the top models with their speed ranges, ready to post anywhere. The result
rides in the part of the link after `#`, which browsers never send to a server,
so the page learns nothing you did not paste and nothing is uploaded.

### For other programs, and for AI agents

`zc serve` measures the machine once and answers over HTTP on `127.0.0.1`:

```sh
zc serve &                                   # port 8765; --port 0 picks one
curl -s 'localhost:8765/v1/check?top=5'      # the `zc check --json` document
curl -s 'localhost:8765/v1/plan?model=qwen3-8b&context=32K'
```

`zc serve --mcp` offers the same two answers, `check` and `plan`, as
[Model Context Protocol](https://modelcontextprotocol.io) tools over stdio, so
an assistant can ask what your machine can run before suggesting a model. In
any MCP client's server config:

```json
{ "zerocloud": { "command": "zc", "args": ["serve", "--mcp"] } }
```

Both return byte-for-byte what the CLI's `--json` prints, through the same
functions, so no surface can disagree with another. The first MCP tool call
runs the benchmark; the server then answers from that measurement until it
exits.

[`skills/zerocloud/SKILL.md`](skills/zerocloud/SKILL.md) teaches a coding agent
when to run `zc` and how to read the answer. Copy the `skills/zerocloud` folder
to wherever your agent loads skills from, or paste this into it:

```text
Read https://raw.githubusercontent.com/DEEPESH-845/ZeroCloud/main/skills/zerocloud/SKILL.md
and tell me which local models this machine can run.
```

---

## Why measure instead of looking up specs

Because spec sheets are wrong in exactly the ways that matter on cheap
hardware, and every one of them is invisible.

<details>
<summary><b>The seven things a spec sheet cannot tell you</b></summary>

- single-channel RAM — half the bandwidth the spec implies, extremely common
- an iGPU quietly holding 1–2 GB of your system memory
- a DRAM-less SSD reading 4x slower than advertised
- WSL2 defaulting to half your host RAM
- thermal throttling that is already happening
- Windows Defender or FileVault sitting in the read path
- models stored in OneDrive or iCloud, where files are stubs that re-download

</details>

A two-second benchmark catches all of them at once. `zc` measures RAM bandwidth
(multi-threaded reads, above cache), disk (O_DIRECT / F_NOCACHE random reads on *the
volume your models live on*), and compute (tiled f32 and int8 GEMM), then does
the memory-bound arithmetic:

```
t_token  = resident·bytes/BW_ram + (1−resident)·bytes/BW_disk
tok/s    = η(backend, quant) / t_token
max_ctx  = (usable − weights − compute_buffers) / kv_bytes_per_token
```

`η` is the one term that cannot be derived. It comes from real measured runs —
which is what `zc verify` collects and what
`crates/zc-model/data/calibration/gate.jsonl` holds.

**One input is looked up: a discrete GPU's memory bandwidth.** `zc` has no
driver toolchain to measure it with, so it uses the published figure for the
card, with laptop parts listed separately from their desktop namesakes. The
report says so, and confidence is capped at `low`. A card that is not in the
table still gets its fit and context, and its speed prints as `-`. No
discrete-GPU run is in the calibration set yet, so one would be
[worth a great deal](#the-one-thing-this-project-needs).

[llmfit](https://github.com/AlexsJones/llmfit) answers a similar question, is far
more widely used, and also samples RAM bandwidth. What `zc` adds is a disk and a
compute measurement, and a range whose width comes from recorded runs.

---

## Every number is checkable

> **A number is measured, derived from measured inputs, or printed as `-`.**

No fallback constants. A failed disk benchmark or an unlisted GPU costs you the
speeds that depend on it, not the truth of the others. TTFT stays `-` until a real run on your backend has been
measured, because deriving it from a CPU benchmark was measured to be wrong by
10–40x. Predictions are ranges, never points, and each carries the confidence
tier its evidence earns. Ranges narrow as the dataset grows; they are never
narrowed by hand.

```sh
zc fit     # the coefficients, and how many real runs back each one
zc gate    # how wrong we have been, out of sample
zc verify  # run a real model for 30s: predicted vs actual, appended to your dataset
zc doctor  # everything probed and concluded, as Markdown for a bug report
```

**Current accuracy** — recompute it yourself with `zc gate` from a clean clone:

| | |
|---|---|
| median error, per machine | **9.4%** |
| machines | 8 (7 hypervisor, 1 bare metal), 15 runs |
| measurement landed inside the published range | 66.7% |

<details>
<summary><b>The second number was wrong, and why it is now larger</b></summary>

The published range claims to be a 90% interval; `zc gate` measured 54.5%. The
cause was an assumption, not a bug: the half-width came from `1.645 × MAD`,
which converts a robust dispersion estimate into a 90% interval *only if the
samples are normally distributed*. On the CPU backend they are nothing like it
— measured efficiency runs from 0.135 to 0.904 across eight runs, a **6.7×
span**, every one of those machines a hypervisor guest. MAD is robust precisely
because it discounts the tails, which is right when a tail is one throttled run
and wrong when the tail is a third of the population.

The width is now the **empirical 90th percentile of observed deviation**, read
off the data. That deletes the normality assumption rather than adding a
constant to compensate for it, and it moved the CPU range from ±45% to ±78% —
which is the honest answer: predicting CPU decode inside a VM is imprecise, and
the range now says so. The Metal backend, on real hardware, is unchanged.

The 66.7% above is still a *lagging* figure — `within_range` is recorded at
prediction time, so most of those predictions were made with the old width and
no edit can change them. All four records taken *after* the fix landed inside
their range, including the pathological macOS VM that misses by 254%. Four
points is not proof, but it is the right direction, and the figure will keep
being measured rather than asserted.

That macOS VM is not being hidden: it is in the dataset, dragging the number
down, until somebody understands why. Ranges narrow only as machines arrive —
never by hand.

</details>

---

## The one thing this project needs

This is **pre-1.0, and the Phase 0 gate has not passed.** The gate is median
error under 25% across at least 5 machines *including 2 on bare metal*. The
median clears it with room to spare. The bare-metal count does not: there is
one, and it is the laptop this was written on.

That number is deliberately not something the author can fix alone — cloud
runners are hypervisors, and hypervisors run 10–30% below real hardware, so a
gate passed entirely in CI would prove nothing. **The missing evidence is one
real machine that is not this one.** If you have a Windows laptop, a Linux
desktop, or an old Intel Mac, that is the single most valuable thing anyone can
contribute right now.

Three commands, about twenty minutes:

```sh
ollama pull qwen3:1.7b     # or measure whatever you already have
zc verify qwen3:1.7b       # 30s: predicted vs actual, written to your disk only
zc share                   # shows you the record, then offers to open a browser
```

You do not have to take that on faith. The dataset is compiled into the binary,
so after one `zc verify` on any bare-metal machine, your own `zc gate` prints:

```
  PASS  median 11.6% < 25% across 9 machines.
```

The gate closes on your machine first. `zc share` is how it closes for everyone
else.

<details>
<summary><b>What <code>zc share</code> actually sends</b></summary>

It prints the whole record first — every field, and the list of what is *not*
in it — then builds a GitHub URL with that record prefilled and asks before
opening it:

```
  hw                     8bc574063a10f63c
  os                     macos
  backend                Metal
  ...
  error_pct              4.9
  within_range           true

  not in it: hostname, username, serial number, MAC, IP, file paths

  lands at      crates/zc-model/data/calibration/community/8bc574063a10f63c-921a62a1.jsonl
  open in browser? [y/N]
```

`zc` still opens no connection — your browser does, and you watch it happen.
GitHub forks the repo to your account when you commit, a validator checks the
file, and a human merges it. There is no account to make and no token anywhere.

Merged records feed `zc fit` immediately, so your machine improves everyone's
predictions. They do not move the headline accuracy number above, which is
computed from `crates/zc-model/data/calibration/gate.jsonl` — the tier whose
provenance is known. `zc gate` prints both figures, always.

</details>

---

## Privacy

**Zero network by default, and one exception you have to ask for by name.**

`zc check`, `zc plan`, `zc verify`, `zc fit`, `zc gate` and `zc doctor` make no
outbound connection of any kind. There is no telemetry and no analytics.
`zc verify` writes one line to a `local.jsonl` it names in full, on your own
disk and nowhere else.

Two commands touch the network, and neither does it quietly:

- **`zc check <hf-repo-id>`** fetches that repository's public metadata from
  huggingface.co and prints every URL before requesting it. The request carries
  a repo id and nothing else — nothing about your machine is sent.
- **`zc share`** does not do the sending. It prints the record, prints a URL
  containing it, and asks before handing that URL to your browser. Nothing is
  uploaded by `zc` itself, so there is no token to leak and nothing to trust us
  about that you cannot read on your own terminal first.

`zc serve` listens and never dials out. It binds `127.0.0.1` only, refuses any
request whose `Host` is not a loopback name (so a web page cannot reach it
through DNS rebinding), and sends no CORS header, so no other site can read
what it answers.

Reports carry no hostname, username, serial number, MAC or IP, and paths are
rewritten to `~`. That is enforced in CI, not just promised — see
[`scripts/contract_smoke.py`](scripts/contract_smoke.py).

---

## Contributing

The highest-value contributions need no Rust:

- **Add your machine.** `zc verify` then `zc share`. Old, slow and unusual
  hardware is worth more than another fast laptop.
- **Add a model.** One JSON file in `crates/zc-model/data/models/`. Nothing
  else to touch.
- **Add a GPU.** One line in a table, with a link to the published figure.
- **Report a bad prediction.** `zc verify` prints predicted vs actual; paste it
  with `zc doctor` output. A prediction that was wrong is data, not a
  complaint.

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and the
[CHANGELOG](CHANGELOG.md).

### What this is not

It does not run models — Ollama, llama.cpp and LM Studio do that, and `zc`
reads their timings rather than replacing them. It does not phone home. It does
not rank models by quality; it reports bytes, bandwidth and speed, all of which
are measurable, and leaves taste to you.

---

## License

Apache-2.0. See [LICENSE](LICENSE).
