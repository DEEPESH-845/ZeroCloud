---
name: zerocloud
description: Measures this computer and predicts which local LLMs it can run, how fast, and with how much context. Use before recommending, downloading or configuring a local model (Ollama, llama.cpp, LM Studio, GGUF), when the user asks "what can my laptop run?", "will this model fit?" or "why is my local model slow?", or when choosing a quantisation or context length.
---

# ZeroCloud

`zc` benchmarks this machine's memory, compute and disk, then predicts local
LLM speed from those measurements. Run it instead of guessing from the RAM size
or a GPU's name. It does not run models and does not judge their quality.

## Get it

Check with `zc --version`. If it is missing, ask the user before installing.
macOS and Linux:

```text
curl -fsSL https://raw.githubusercontent.com/DEEPESH-845/ZeroCloud/main/install.sh | sh
```

Windows: `zc-x86_64-pc-windows-msvc.exe` from the GitHub releases page.

The v0.1.0 release has `zc check --json`, but not `zc serve` or
`zc plan --json`. If a command here is refused, run `zc --help` and use what
that build lists; `zc plan` without `--json` prints the same answer as text.

## What can this machine run?

```sh
zc check --json --top 5
```

Every call benchmarks first, from seconds to about a minute. Run it once and
reuse the result. Close heavy programs and plug a laptop in: load and battery
saving lower the measured bandwidth, and every speed with it.

| Field | Meaning |
|---|---|
| `models[].id`, `models[].quant` | the model, and the quantisation the row is for |
| `models[].verdict` | `good`, `usable`, `slow`, `wont_fit`, or `unknown` (it fits, speed not known) |
| `models[].decode_tok_s` | `low` and `high` tokens per second while generating |
| `models[].max_context` | most tokens of context that fit in memory |
| `models[].ttft_s` | seconds to the first token, for a prompt of `assumptions.prompt_tokens` |
| `models[].confidence` | how much real evidence is behind the speed |
| `models[].resident_fraction` | below 1, part of the model streams from disk |
| `measured.ram.peak_gbs` | measured memory bandwidth in GB/s, the usual limit on speed |
| `assumptions.total_rows` | rows that existed before `--top` cut the list |

Rows are ranked by verdict, then speed, then context. The first row is often a
very small model: the ranking says what runs well, not which model is best.
Pick by the user's task among the rows marked `good` or `usable`.

## What would one model need?

```sh
zc plan qwen3-8b --context 32K --json
```

| Field | Meaning |
|---|---|
| `quants[].total_bytes` | weights plus context memory, to compare with `machine.budget_bytes` |
| `quants[].fits` | whether that total fits this machine |
| `quants[].needs_gbs` | memory bandwidth needed for `target_tok_s`, to compare with `machine.ram_bw_gbs` |

The model is a catalog id or an unambiguous part of one. For a model outside
the catalog, `zc check <hf-repo-id>` reads its public metadata from
huggingface.co. That is the only command that uses the internet, so tell the
user before running it.

## As MCP tools

`zc serve --mcp` offers `check` and `plan` over stdio and measures once per
session. Server config:

```json
{ "zerocloud": { "command": "zc", "args": ["serve", "--mcp"] } }
```

## Reporting the result

- `null`, or `-` in text output, means not measured. Say it is unknown. Never
  read it as zero and never fill it in with an estimate.
- Give speeds as the low-high range, with the confidence. Do not average them.
- These are predictions. `zc verify` runs an installed model and compares; it
  takes longer and uses the machine fully, so ask first.
