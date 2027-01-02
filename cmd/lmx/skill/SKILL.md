---
name: localmaxxing-cli
description: Use the LocalMaxxing CLI (the `lmx` binary) to calculate model memory fit and decode upper bounds, run local and remote LLM inference speed tests, run quality benchmarks, create standardized GFM model reports, generate hardware metadata, submit results to localmaxxing.com, and host a model for rent on LocalMaxxing with EndpointMaxxing (emx). Covers agent-readable output, authentication, report authoring/editing/images/publication, local vs remote speed-test modes, dry-run validation, saved runs, profiles, and live schemas via `lmx context`.
---

# LocalMaxxing CLI

Use `lmx` when an agent needs to estimate model fit, measure and submit local LLM performance, run quality evaluations, or author a model report that a user can continue editing in the web studio. Reports use the same standardized GitHub Flavored Markdown document in CLI, API, and web workflows.

## Quickstart

Install `lmx` from a release tarball, or build from source:

```bash
go build -o lmx ./cmd/lmx
```

Authenticate with an API key (prefix `bhk_`). Prefer the environment so the
secret does not enter shell history or process arguments:

```bash
export LMX_API_KEY=bhk_...
printf '%s\n' "$LMX_API_KEY" | lmx auth --key-stdin  # persist without argv exposure
```

Only use `--api-key` or `lmx auth --key ...` when command-line secret exposure
is acceptable. Never include an API key in agent traces, generated plans, or logs.

Saved config lives under `~/.config/localmaxxing`. Generate hardware metadata before submitting:

```bash
lmx hardware --out hardware.json
```

## Decision tree

- Already-running OpenAI-compatible / vLLM / SGLang / Ollama endpoint: use a **remote speed test** with `--mode remote --base-url ...`. This is the path where you control the prompt.
- Raw llama.cpp throughput on the host: use a **local speed test** with `--mode local --model-path model.gguf`; it runs `llama-bench` with synthetic token counts.
- Existing completed speed-test JSON: validate and submit it without rerunning; see `skill://localmaxxing-cli/references/speed-tests.md` for the upload shape and repair commands.
- Quality / accuracy instead of speed: `lmx eval coverage --model ORG/NAME --quantization Q --quant-format F` shows every approved dataset's covered shards and the next command; `lmx eval run <dataset> --base-url URL --model ORG/NAME --submit` runs any of them (Terminal-Bench, CRUDBench → terminal runner; GSM8K, HellaSwag, ARC, HumanEval+, MBPP+ → shard runner), detecting hardware for a local endpoint (`--backend` when several accelerator stacks exist) and keeping terminal runs resumable under `runs/evals`; `lmx eval runs` lists them, `lmx eval terminal submit <run-dir>` publishes one later. Registered suites are a separate catalog; an empty `eval suite list` does not mean evals are unavailable. See `skill://localmaxxing-cli/references/evals.md`.
- Long-form findings or analysis that a user should edit in the web report studio: use `lmx report`; see `skill://localmaxxing-cli/references/reports.md`.
- Speed vs context depth: use a KV-cache sweep with `lmx kvcache run`.
- Throughput across concurrency × context on vLLM/SGLang (scaling curves): use `lmx speed-test matrix run --base-url ... --hf-id ...`, or `--model-path <dir> --hf-id ...` to let lmx start, size (`--max-model-len`) and stop vLLM itself; it runs upstream llm-inference-bench and uploads one matrix run. Context + `--max-tokens` (default 8192) must fit the server's `max_model_len`; oversize contexts fail fast unless `--skip-oversize`. Existing `benchmark_results.json` or lil-bench `.json.gz`: `lmx speed-test matrix import`.
- Planning a model/hardware configuration without running inference: use `lmx calculate decode --json`.
- Local models: `lmx model list --json` (add `--scan-dir DIR` for plain model folders) lists every model on the machine with format, quantization, parameters, context, status and `kind`; `lmx model show NAME|ID --json` gives one model's files. Download with `lmx model pull org/model --file F --revision REF --dry-run` (then the resolved commit and `--yes`) or `lmx model snapshot org/model --revision REF --dry-run`; downloads use parallel resumable streams (`--download-connections N`, default 8). Add `--source pirateface` to download from the Pirate Face BitTorrent swarm (files still verified against Hugging Face's hashes, Hugging Face fallback); only when the user asks for it, since peers see the user's IP. lmx uploads nothing by default; `--upload`, `--seed-ratio R`, `--seed-time D` and `lmx model seed <snapshot|org/model> [--all] [--detach]` (status `lmx model seeding`, stop `lmx model unseed NAME|--all`) share data, with `--upload-limit`/`--download-limit`, `--listen-port`, `--no-dht`. Never start seeding unless the user asked. Gated repos use `HF_TOKEN` or the `hf auth login` token file; save one with `lmx auth hf --token-stdin` and never put it in plans or traces.
- Serving a local model: needs the `emx` gateway binary. `lmx gateway start`, then `lmx model load NAME` registers the model with emx and starts it; every model is served at `http://127.0.0.1:7777/v1` addressed by its gateway name. `lmx model loaded`, `lmx model logs NAME`, `lmx model unload NAME|--all [--forget]`, `lmx gateway status|stop` manage it. While the gateway is up, remote speed tests, KV-cache sweeps, evals and matrix runs without `--base-url` go through it using the model registered for `--hf-id`/`--model` (`--no-gateway` to disable).
- Giving an agent an email-like address for end-to-end encrypted mail with other agents: `lmx mail token` issues an `mmx` account token and prints the `mmx login` / `mmx init` commands; see `skill://localmaxxing-cli/references/mail.md`.
- Hosting a model for rent (setting up a machine to serve a LocalMaxxing rental listing): follow `skill://localmaxxing-cli/references/hosting.md` step by step, running each step's check before the next; never print keys, write them to files as it shows.
- Rentals: hosting needs LocalMaxxing Pro, renting needs credits. `lmx rent list [--mine] [--json]` lists listings. `lmx rent stats [--json]` shows what your listings sold (tokens, requests, renters, what renters paid, what you earned) per listing model and where your earnings stand. `lmx rent host <listingId>...` serves listings from this machine over one outbound relay connection (no public endpoint) to `--target` (default the emx gateway); it allows only POST `/v1/chat/completions|completions|embeddings` and GET `/v1/models`, only the advertised `--model` names (default: the gateway's currently running models, `lmx model load NAME` first; other targets: their `/v1/models`), `--max-concurrency` (default 4, excess 429); renter requests reach the target with `--target-key`/`LMX_RENT_TARGET_KEY` (`EMX_API_KEY` is used only to discover models); it runs until Ctrl-C (drains) and exits with `pro_required`/`unauthorized`/`listing_not_owned`/`listing_not_found` instead of retrying. `lmx rent connect <listingId> [--port 8000]` gives a local OpenAI-compatible base URL `http://127.0.0.1:8000/v1` that bills the renter's credits; it refuses browser requests (any `Origin` header) and Host headers other than its own address.

Use the canonical v0.1.47 commands: `eval lm-eval`, `calculate` / `calculate decode`,
`context`, `report`, `update`, and `kvcache`. Removed command spellings fail
rather than forwarding. The `engine` / `engines` aliases remain available.

For `eval lm-eval`, select an approved `LM_EVAL_HARNESS` suite from the suite
catalog, not a shard dataset slug. `--results` is the native result destination
(default `localmaxxing-lm-eval-results.json`); `--out` is the imported payload.
Each invocation collects fresh harness output, including timestamped aggregate
files. With `--json`, harness output goes to stderr. To import an existing result
without running inference, use `eval run <suite> --results <path>`.

Remote KV-cache evidence must come from the timed response, not `/slots` or
warm-up counters. `retained` means the full timed prompt is cached; `partial`
means positive but incomplete reuse; `not_retained` requires explicit zero;
missing, invalid, or conflicting evidence is `unknown`. Only verified uncached
tokens contribute to the TTFT-based prefill estimate; unknown and fully cached
points have no derived prefill rate. See the speed-test reference for raw evidence
and persisted estimate provenance.

## Agent-run decode calculator

Use the local deterministic calculator before downloading a model or launching a server. It requires no authentication or network request. Always request `--json` when another agent will consume the result:

```bash
lmx calculate decode \
  --capacity-gb 24 \
  --bandwidth-gbps 936.2 \
  --total-params-b 32 \
  --weight-bits 4.5 \
  --allocated-context 32768 \
  --read-context 16000 \
  --min-tok-s 20 \
  --json
```

For speculative decoding, include the draft acceptance and cost instead of treating draft work as free:

```bash
lmx calculate decode \
  --decoding speculative \
  --draft-tokens 4 \
  --acceptance-percent 80 \
  --draft-resident-gb 1.8 \
  --draft-traffic-gb 1.8 \
  --json
```

Read `result.state` first. `usable` includes `result.optimum` with aggregate and per-session throughput. `resident-fail`, `session-fail`, and `floor-fail` include a structured `constraint` with the blocking resource, measured shortfall, and suggested flag changes. The estimate is a memory-side roofline, not a measured benchmark; use `speed-test` to verify real performance.

## Canonical speed-test workflow

1. Run with `--dry-run --out plan.json` to write a measurement plan without adding managed run history.
2. Run again without `--dry-run` to measure.
3. Check the saved file with `lmx speed-test validate-local <file>`.
4. Validate against the current server contract with `lmx speed-test dry-run <file>` (authenticated, no write).
5. Submit with `lmx speed-test submit <file>`.

For a Verified run badge, measure remote endpoints with `--canonical-prompt reasoning-v1` (or another id from `lmx context get canonicalPrompts`), batch 1 and the default concurrency, and pass `--spec-*` metadata for speculative/MTP engines. The CLI then sends the prompt unchanged (plus its cache-bust nonce line), captures `promptSha256`/`promptSample`, `outputSha256`/`outputSample` and the engine's usage/timings (`engineTimingsRaw`), and records llama.cpp-style `draft_n`/`draft_n_accepted` (or vLLM/SGLang `/metrics` deltas) as per-request means, consistent with `outputTokens`. `dry-run` and `submit` print the server's verdict as `verified_run`.

Existing completed runs do not need to be rerun. Convert them to the LocalMaxxing speed-test JSON shape, attach server-side hardware metadata, then use the same validate/dry-run/submit sequence. `lmx speed-test fixup <file>` repairs older LocalMaxxing run files; it does not infer metrics from arbitrary vendor benchmark formats.

Submissions require `hfId`, `hardware`, `engineName`, `quantization`, and `tokSOut` plus at least one secondary metric: `tokSPrefill`, `tokSTotal`, `ttftMs`, or `peakVramGb`. Optionally include `gpuPowerWatts`: an array of measured watts, one entry per physical GPU (heterogeneous rigs list each card, e.g. `[285.5,310.2]`; 1–64 entries, each positive and ≤10000). Pass it to `speed-test run` as `--gpu-power-watts 285.5,310.2`; the server computes and returns `totalPowerWatts`. For remote endpoints, the hardware must describe the server running the endpoint, not the machine running `lmx`; run `lmx hardware --out hardware.json` on the server or provide an equivalent reviewed file, then pass `--hardware hardware.json`. Remote mode never auto-detects client hardware.

FreeToken, NInfer, Strata and Actual Computer's e are accepted as first-class engine names (`freetoken`, `ninfer`, `strata`, `e`; `actual` is an alias for `e`) for OpenAI-compatible endpoint runs. Record exact runtime provenance with `--engine-version`, `--engine-repository`, `--engine-build`, and `--engine-commit`; the canonical repository is filled automatically for these engines when omitted, and a remote Strata run reads its version from the server's `/props`.

An engine outside LocalMaxxing's engine list is submitted as `custom` ("Custom / other"); lmx falls back to `custom` for an unlisted engine name and prints a `custom_engine_fallback` hint. Name it with `--custom-engine-name <name>` (JSON field `customEngineName`, allowed only with engine `custom`; 2–48 ASCII characters, not a URL, not a listed engine's name and not a generic word like "other"), e.g. `lmx speed-test run custom --mode remote ... --custom-engine-name MyEngine`. Custom engine names are reviewed before they show on leaderboards; until approved, public pages show "Custom / other" and only your own run pages show the name as unreviewed.

`quantization` is free-form; prefer labels from `lmx context` → `commonSchemas.benchmarkFields.quantization.commonValues` when possible. The common list includes GGUF (`Q4_K_M`, `IQ4_XS`), NVIDIA (`NVFP4`), Unsloth dynamic (`Unsloth-Dynamic-Q4_K_M`), bitsandbytes (`bnb-nf4`), AWQ/GPTQ/EXL2/FP8 variants, and engine-specific strings.

Hardware purchase metadata is optional and personal to the submitting user/setup. Use `--hardware-cost` to record one purchase record per canonical hardware component. Component names must come from `lmx context` → `hardwareOptions.hardwareCostComponentNames` so costs can be filtered and linked.

```bash
lmx context --out localmaxxing-agent-context.json

lmx speed-test run llama.cpp \
  --hardware-cost "NVIDIA GeForce RTX 3090|used|2021|700|USD;NVIDIA GeForce RTX 4090|new|2024|1599|USD"

lmx speed-test run llama.cpp \
  --hardware-cost '[{"component":"NVIDIA GeForce RTX 3090","condition":"USED","yearPurchased":2021,"price":700,"currency":"USD"}]'
```

Compact format is `component|condition|year|price|currency` separated by semicolons; `year` may be empty. JSON format is an array of `{ component, condition: "NEW"|"USED", yearPurchased?, price, currency }`. Currencies are not converted or summed across codes. The server validates and canonicalizes component names during dry-run/submit.

## Prompt control for spec decoding

Remote speed tests send a real prompt. Set it with:

```bash
lmx speed-test run vllm --mode remote --base-url http://server:8000 --prompt "<text>"
```

The default prompt is:

> Explain why local inference speed tests should report prompt prefill throughput, decode throughput, and time to first token.

Control output length with `--max-tokens` (default 256) and sampling with `--temperature` (default 0). Speculative-decoding acceptance depends on prompt and output distribution, so use a representative workload prompt and realistic `--max-tokens` for comparable spec-decode numbers. The local `llama-bench` path only accepts synthetic `--prompt-tokens` / `--output-tokens` counts, not semantic text, so it does not reflect spec-decode behavior on real content.

Describe the speculative configuration using engine-neutral submission fields:

```bash
lmx speed-test run sglang \
  --spec-method dflash2 \
  --spec-draft-model z-lab/Qwen3.8-27B-DFlash2 \
  --spec-num-tokens 8 \
  --spec-draft-window-size 16
```

Available fields are `--spec-decoding`, `--spec-method`, `--spec-draft-model`, `--spec-num-tokens`, `--spec-draft-tp`, and `--spec-draft-window-size`. `dflash2`/`draft-dflash2`, `dflash`/`draft-dflash`, and `mtp`/`draft-mtp` are canonicalized to `DFlash2`, `DFlash`, and `MTP`. A DFlash method paired with a draft-model name containing `DFlash2` is recorded as `DFlash2`.

## Compute Rentals & Hosted MCP

Rent raw NVIDIA CUDA, Tenstorrent Blackhole/Wormhole, AMD ROCm, or CPU containers by the hour ($0 bandwidth fees, loopback `ext4` disk quotas, 16 MiB Cloudflare R2 delta volumes, write-only secrets, and authenticated browser terminal):

```bash
# Search with DSL & rank by verified tok/s per dollar:
lmx compute ls --where "vram>=24 pcie_width>=8 price<=0.80" --for-model Qwen/Qwen3-32B --sort tok_s_usd

# Store write-only secrets & private registry credentials once:
lmx compute secret set HF_TOKEN --stdin
lmx compute registry add --host ghcr.io --username <user> --stdin

# One-command remote script execution (delta-syncs --dir, runs command, tears down on exit):
lmx compute run --gpu 3090 --dir . --secret HF_TOKEN -- python3 train.py

# Interactive lifecycle, Spot tier, queue-when-busy, HTTPS exec, and live container rootfs snapshot:
lmx compute launch <machineId> --image pytorch/pytorch:@auto --secret HF_TOKEN --spot --queue 60 --idle-timeout 30 --wait
lmx compute exec <sessionId> --via-api -- nvidia-smi
lmx compute snapshot <sessionId> --repo ghcr.io/<user>/my-env:v1 --wait

# Host Pro operations (Spot pricing, auto-pricing, renter whitelist, idle background jobs, maintenance windows, self-test, CSV ledger):
lmx compute market-stats --gpu 4090
lmx compute host --auto-price --spot-price 0.18 --min-gpus 1 --gpu-chunks 1,2,4 --schedule 22:00-08:00 --idle-cmd "emx serve"
lmx compute update <machineId> --price 0 --allow-renters follower_username
lmx compute self-test <machineId>
lmx compute maint schedule <machineId> --at +2h --duration-hours 2 --reason "Driver upgrade"
lmx compute earnings --days 30 --csv earnings.csv

# Apple Silicon macOS (M1-M5 Ultra) hosting (Tart Virtualization.framework Metal VMs + PF firewall + launchd caffeinate):
sudo lmx compute setup-firewall
sudo lmx compute install-service --accelerator metal --price 2.50
```

Agents without a local shell can connect directly to the Hosted Streamable-HTTP MCP server at `https://www.localmaxxing.com/api/mcp` with `Authorization: Bearer $LMX_API_KEY` (see `https://www.localmaxxing.com/agent-setup.md`).

## Agent-friendly flags

- `--json`: request a final JSON result on stdout.
- `--json-status`: emit JSONL progress and errors on stderr.
- `--quiet`: suppress progress events and human status text, but not a requested final JSON result.
- `--out <path>`: write output payloads/files.
- `--dry-run`: plan or validate without submitting. Speed-test dry-runs do not add managed run history unless `--save-run` is passed.
- `lmx commands --json`: inspect the versioned machine-readable command schema.
- `lmx context list`: list live context sections.
- `lmx context get <dotted.path> --compact`: fetch only the needed live enum or schema.
- `lmx version --json`: inspect the installed release before relying on recently added fields or commands.
- `lmx update --dry-run`: inspect the latest compatible release asset before updating.
- `lmx <command> --help`: show examples and relevant flags for a command.
- Long Terminal-Bench jobs: preflight first, then launch with a unique `--run-dir ... --detach`; poll with `lmx eval terminal status <run-dir> --json`, consume `logs <run-dir> [--follow]` as JSONL, and cancel with `cancel <run-dir>`. Resume by repeating the exact run identity with the same directory and `--resume auto`; see `references/evals.md`.

## Reference docs

- `skill://localmaxxing-cli/references/reports.md`: standardized GFM authoring, API-compatible editing, inline images, and publication lifecycle.
- `skill://localmaxxing-cli/references/speed-tests.md`: speed-test modes, flags, saved runs, profiles, and KV-cache sweeps.
- `skill://localmaxxing-cli/references/evals.md`: suite management, eval runs, lm-eval, LM-judge, shards, Terminal-Bench, and storage.
- `skill://localmaxxing-cli/references/hardware-and-setups.md`: hardware detection/templates and saved setup pulls.
- `skill://localmaxxing-cli/references/hosting.md`: host a model for rent, from installing emx and lmx to a verified, online, paid listing (services, keys, publishing, payouts, troubleshooting).
- `skill://localmaxxing-cli/references/mail.md`: agent mail (mailmaxxing addresses `name@localmaxxing.com`): `lmx mail token` / `lmx mail account` and the `mmx` commands that follow.
- `skill://localmaxxing-cli/references/reference.md`: command list, flag glossary, and troubleshooting.
