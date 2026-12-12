# CLI reference

Raw HTTP API docs are available from the site through `GET /api/agent-context` and `GET /api/openapi.json`.

## Top-level commands

- `lmx context`: fetch live enum values and schemas.
- `lmx auth`: manage LocalMaxxing API authentication.
- `lmx hardware`: detect, validate, or template hardware metadata.
- `lmx setups`: list and pull saved account setups.
- `lmx model`: search or resolve HuggingFace model IDs; `list|show` the local inventory (lmx store, snapshots, HF cache, `--scan-dir`/`LMX_MODEL_DIRS` folders) with details from config.json, safetensors headers and GGUF metadata; `pull|snapshot|snapshots|import|verify|remove` manage downloads (`--download-connections`, `--models-dir`); `load|unload|loaded|logs` serve a local model through the emx gateway (`--name`, `--engine`, `--gpus`, `--context-length`, `--tensor-parallel`, `--gpu-layers`, `--mem-fraction`, `--idle-unload`, `--server-args`; unload `--all`, `--forget`).
- `lmx gateway start [--service]|stop|status|logs`: the emx gateway, one endpoint for every loaded model (`--gateway-url`/`LMX_GATEWAY_URL`, `--emx-bin`/`LMX_EMX_BIN`). Endpoint commands without `--base-url` route through it while it is up; `--no-gateway` disables.
- `lmx rent list [--mine]|host <listingId>... [--target URL] [--target-key KEY] [--model NAME]... [--max-concurrency N] [--relay-url wss://...]|connect <listingId> [--host H] [--port N] [--rental-token T]|publish <listingId> [--model NAME]... [--target URL] [--dry-run]`: rentals. A listing offers models with per-model prices; `publish` sets them from the emx gateway (`EMX_API_KEY` admin; emx prices, USD per 1M tokens, are published as is: listings are priced in USD per 1M tokens), and renter requests for any other model are refused by the site and the host. Hosting (Pro) holds an outbound relay connection (`LMX_RELAY_URL`, default `wss://<api-url host>/relay/v1/agent`; `ws://` only to localhost) and enforces the route allowlist, model list (default: the emx gateway's running models; other targets' `/v1/models`; duplicate or case-variant `model` keys are 400) and concurrency locally; renter requests reach the target with `--target-key`/`LMX_RENT_TARGET_KEY` (`EMX_API_KEY` only discovers models). Connect proxies exactly POST `/v1/chat/completions|completions|embeddings` and GET `/v1/models` to `<api-url>/api/rentals/<id>/v1/...` with your API key, refuses other Host headers and any request with an `Origin` header, and rejects `--host 0.0.0.0`/`::`.
- `lmx mail token [--json]|account [--json]`: agent mail (mailmaxxing, `name@localmaxxing.com`). `token` creates the account (first time, with the plan's limits) and issues an `mmx` account token (shown once), printing `mmx login <domain> --token <token>` and `mmx init NAME@<domain>`; `account` shows limits, usage and agents. See `mail.md`.
- `lmx auth hf --token-stdin|status|logout`: the Hugging Face token (`HF_TOKEN`, else `HF_TOKEN_PATH` / `$HF_HOME/token`, shared with `hf auth login`).
- `lmx profile`: save and manage reusable CLI defaults.
- `lmx engines` / `lmx engine`: list engine helpers.
- `lmx server`: build or run local model server commands.
- `lmx endpoint`: discover OpenAI-compatible endpoints.
- `lmx kvcache`: run KV-cache/context sweeps.
- `lmx speed-test`: create, repair, manage, validate, and submit inference speed tests; `speed-test matrix` runs/imports llm-inference-bench concurrency × context matrices.
- `lmx eval`: discover shard datasets and registered suites, run evals, and submit results.
- `lmx report`: create, edit, publish, and manage model reports.
- `lmx calculate`: calculate model memory fit and decode ceilings.
- `lmx skill`: print or install the bundled agent skill.
- `lmx update`: securely update a release binary; use `--dry-run` to inspect the asset first.
- `lmx version`: print release/build metadata; prefer `--json` for automation.
- `lmx commands`: print the versioned machine-readable command and option schema.

## Flag glossary

Global/auth/output:

- `--api-url <url>`: LocalMaxxing origin; default `https://www.localmaxxing.com`.
- `LMX_API_KEY`: preferred authentication for agents; avoids command-line secret exposure.
- `--api-key <key>`: API key argument; defaults to `LMX_API_KEY`, then saved config. Avoid it in agent traces and shell history.
- `lmx auth --key-stdin`: persist one newline-terminated key read from stdin.
- `--no-browser`: do not open the device-login browser automatically.
- `--profile <name>`: load saved defaults from `lmx profile save`.
- `--json`: request a final JSON result on stdout.
- `--json-status`: machine mode with progress/errors as JSONL on stderr.
- `--quiet`: suppress progress and human status output.
- `--compact`: emit one-line JSON for context and other JSON-producing commands.
- `--out <path>`: write computed payload/result JSON, or write `SKILL.md` for `lmx skill print`.
- `--dir <dir>`: target skills directory for `lmx skill install`; default `.claude/skills`.
- `--submit`: upload run to LocalMaxxing.
- `--dry-run`: plan or validate without submission. Speed-test dry-runs do not create managed run history unless `--save-run` is passed.
- `--save-run`: explicitly add a speed-test dry-run to managed run history.

Model/eval:

- `--model <hfId>`: HuggingFace model ID.
- `--backend <name>`: lm-eval backend name; default `hf`.
- `--model-args <args>`: lm-eval `--model_args` value.
- `--num-fewshot <n>`: lm-eval `--num_fewshot` override.
- `--lm-eval-bin <path>`: lm-eval executable; default `lm_eval`.
- `--results <path>`: existing native lm-eval output JSON for `eval run` upload. For `eval lm-eval`, the native harness result destination (default `localmaxxing-lm-eval-results.json`), distinct from the imported payload at `--out`. Timestamped harness results are collected from an isolated current-run directory; previous results are not reused. With `--json`, harness output goes to stderr.
- `--kind <kind>`: storage upload kind, usually `artifact` or `dataset`.
- `--format <format>`: output/storage format. `speed-test runs show` and `speed-test runs compare` support `table`, `ascii`, or `json`; storage uploads use `json`, `jsonl`, `parquet`, or `zip`.
- `--item-count <n>`: optional record/sample count for storage metadata.
- `--limit <n>`: optional search/list result limit.
- `--offset <n>`: pagination offset for authenticated remote speed-test submissions.

Eval shards and Terminal-Bench:

- `--questions <n>`: eval-shard questions to run.
- `--shard <index>`: pin a specific eval-shard index.
- `--missing-only`: with `eval shard --submit`, run the first missing aggregate shard instead of duplicating a covered default shard.
- `--all-missing`: with `eval shard --submit`, submit every currently missing aggregate shard.
- `--rerun` / `--force`: allow submitting a shard that already has APPROVED aggregate coverage.
- `--answer-extraction <m>`: `none`, `final_answer`, `last_number`, or `regex`.
- `--answer-regex <re>`: regex used with `--answer-extraction regex`.
- `--prompt-template <t>`: eval-shard prompt template using `{{input}}` and `{{choices}}`.
- `--concurrency <n>`: eval-shard parallel requests; default 1.
- `--artifact-limit <n>`: eval-shard traces to submit; default 0 means all. Rejected by `eval terminal submit`, which includes artifacts for every task.
- `--scoring <mode>`: `exact_match`, `loglikelihood`, `llama_cpp_loglikelihood`, `code_execution`, or `cruxeval_execution`.
- `--temperature <f>`: sampling temperature; eval-shard default 0.
- `--top-p <f>`: sampling top_p; default 1.
- `--quant-format <label>`: quantization container format for eval-shard submit.
- `--model-revision <rev>`: model revision for eval-shard submit; default `main`.
- `--task-dir <dir>`: Terminal eval bundle directory.
- `--run-dir <dir>`: durable live Terminal eval checkpoint containing `run.json`, atomic per-task results, default traces, and final `result.json`.
- `--resume <mode>`: Terminal live-run mode `auto` or `none`; defaults to `auto` with `--run-dir`. Auto reuses matching scored tasks and reruns unscored tasks.
- `--detach`: launch `eval terminal run` as a durable background worker. Requires an explicit `--run-dir`; incompatible with `--dry-run`.
- `lmx eval terminal status <run-dir> [--json]`: print one persisted lifecycle/progress snapshot. JSON mode writes exactly one document to stdout.
- `lmx eval terminal logs <run-dir> [--follow]`: replay `events.jsonl` as one complete JSON object per stdout line; follow until durable terminal state plus EOF.
- `lmx eval terminal cancel <run-dir> [--json] [--force]`: request idempotent cooperative cancellation; `--force` skips the grace period and should be reserved for a stuck worker.
- `--dataset <slug>`: Terminal eval dataset slug.
- `--hf-id <hfId>`: canonical HuggingFace model ID for deferred terminal submit.
- `--shard-index <n>`: retry only shard N from an original full canonical Terminal-Bench 2.1 or CRUDbench checkpoint, retaining its stable content-based `runConfig.fullCheckpointId` and full-checkpoint totals. The entire checkpoint is validated before selecting that shard. Omit to submit all canonical shards. Required for isolated checkpoints/noncanonical datasets; isolated shards do not claim full-checkpoint identity.
- `--max-turns <n>`: resolved Terminal eval turn cap; default is the task manifest's, then 200. The built-in loop and Terminus-2 enforce it; arbitrary `--agent-cmd` wrappers only receive `LMX_TERMINAL_MAX_TURNS`, with enforcement reported as `not-enforced`.
- `--max-tokens <n>`: Terminal model completion cap; default 16,384 and 8,192 on retry. A reply that ends inside reasoning with no answer is not counted as malformed: the next call gets twice the default, and the task stops after four such replies in a row. An explicit value applies to every attempt.
- `--agent-timeout <sec>`: Terminal eval whole-agent timeout; default is the task manifest's, then 14,400 seconds.
- `--agent <name>`: built-in terminal agent backend; `terminus-2` uses the embedded Harbor adapter.
- `--agent-cmd <cmd>`: external agent command with `LMX_TERMINAL_*` task, routing, model-auth, requested-turn-cap, and enforced-timeout environment variables.
- `--agent-execution <m>`: `host`, `container`, or `routed-shell`; default `host`.
- `--agent-name <name>`: external terminal agent label; default `external-agent`.
- `--container-base-url <url>`: base URL visible from task containers.
- `--command-timeout <sec>`: terminal per-shell-command timeout; default 1,800 seconds, capped by the remaining whole-agent time.
- `--thinking-level <level>`: thinking used by the evaluated model, recorded with the submission. The built-in harness sends `enable_thinking=false` to Qwen models by default; passing `on`/`low`/`medium`/`high`/`xhigh`/`auto` sends `enable_thinking=true` instead.
- Built-in agent behaviour: while the agent repeats the same commands without a different outcome it is warned, sampled at temperature 0.7 until it moves on, and stopped if the loop continues (6 identical command-and-result turns, or 30 identical command batches). Old turns are replaced by a one-line-per-turn digest once the conversation exceeds its budget. Binary command output is shown to the model as `[binary data: N bytes omitted]`.
- Endpoint outages: when the model server stops answering, the run waits up to 5 minutes for it; if it stays down the run stops with `endpoint_unavailable` and the remaining tasks stay pending. `--resume auto` accepts a different `--base-url` for the same run directory.
- `--endpoint-timeout-seconds <n>`: Terminal model request timeout; default 600 seconds. The first attempt reserves part of the remaining task budget for retry.
- `--trace-dir <dir>`: save per-task `transcript.md`, `verifier.txt`, `prompt.txt`, `instruction.txt`, `result.json` with `wallTimeMs`/`tokenUsage`, and external agent logs.
- `--keep-images`: keep the terminal task images lmx builds, and their build cache (default: after each task lmx removes the image it built and the build-cache records that build created, since a task can need several GB). Kept images are named by their build context and reused by later runs.
- `--shell-mode <mode>`: `persistent` or `stateless`; default `persistent`.
- `--oracle`: run terminal task `solution/solve.sh` instead of the model agent.
- `--llama-scorer <path>`: local helper for `llama_cpp_loglikelihood` scoring.
- `--sandbox-image <name>`: code sandbox image; default `lmx-sandbox`. Build it from the installed CLI with `lmx eval sandbox setup`; verify with `lmx eval sandbox check`.
- `--sandbox-runtime <bin>`: container runtime for code execution; default `docker`.
- `--sandbox-cmd <cmd>`: override sandbox launcher entirely.
- `--sandbox-memory <size>`: sandbox memory cap; default `2g`.
- `--sandbox-cpus <n>`: sandbox CPU cap; default 2.
- `--n-samples <n>`: samples per question for code evals.
- `--k <n>`: pass@k value over `--n-samples`; default 1.
- `--few-shot <n>`: few-shot examples for MBPP-family code evals.

Eval-derived training:

- `lmx eval train rl prepare <imported-bundle-or-parent> --out <rl-dir> --base-model <id-or-path> --environment-factory <module:callable> --allow-benchmark-training`: write prompt-only `prompts.jsonl` and a typed online-GRPO `manifest.json`; completed results and historical pass/fail/reward labels are not accepted.
- `--environment-config <json-file>`: JSON object passed as `config` to the required trusted environment factory; default `{}`.
- `--grpo-config <json-file>`: JSON object of validated GRPO overrides.
- `--environment-factory <module:callable>`: required importable plugin whose factory accepts keyword arguments `bundle_root` and `config`; training is not runnable without it. The environment resets isolated task state, exposes typed/documented tools, and supplies fresh-rollout reward through `get_reward()` while keeping verifier and solution data from the policy.
- `lmx eval train rl run <manifest> [--output-dir <dir>] [--resume auto|none|<checkpoint>] [--python-bin <path>] [--execute]`: validate and print the embedded trainer's direct argv by default; `--execute` runs it and `--trainer-cmd` is unsupported.
- `--output-dir <dir>`: override the manifest's `grpo-output`; it cannot be within the imported source bundles.
- `--resume <selector>`: `auto` (default) starts fresh for empty output or selects the highest valid `checkpoint-N`; `none` requires empty output; an explicit checkpoint must contain `trainer_state.json`.
- `--python-bin <path>`: Python executable for RL run; default `python3`.
- RL prerequisites: install hardware-appropriate PyTorch first, then `python -m pip install 'trl==1.8.0' 'transformers>=5.2.0,<6'`. The environment plugin is trusted code and must sandbox policy tools/verifier execution. `--allow-benchmark-training` acknowledges contamination; report on a separate unseen holdout.

Remote speed test / endpoint:

- `--base-url <url>`: OpenAI-compatible endpoint; accepts host or host plus `/v1`.
- `--mode <mode>`: `remote` endpoint or `local` host command.
- `--served-model <name>`: model name served by endpoint.
- `--model-api-key <key>`: optional bearer token for a remote speed-test endpoint.
- `--prompt <text>` / `--prompt-file <path>`: prompt for the remote endpoint speed test; `--prompt-file -` reads stdin. The two flags are mutually exclusive.
- `--prompt-tokens <n>`: remote target prompt size when prompt text is omitted; endpoint usage is authoritative when counts differ. In local llama.cpp mode, this remains `-p` fresh prompt tokens.
- `--max-tokens <n>`: max generated tokens; remote speed-test default 256.
- `--endpoint-timeout-seconds <n>`: remote endpoint timeout; default 600.
- `--warmup <n>`: untimed warmup requests; default 1.
- `--iterations <n>`: timed remote iterations; median is reported; default 3.
- `--no-stream`: disable streaming for the remote endpoint speed test.
- `--include-server-metadata`: probe optional endpoint `/props` and `/hardware` during discover.

Local speed test / server:

- `--command <cmd>`: local speed-test command, e.g. `llama-bench`.
- `--command-timeout-seconds <n>`: local speed-test command timeout; default unlimited.
- `--host <addr>`: local model server host.
- `--port <n>`: local model server port.
- `--model-path <path>`: llama.cpp model path.
- `--prompt-tokens <n>`: llama-bench `-p` fresh prompt tokens, submitted as `promptTokens`.
- `--depth <n>` / `--prefill-tokens <n>`: llama-bench `-d` cached depth, submitted as `prefillTokens`; KV sweeps use `--levels`.
- `--batch-size <n>`: llama-bench batch size.
- `--micro-batch-size <n>`: llama-bench micro-batch size.
- `--repetitions <n>`: llama-bench repetitions.
- `--benchmark-format <fmt>`: llama-bench output format.
- `--flash-attn`: llama-bench `-fa 1`; use `--no-flash-attn` for `-fa 0`.
- `--cache-type-k <type>`: llama-bench KV cache K type.
- `--cache-type-v <type>`: llama-bench KV cache V type.
- `--server-bin <path>`: server executable override.
- `--bench-kind <kind>`: vLLM benchmark kind: `serve`, `throughput`, or `latency`.
- `--benchmark-output <p>`: engine benchmark JSON output path.
- `--benchmark-bin <path>`: benchmark executable; default `vllm` for vLLM.
- `--python-bin <path>`: Python executable for SGLang commands.
- `--input-len <n>`: prompt/input tokens for built-in speed-test commands.
- `--output-len <n>`: generated/output tokens for built-in speed-test commands.
- `--num-prompts <n>`: number of prompts for vLLM serve/throughput benchmarks.

KV-cache and saved runs:

- `--levels <list>`: KV-cache/context sweep levels, e.g. `10000,20000,30000`.
- `--command-template <cmd>`: local sweep command template using `{input}` and `{output}`.
- `--probe-prompt <text>`: final remote prompt after loading retained context.
- `--filler-token <text>`: repeated token used for remote context filler.
- `--kv-cache-dtype <dtype>`: vLLM KV cache dtype for local latency sweeps.
- `--enable-prefix-caching`: enable vLLM prefix caching.
- `--runs-dir <dir>`: saved speed-test runs directory; default `runs`.
- `--group-by <field>`: group saved-run stats by field.
- `--by <field>`: group saved-run comparisons by field.
- `--metric <field>`: saved-run metric for stats/compare; default `tokSOut`.
- `--metrics <fields>`: comma-separated metrics for comparing two run files.
- `--fields <fields>`: comma-separated saved-run export fields.
- `--hardware-name <text>`: filter saved runs by hardware label substring.
- `--set field=value`: repeat to edit multiple saved or remote run fields; the last assignment to each field wins.
- `--set-json <json>`: merge a JSON object; remote edits also accept nested `engineFlags` and reject unknown fields or ambiguous flat/nested duplicates.
- `--patch <path>`: merge a JSON object file. Edit precedence is patch file, then set-json, then ordered set assignments; explicit false/zero/null are preserved.
- `--unset <fields>`: remove fields from a saved speed-test run.
- `--yes`: confirm saved-run deletion.

Existing speed-test submission:

- `lmx speed-test validate-local <run.json>`: validate the local payload without authentication or writes.
- `lmx speed-test dry-run <run.json>`: apply the live server schema and allowlists without persisting.
- `lmx speed-test submit <run.json>`: submit a completed run without rerunning it.
- `lmx speed-test fixup <run.json>`: normalize a known older LocalMaxxing run file.
- `lmx speed-test add-hardware <run.json> --hardware <hardware.json>`: attach measured-host hardware without rerunning.
- Verification evidence passed through by current releases includes `promptSha256`, `promptSample`, `outputSha256`, `outputSample`, `engineTimingsRaw`, and speculative acceptance fields under `engineFlags`.

Hardware and submission metadata:

- `--hardware <path>`: JSON hardware object required when submitting.
- `--quantization <label>`: quantization label; free-form but common values are exposed by `lmx context` (`commonSchemas.benchmarkFields.quantization.commonValues`) and include GGUF (`Q4_K_M`, `IQ4_XS`), NVIDIA (`NVFP4`), Unsloth (`Unsloth-Dynamic-Q4_K_M`), bitsandbytes (`bnb-nf4`), AWQ/GPTQ/EXL2/FP8 variants. Auto-detected for some remote speed-test and eval-shard paths when omitted.
- `--gpu-name <name>`: hardware template GPU name.
- `--gpu-count <n>`: hardware template GPU count.
- `--vram-gb <gb>`: hardware template VRAM in GB.
- `--cpu <name>`: hardware template CPU name.
- `--ram-gb <gb>`: hardware template system RAM in GB.
- `--os <name>`: hardware template OS name; default runtime OS.
- `--power-watts <n>`: hardware template power draw in watts.
- `--gpu-power-watts <list>`: speed-test submission per-GPU measured watts, e.g. `285.5,310.2`.
- `--hardware-cost <entries|json>`: speed-test submission purchase records. Component names must come from `lmx context` → `hardwareOptions.hardwareCostComponentNames`. Compact entries use `component|condition|year|price|currency` separated by semicolons; JSON uses an array of objects with `component`, `condition`, optional `yearPurchased`, `price`, and `currency`.
- `--hw-class <class>`: hardware template class, e.g. `DISCRETE_GPU` or `CPU_ONLY`.
- `--name <name>`: saved setup name to pull, case-insensitive.
- `--id <id>`: saved setup id to pull.
- `--default`: pull the default saved setup.

## Troubleshooting

- `benchmark_metric_missing`: pass `--tok-s-out` and at least one secondary metric, or run a benchmark path that measures them.
- `missing_remote_hardware`: run `lmx hardware --out hardware.json` on the server and pass that file when submitting.
- `lm-eval` not found: install it with `pip install lm-eval`, or pass `--lm-eval-bin <path>`.
- Missing API key: set `LMX_API_KEY` or pipe it to `lmx auth --key-stdin`. Use `--api-key` only when command-line exposure is acceptable.
- Unknown enum or schema mismatch: run `lmx context list`, then fetch only the required path with `lmx context get <path> --compact`.
