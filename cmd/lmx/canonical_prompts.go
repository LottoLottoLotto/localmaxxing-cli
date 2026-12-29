package main

import (
	"context"
	"strings"
	"time"
)

// canonicalPrompt mirrors lib/canonicalPrompts.ts on localmaxxing.com. A
// speed-test run earns the "Verified run" badge when it measures the full
// 5-category canonical prompt spectrum (prose, code, reasoning, json,
// summarize), so the text here must match the server byte-for-byte.
// Never edit an existing prompt; add a new id instead.
type canonicalPrompt struct {
	ID              string
	Category        string
	ShortLabel      string
	Title           string
	MinOutputTokens int
	Text            string
}

var canonicalPrompts = []canonicalPrompt{
	{
		ID:              "reasoning-v1",
		Category:        "reasoning",
		ShortLabel:      "Reasoning",
		Title:           "Mixed reasoning",
		MinOutputTokens: 256,
		Text: strings.Join([]string{
			"You are helping a small robotics club plan a weekend build. Work through each part carefully and show your reasoning.",
			"",
			"1. The club has 7 members and a budget of 412 dollars. A motor driver costs 18.50, a microcontroller 23.75, and each member wants one of each plus a shared 3D-printer spool at 27.90. After buying everything, they split the remainder evenly on batteries priced at 6.35 each. How many batteries can they buy in total, and how much money is left over?",
			"",
			"2. Two members disagree about wheel size. Alice says a larger wheel gives more torque at the ground; Ben says it gives more speed. Explain who is right, what tradeoff is actually involved, and how gear ratio changes the answer.",
			"",
			"3. Write a short, plain-English procedure (six to nine steps) for safely testing a new motor circuit for the first time, including what to check before applying power.",
			"",
			"4. Finally, propose one creative feature for the robot that would be unusual for a club project, and give two concrete risks with how you would mitigate each.",
			"",
			"Answer all four parts in order with clear headings.",
		}, "\n"),
	},
	{
		ID:              "code-v1",
		Category:        "code",
		ShortLabel:      "Code",
		Title:           "Code generation",
		MinOutputTokens: 256,
		Text: strings.Join([]string{
			"Implement a small command-line tool in Python called `logtally`.",
			"",
			"Requirements:",
			"- It reads newline-delimited JSON log records from stdin. Each record has `ts` (ISO-8601 string), `level` (one of DEBUG, INFO, WARN, ERROR), `service` (string), and optional `latency_ms` (number).",
			"- It prints, per service, the count of records by level and the p50 and p95 of `latency_ms` (ignore records without latency).",
			"- Malformed lines must be counted and reported at the end, never crash the program.",
			"- Support a `--since <ISO timestamp>` flag that drops earlier records.",
			"- Use only the standard library.",
			"",
			"After the code, explain in two or three sentences how you computed percentiles and why you chose that method, then list three edge cases a unit test suite should cover.",
		}, "\n"),
	},
	{
		ID:              "prose-v1",
		Category:        "prose",
		ShortLabel:      "Prose",
		Title:           "Creative prose",
		MinOutputTokens: 256,
		Text: strings.Join([]string{
			"Write a vivid, original short scene (400 to 550 words) set inside an overnight ferry terminal during a winter storm.",
			"",
			"Include:",
			"- Two strangers waiting for the delayed 2:15 a.m. crossing who strike up a quiet conversation over lukewarm vending-machine coffee.",
			"- Concrete sensory details: the sound of the hull against rubber bumpers, salt crust on boots, flickering fluorescent signage, and the smell of diesel and wet wool.",
			"- At least six lines of natural dialogue that reveal why one of them is reluctant to board.",
			"- An understated ending just as the boarding horn sounds.",
			"",
			"Avoid clichés and keep the prose grounded and specific.",
		}, "\n"),
	},
	{
		ID:              "json-v1",
		Category:        "json",
		ShortLabel:      "JSON",
		Title:           "Structured JSON",
		MinOutputTokens: 256,
		Text: strings.Join([]string{
			"Output a single valid JSON object (no markdown fences, no commentary before or after) representing a cluster inventory and maintenance schedule for a small inference lab.",
			"",
			"Schema requirements:",
			"- `cluster_id`: string",
			"- `generated_at`: ISO-8601 UTC timestamp string",
			"- `nodes`: array of exactly 4 node objects, each with `hostname`, `region`, `rack`, `gpus` (array of objects with `slot`, `model`, `vram_gb`, `temp_c`, `power_w`), `cpu_model`, `ram_gb`, `status` (\"healthy\" | \"draining\" | \"maintenance\"), and `active_models` (array of `{ name, quant, ctx_len, tok_s }`).",
			"- `maintenance_windows`: array of 3 objects with `id`, `node`, `start_utc`, `duration_min`, `reason`, and `rollback_steps` (array of 3 concise strings).",
			"- `summary`: object with `total_gpus`, `total_vram_gb`, and `healthy_nodes` matching the numbers in `nodes`.",
		}, "\n"),
	},
	{
		ID:              "summarize-v1",
		Category:        "summarize",
		ShortLabel:      "Summary",
		Title:           "Technical summary",
		MinOutputTokens: 256,
		Text: strings.Join([]string{
			"Read the incident notes below and produce: (1) a concise three-sentence executive summary, (2) a chronological timeline with 5 bullet points, (3) a root-cause analysis separating the trigger from the contributing factors, and (4) four concrete preventive action items with owners and verification criteria.",
			"",
			"Incident notes:",
			"At 03:14 UTC on Tuesday, automated alerts fired for elevated 503 responses on the inference gateway in us-east. Initial dashboards showed GPU utilization dropping from 84% to 9% across six worker nodes while gateway CPU climbed to 96%. On-call engineers first suspected a bad model weight push from Monday evening, but rolling back the model manifest at 03:29 UTC did not restore traffic. Inspection of gateway logs at 03:38 UTC revealed thousands of stuck SSE streams waiting on an upstream health probe that had defaulted to no response-header timeout after a proxy refactor deployed at 02:50 UTC. One worker node had entered a thermal throttle state and accepted TCP connections without writing HTTP headers; because the load balancer kept routing retries to that node while health checks hung, every gateway worker pool exhausted its file descriptors within 20 minutes. At 03:47 UTC, engineers drained the throttled node and restarted the gateway pods with a 15-second header timeout override. Error rates returned below 0.2% by 03:54 UTC. Roughly 11,400 requests failed over 40 minutes; zero data was lost, and all failed billable requests were automatically refunded.",
		}, "\n"),
	},
	{
		ID:              "prefill-v1",
		Category:        "prefill",
		ShortLabel:      "Prefill (4k)",
		Title:           "Long prefill (4k)",
		MinOutputTokens: 64,
		Text:            canonicalPrefillV1Text,
	},
}

func isSpectrumPromptFlag(id string) bool {
	switch strings.ToLower(strings.TrimSpace(id)) {
	case "all", "spectrum":
		return true
	default:
		return false
	}
}

func embeddedCanonicalPrompt(id string) (canonicalPrompt, bool) {
	for _, prompt := range canonicalPrompts {
		if prompt.ID == id || prompt.Category == strings.ToLower(strings.TrimSpace(id)) {
			return prompt, true
		}
	}
	return canonicalPrompt{}, false
}

func canonicalPromptIDs(prompts []canonicalPrompt) []string {
	ids := make([]string, 0, len(prompts))
	for _, prompt := range prompts {
		ids = append(ids, prompt.ID)
	}
	return ids
}

// fetchCanonicalPrompts loads the live canonical prompt list from
// GET /api/agent-context so a CLI build that predates a new prompt id can
// still run it. Any failure yields nil; callers fall back to the embedded table.
func fetchCanonicalPrompts(args cliArgs) []canonicalPrompt {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	value, err := fetchJSONContext(ctx, "GET", apiURL(args)+"/api/agent-context", "", nil)
	if err != nil {
		return nil
	}
	items := anySlice(asObject(value)["canonicalPrompts"])
	if len(items) == 0 {
		return nil
	}
	prompts := make([]canonicalPrompt, 0, len(items))
	for _, item := range items {
		obj := asObject(item)
		id := stringValue(obj["id"])
		text := stringValue(obj["text"])
		if obj == nil || id == "" || text == "" {
			continue
		}
		if sha := stringValue(obj["sha256"]); sha != "" && sha != sha256Hex(text) {
			continue
		}
		prompts = append(prompts, canonicalPrompt{
			ID:              id,
			Category:        stringValue(obj["category"]),
			ShortLabel:      stringValue(obj["shortLabel"]),
			Title:           stringValue(obj["title"]),
			MinOutputTokens: int(numberField(obj, "minOutputTokens")),
			Text:            text,
		})
	}
	if len(prompts) == 0 {
		return nil
	}
	return prompts
}

// resolveCanonicalSpectrum returns all 6 canonical spectrum prompts (5 decode
// categories + 4k prefill), preferring the server's live list when it includes
// all categories and falling back to the embedded table.
func resolveCanonicalSpectrum(args cliArgs) []canonicalPrompt {
	if remote := fetchCanonicalPrompts(args); len(remote) >= len(canonicalPrompts) {
		hasCats := true
		for _, p := range remote {
			if p.Category == "" {
				hasCats = false
				break
			}
		}
		if hasCats {
			return remote
		}
	}
	out := make([]canonicalPrompt, len(canonicalPrompts))
	copy(out, canonicalPrompts)
	return out
}

// resolveCanonicalPrompt returns the prompt for --canonical-prompt <id>,
// preferring the server's copy and falling back to the embedded table.
func resolveCanonicalPrompt(args cliArgs, id string) (canonicalPrompt, error) {
	embedded, haveEmbedded := embeddedCanonicalPrompt(id)
	source := "embedded"
	selected := embedded
	found := haveEmbedded
	if remote := fetchCanonicalPrompts(args); remote != nil {
		for _, prompt := range remote {
			if prompt.ID != id && prompt.Category != strings.ToLower(strings.TrimSpace(id)) {
				continue
			}
			selected = prompt
			found = true
			source = "server"
			if !haveEmbedded {
				source = "server_only"
			} else if prompt.Text == embedded.Text {
				source = "embedded_matches_server"
			}
			break
		}
	}
	if !found {
		return canonicalPrompt{}, cliError{"unknown_canonical_prompt", "Unknown canonical prompt id: " + id, []string{"Use \"all\" for the full 5-category verified spectrum, or one of: " + strings.Join(canonicalPromptIDs(canonicalPrompts), ", ") + ".", "Run lmx context get canonicalPrompts to list the server's current prompts."}, nil}
	}
	printStatus(args, "canonical_prompt_source", map[string]any{"id": selected.ID, "category": selected.Category, "source": source, "sha256": sha256Hex(selected.Text)})
	return selected, nil
}
