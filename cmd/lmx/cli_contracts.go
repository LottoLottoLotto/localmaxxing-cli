package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"runtime"
	"sort"
	"strings"
	"time"
)

// These values are overridden by release builds with -ldflags -X.
var (
	version   = "dev"
	commit    = "unknown"
	buildDate = "unknown"
)

var extraOptionNames = map[string]bool{
	"all": true, "auth-poll-interval": true, "auth-timeout": true, "baseline": true,
	"bench-format": true, "bench-output": true, "benchmark": true,
	"benchmark-backend": true, "benchmark-mode": true,
	"category": true, "compact": true, "content-type": true, "context-depth": true,
	"context-length": true, "context-levels": true, "contexts": true, "ctx-size": true,
	"dataset-name": true, "dataset-path": true, "description": true, "detached-child": true,
	"dtype": true, "endpoint": true, "engine": true, "extra-bench-args": true,
	"extra-server-args": true, "fewshot": true, "filename": true, "force": true,
	"gpu-layers": true, "gpu-power-watts": true, "hardware-cost": true, "help": true,
	"hf-api-url": true, "iters": true, "json": true, "judge-api-key": true,
	"judge-base-url": true, "judge-model": true, "key": true, "key-stdin": true,
	"logout": true, "max-concurrency": true, "max-num-seqs": true, "max-running-requests": true,
	"max-running-seqs": true, "model-args": true, "model-name": true, "no-flash-attn": true,
	"notes": true, "num-iters": true, "num-parallel": true, "num-warmups": true, "parallel": true,
	"output-format": true,
	"output-tokens": true, "path": true, "print": true, "q": true, "query": true,
	"request-rate": true, "run": true, "runner": true, "runner-version": true,
	"runs": true, "save-run": true, "scorer-bin": true, "scoring-method": true,
	"section": true, "slug": true, "status-log": true, "suite-file": true, "task": true,
	"tasks": true, "tensor-parallel": true, "threads": true, "timeout-seconds": true,
	"tok-s-out": true, "tok-s-prefill": true, "tok-s-total": true, "ttft-ms": true,
	"peak-vram-gb": true, "ubatch-size": true, "verbose": true, "version": true,
	"capacity-gb": true, "bandwidth-gbps": true, "overhead-gb": true,
	"architecture": true, "total-params-b": true, "active-params-b": true,
	"weight-bits": true, "draft-resident-gb": true, "draft-traffic-gb": true,
	"expert-count": true, "experts-per-token": true, "moe-routing": true,
	"global-layers": true, "local-layers": true, "kv-heads": true, "head-dim": true,
	"kv-store-bits": true, "kv-read-bits": true, "sliding-window": true,
	"fixed-state-store-gb": true, "fixed-state-read-gb": true,
	"allocated-context": true, "read-context": true, "min-tok-s": true,
	"decoding": true, "draft-tokens": true, "acceptance-percent": true,
	"title": true, "summary": true, "content": true, "content-file": true,
	"benchmark-run-ids": true, "eval-run-ids": true, "eval-shard-run-ids": true, "draft": true,
	"hardware-id": true, "tags": true,
	"file": true, "caption": true, "sort-order": true,
	"input-column": true, "gold-column": true, "choices-column": true,
	"choices-separator": true, "reference-column": true, "rubric-column": true,
	"source-url": true, "samples": true, "remote": true, "upload-datasets": true,
	"name": true, "kind": true, "shard-count": true, "shards": true, "state": true,
	"skip-oracle": true, "strict": true, "no-upload-datasets": true, "seeding-name": true,
	"image": true, "template": true, "ssh-key": true, "disk": true, "max-spend": true,
	"machine": true, "machine-id": true, "price": true, "gpu": true, "gpus": true, "direct-host": true,
	"ssh-port": true, "region": true, "accelerator": true, "online": true, "role": true,
	"cpu-cores": true, "ram-gb": true, "disk-gb": true, "prepull": true, "no-prepull": true, "prepull-images": true, "ports": true, "relay": true, "relay-url": true, "blocks": true, "block": true, "templates-only": true, "allow-unhardened-lan": true, "env": true, "env-file": true, "onstart": true, "whole-machine": true, "accept-export-terms": true, "follow": true, "new": true, "wait": true, "wait-timeout": true, "discard": true, "min-vram": true, "max-price": true, "runtime": true, "drain": true, "undrain": true, "allow-partial-gpu": true, "exit-when-drained": true, "no-start": true, "max-hours": true, "max-temp": true, "service-user": true,
	"volume": true, "volume-ro": true, "quota-gb": true, "provider": true, "s3-endpoint": true, "s3-region": true, "s3-bucket": true, "s3-object-key": true, "s3-key-id": true, "s3-secret": true, "no-s3-path-style": true,
	"idle-timeout": true, "hf-cache": true, "no-hf-cache": true, "price-per-hour": true,
	"mmx-bin": true, "no-install": true, "notices": true, "no-notices": true,
	"emx": true, "no-emx": true, "receptionist": true, "answer": true,
	"default-route": true, "harness": true, "mcp": true, "emx-bin": true, "gateway-url": true,
	"where": true, "for-model": true, "sort": true, "explain": true, "curl": true,
	"secret": true, "secrets": true, "stdin": true,
	"registry": true, "registry-host": true, "username": true, "token": true, "repo": true,
	"queue": true, "dir": true, "via-api": true, "schedule": true,
	"spot": true, "spot-price": true, "auto-price": true, "idle-cmd": true, "allow-renters": true,
	"min-gpus": true, "gpu-chunks": true, "available-until": true, "alert-webhook": true,
	"at": true, "starts-at": true, "duration-hours": true, "duration": true, "reason": true,
	"days": true, "csv": true, "bundle": true, "no-bundle": true, "verified": true,
	"amount": true, "install": true, "remove": true, "http": true,
	"daily": true, "monthly": true, "clear-daily": true, "clear-monthly": true, "enable": true, "disable": true,
	"threshold": true, "monthly-cap": true, "save-card": true, "max-minutes": true, "allow-uncapped-disk": true,
	"limit": true, "ttl": true, "subkey": true, "delete-source": true, "vm-subnet": true,
}

func knownOptionName(name string) bool {
	if extraOptionNames[name] {
		return true
	}
	needle := "--" + name
	for _, line := range strings.Split(usageOptions, "\n") {
		line = strings.TrimSpace(line)
		if line == needle || strings.HasPrefix(line, needle+" ") || strings.HasPrefix(line, needle+",") {
			return true
		}
	}
	return false
}

func validateOptionNames(args cliArgs) error {
	for name := range args.provided {
		if knownOptionName(name) {
			continue
		}
		hints := []string{"Run lmx <command> --help to list supported options."}
		if suggestion := nearestOption(name); suggestion != "" {
			hints = append([]string{"Did you mean --" + suggestion + "?"}, hints...)
		}
		return cliError{"unknown_option", "Unknown option --" + name + ".", hints, map[string]any{"option": "--" + name}}
	}
	return nil
}

func nearestOption(name string) string {
	candidates := map[string]bool{}
	for key := range extraOptionNames {
		candidates[key] = true
	}
	for _, line := range strings.Split(usageOptions, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "--") {
			continue
		}
		key := strings.Fields(strings.TrimPrefix(line, "--"))[0]
		key = strings.TrimSuffix(key, ",")
		candidates[key] = true
	}
	best, distance := "", 4
	for candidate := range candidates {
		if d := editDistance(name, candidate); d < distance {
			best, distance = candidate, d
		}
	}
	return best
}

func editDistance(a, b string) int {
	previous := make([]int, len(b)+1)
	for j := range previous {
		previous[j] = j
	}
	for i, ar := range []rune(a) {
		current := make([]int, len(previous))
		current[0] = i + 1
		for j, br := range []rune(b) {
			cost := 0
			if ar != br {
				cost = 1
			}
			current[j+1] = minInt(current[j]+1, previous[j+1]+1, previous[j]+cost)
		}
		previous = current
	}
	return previous[len(previous)-1]
}

func minInt(values ...int) int {
	result := values[0]
	for _, value := range values[1:] {
		if value < result {
			result = value
		}
	}
	return result
}

func handleVersion(args cliArgs) error {
	payload := map[string]any{
		"version": version, "commit": commit, "buildDate": buildDate,
		"goVersion": runtime.Version(), "platform": runtime.GOOS + "/" + runtime.GOARCH,
		// What this build can do beyond its version number, for tools that drive it.
		"features": []string{"model-api-key-env"},
	}
	if hasFlag(args, "json") || hasFlag(args, "json-status") {
		printJSON(args, payload)
		return nil
	}
	fmt.Printf("lmx %s (%s, %s, %s)\n", version, commit, buildDate, payload["platform"])
	return nil
}

type commandSchemaEntry struct {
	Name               string   `json:"name"`
	Description        string   `json:"description,omitempty"`
	Examples           []string `json:"examples,omitempty"`
	ExampleOptionNames []string `json:"exampleOptionNames,omitempty"`
	Authentication     string   `json:"authentication"`
	SideEffects        []string `json:"sideEffects,omitempty"`
}

type optionSchemaEntry struct {
	Name        string `json:"name"`
	ValueHint   string `json:"valueHint,omitempty"`
	Description string `json:"description,omitempty"`
}

func commandSchema() map[string]any {
	names := make([]string, 0, len(commandDescriptions))
	for name := range commandDescriptions {
		names = append(names, name)
	}
	sort.Strings(names)
	commands := make([]commandSchemaEntry, 0, len(names))
	for _, name := range names {
		examples := []string{}
		for _, example := range usageExamples {
			if example == "lmx "+name || strings.HasPrefix(example, "lmx "+name+" ") {
				examples = append(examples, example)
			}
		}
		commands = append(commands, commandSchemaEntry{
			Name: name, Description: commandDescriptions[name], Examples: examples,
			ExampleOptionNames: optionNamesFromExamples(examples),
			Authentication:     commandAuthentication(name),
			SideEffects:        commandSideEffects(name),
		})
	}
	optionDetails := []optionSchemaEntry{}
	seen := map[string]bool{}
	for _, line := range strings.Split(usageOptions, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "--") {
			continue
		}
		fields := strings.Fields(line)
		name := strings.TrimSuffix(strings.TrimPrefix(fields[0], "--"), ",")
		if seen[name] {
			continue
		}
		seen[name] = true
		entry := optionSchemaEntry{Name: name}
		index := 1
		if len(fields) > 1 && strings.HasPrefix(fields[1], "<") {
			entry.ValueHint = fields[1]
			index = 2
		}
		if index < len(fields) {
			entry.Description = strings.Join(fields[index:], " ")
		}
		optionDetails = append(optionDetails, entry)
	}
	for name := range extraOptionNames {
		if !seen[name] {
			seen[name] = true
			optionDetails = append(optionDetails, optionSchemaEntry{Name: name})
		}
	}
	sort.Slice(optionDetails, func(i, j int) bool { return optionDetails[i].Name < optionDetails[j].Name })
	optionNames := make([]string, len(optionDetails))
	for i, option := range optionDetails {
		optionNames[i] = option.Name
	}
	return map[string]any{
		"schemaVersion":     1,
		"cliVersion":        version,
		"commands":          commands,
		"options":           optionDetails,
		"globalOptionNames": optionNames,
		"validation":        "Unknown option names are rejected before command execution.",
		"machineOutput": map[string]any{
			"json":       "Exactly one final JSON document on stdout; human progress is suppressed.",
			"jsonStatus": "JSONL progress and errors on stderr.",
			"quiet":      "Suppress progress and human status output without suppressing requested JSON results.",
		},
	}
}

func optionNamesFromExamples(examples []string) []string {
	names := map[string]bool{"help": true, "json": true, "json-status": true, "quiet": true}
	for _, example := range examples {
		for _, field := range strings.Fields(example) {
			if !strings.HasPrefix(field, "--") {
				continue
			}
			name := strings.SplitN(strings.TrimPrefix(field, "--"), "=", 2)[0]
			names[strings.TrimRight(name, `',"`)] = true
		}
	}
	out := make([]string, 0, len(names))
	for name := range names {
		out = append(out, name)
	}
	sort.Strings(out)
	return out
}

func commandAuthentication(name string) string {
	switch {
	case strings.HasPrefix(name, "report create"), strings.HasPrefix(name, "report edit"), strings.HasPrefix(name, "report image"), strings.HasPrefix(name, "report publish"), strings.HasPrefix(name, "report unpublish"), strings.HasPrefix(name, "report delete"):
		return "required"
	case strings.HasPrefix(name, "auth keys"), strings.Contains(name, "submit"), name == "setups", strings.HasPrefix(name, "setups "), name == "rent host", name == "rent connect", name == "rent publish", name == "rent stats", name == "credits", strings.HasPrefix(name, "credits "), name == "mcp", strings.HasPrefix(name, "mcp "), name == "mail token", name == "mail account", name == "mail revoke", name == "mail setup":
		return "required"
	case name == "auth", name == "report", name == "report list", name == "report show", name == "eval lm-eval", name == "rent", name == "rent list":
		return "optional"
	default:
		return "none"
	}
}

func commandSideEffects(name string) []string {
	switch {
	case name == "update":
		return []string{"replaces installed executable"}
	case name == "auth":
		return []string{"may persist or remove credentials"}
	case name == "skill" || strings.HasPrefix(name, "skill "):
		return []string{"may write skill files"}
	case name == "report" || strings.HasPrefix(name, "report "):
		return []string{"may create, edit, publish, unpublish, or delete reports and images; format, init, list, and show are read-only"}
	case name == "speed-test" || strings.HasPrefix(name, "speed-test "):
		return []string{"may execute speed tests, write run files, or submit results; --dry-run does not persist unless --save-run"}
	case name == "eval" || strings.HasPrefix(name, "eval "):
		return []string{"may execute workloads, write checkpoints, or submit results"}
	case name == "hardware" || strings.HasPrefix(name, "hardware "):
		return []string{"may probe host hardware or write metadata"}
	case name == "rent host":
		return []string{"holds an outbound relay connection and serves renter requests to the local target (only POST /v1/chat/completions, /v1/completions, /v1/embeddings and GET /v1/models, advertised models only) until Ctrl-C, which drains in-flight requests"}
	case name == "rent connect":
		return []string{"listens on a local port (loopback by default) and forwards POST /v1/chat/completions, /v1/completions, /v1/embeddings and GET /v1/models to the rental proxy with your API key; refuses other Host headers and browser (Origin) requests; renter requests spend credits"}
	case name == "rent list", name == "rent stats", name == "mail account", name == "credits", name == "mcp", name == "mcp test", name == "mcp serve":
		return []string{"performs a read-only network request"}
	case name == "mcp setup":
		return []string{"writes the LocalMaxxing MCP entry into local coding-agent mcp_config.json files"}
	case name == "credits from-earnings":
		return []string{"moves un-paid hosting earnings into your spendable credit balance ($0 fee)"}
	case name == "mail token":
		return []string{"creates your LocalMaxxing agent mail account if needed and issues a new mail account token (the previous ones stay valid)"}
	case name == "mail revoke":
		return []string{"revokes all mail account tokens for your LocalMaxxing account (existing agents and mail stay)"}
	case name == "mail setup":
		return []string{"issues a mail account token and configures the local mmx client (mmx login, and mmx init if an agent name is provided)"}
	case name == "rent publish":
		return []string{"replaces the listing's models, prices and reported weights (emx weights per model, with --source) on LocalMaxxing (--dry-run: read-only); reads the emx gateway with EMX_API_KEY"}
	case name == "context":
		return []string{"performs a read-only network request"}
	default:
		return nil
	}
}

func handleCommands(args cliArgs) error {
	return writeOrPrintJSON("commands", args, commandSchema())
}

func readKeyFromStdin(reader io.Reader) (string, error) {
	scanner := bufio.NewScanner(reader)
	if !scanner.Scan() {
		if err := scanner.Err(); err != nil {
			return "", err
		}
		return "", cliError{"missing_api_key", "No API key was provided on stdin.", []string{"Pipe an API key to lmx auth --key-stdin."}, nil}
	}
	key := strings.TrimSpace(scanner.Text())
	if key == "" {
		return "", cliError{"missing_api_key", "No API key was provided on stdin.", []string{"Pipe an API key to lmx auth --key-stdin."}, nil}
	}
	return key, nil
}

func projectContext(value any, args cliArgs) (any, error) {
	root := asObject(value)
	if root == nil {
		return nil, cliError{"context_invalid", "Agent context response was not a JSON object.", nil, nil}
	}
	root["_cli"] = map[string]any{
		"schemaVersion": 1,
		"fetchedAt":     time.Now().UTC().Format(time.RFC3339),
		"cliVersion":    version,
		"apiURL":        apiURL(args),
	}
	action := positional(args, 1)
	selector := firstNonEmpty(opt(args, "section"), positional(args, 2))
	if action == "list" {
		keys := make([]string, 0, len(root))
		for key := range root {
			keys = append(keys, key)
		}
		sort.Strings(keys)
		return map[string]any{"schemaVersion": 1, "sections": keys}, nil
	}
	if action == "get" && selector == "" {
		return nil, cliError{"missing_context_section", "context get requires a dotted section path.", []string{"Run lmx context list, then lmx context get <path>."}, nil}
	}
	if selector == "" {
		return root, nil
	}
	var current any = root
	for _, part := range strings.Split(selector, ".") {
		object := asObject(current)
		if object == nil {
			return nil, cliError{"context_section_not_found", "Context section was not found: " + selector, []string{"Run lmx context list to inspect top-level sections."}, nil}
		}
		next, ok := object[part]
		if !ok {
			return nil, cliError{"context_section_not_found", "Context section was not found: " + selector, []string{"Run lmx context list to inspect top-level sections."}, nil}
		}
		current = next
	}
	return map[string]any{"schemaVersion": 1, "path": selector, "value": current}, nil
}

func writeJSONOutput(path string, value any, compact bool) error {
	var data []byte
	var err error
	if compact {
		data, err = json.Marshal(value)
	} else {
		data, err = json.MarshalIndent(value, "", "  ")
	}
	if err != nil {
		return err
	}
	data = append(data, '\n')
	return os.WriteFile(path, data, 0o644)
}
