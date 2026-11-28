package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"
)

// Request parameters a rented model supports, in OpenRouter's names (the site's lib/supportedParameters.ts).
// `lmx rent publish` sends them per model; the site lists them in /v1/models and routes pool requests with
// provider.require_parameters only to hosts that declared every parameter they use.
var rentParameterNames = []string{
	"tools", "tool_choice", "parallel_tool_calls", "response_format", "structured_outputs", "logprobs", "top_logprobs",
	"reasoning", "seed", "stop", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
	"repetition_penalty", "max_tokens",
}

// rentParseParams reads --params <model>=<names|all|none> (repeatable; `*` stands for every model).
func rentParseParams(args cliArgs) (map[string][]string, error) {
	out := map[string][]string{}
	// Not optValues: it splits on commas, which separate the names of one model here.
	values := args.repeated["params"]
	if len(values) == 0 && opt(args, "params") != "" {
		values = []string{opt(args, "params")}
	}
	for _, value := range values {
		model, list, ok := strings.Cut(value, "=")
		if !ok || model == "" {
			return nil, cliError{"invalid_option", "--params must be <model>=<names>, <model>=all or <model>=none, e.g. qwen3-8b=tools,tool_choice,logprobs.", []string{"Names: " + strings.Join(rentParameterNames, ", ") + "."}, value}
		}
		names := []string{}
		switch list {
		case "all":
			names = append(names, rentParameterNames...)
		case "none", "":
		default:
			for _, name := range strings.Split(list, ",") {
				name = strings.TrimSpace(name)
				if !sliceContainsString(rentParameterNames, name) {
					return nil, cliError{"invalid_option", "--params: unknown parameter " + name + ".", []string{"Names: " + strings.Join(rentParameterNames, ", ") + "."}, value}
				}
				names = append(names, name)
			}
		}
		out[model] = rentSortParams(names)
	}
	return out, nil
}

// rentSortParams orders names as rentParameterNames lists them, each once.
func rentSortParams(names []string) []string {
	out := []string{}
	for _, name := range rentParameterNames {
		if sliceContainsString(names, name) {
			out = append(out, name)
		}
	}
	return out
}

// rentParamProbe sends one small chat request to the model on the target and returns the HTTP status and
// the decoded answer (nil when it is not JSON).
type rentParamProbe func(body map[string]any) (int, map[string]any)

func rentTargetProbe(cfg rentHostConfig, model string) rentParamProbe {
	return func(body map[string]any) (int, map[string]any) {
		body["model"] = model
		payload, _ := json.Marshal(body)
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
		defer cancel()
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, cfg.Target+"/v1/chat/completions", bytes.NewReader(payload))
		if err != nil {
			return 0, nil
		}
		req.Header.Set("Content-Type", "application/json")
		if key := firstNonEmpty(cfg.TargetKey, cfg.DiscoveryKey); key != "" {
			req.Header.Set("Authorization", "Bearer "+key)
		}
		res, err := cfg.Client.Do(req)
		if err != nil {
			return 0, nil
		}
		defer res.Body.Close()
		var answer map[string]any
		if json.NewDecoder(io.LimitReader(res.Body, 4<<20)).Decode(&answer) != nil {
			answer = nil
		}
		return res.StatusCode, answer
	}
}

// rentAnswerMessage is choices[0].message of a chat answer (nil when absent).
func rentAnswerMessage(answer map[string]any) map[string]any {
	choices, _ := answer["choices"].([]any)
	if len(choices) == 0 {
		return nil
	}
	choice, _ := choices[0].(map[string]any)
	message, _ := choice["message"].(map[string]any)
	return message
}

// rentAnswerJSON parses the answer's text as a JSON object (fences allowed only when `fenced`).
func rentAnswerJSON(answer map[string]any, fenced bool) map[string]any {
	text, _ := rentAnswerMessage(answer)["content"].(string)
	text = strings.TrimSpace(text)
	if fenced {
		text = strings.TrimSpace(strings.TrimSuffix(strings.TrimPrefix(strings.TrimPrefix(text, "```json"), "```"), "```"))
	}
	var value map[string]any
	if json.Unmarshal([]byte(text), &value) != nil {
		return nil
	}
	return value
}

// rentDetectParams finds the parameters a model supports by asking it: each probe is a small request that
// must succeed and, for the features that change the answer, show them (a tool call, JSON, logprobs,
// reasoning). Probes run with reasoning off when the model takes reasoning_effort "none", so a thinking
// model answers within the probes' output limit.
func rentDetectParams(probe rentParamProbe) []string {
	quiet := map[string]any{}
	if status, _ := probe(map[string]any{"messages": rentProbeMessages("Reply with the word ok."), "max_tokens": 8, "reasoning_effort": "none"}); status == http.StatusOK {
		quiet["reasoning_effort"] = "none"
	}
	ask := func(prompt string, extra map[string]any) (int, map[string]any) {
		body := map[string]any{"messages": rentProbeMessages(prompt), "max_tokens": 400}
		for k, v := range quiet {
			body[k] = v
		}
		for k, v := range extra {
			body[k] = v
		}
		return probe(body)
	}
	found := []string{}
	if status, _ := ask("Reply with the word ok.", map[string]any{
		"temperature": 0.7, "top_p": 0.9, "stop": []string{"\n\n\n"}, "seed": 7, "presence_penalty": 0.1, "frequency_penalty": 0.1,
	}); status == http.StatusOK {
		found = append(found, "temperature", "top_p", "stop", "seed", "presence_penalty", "frequency_penalty", "max_tokens")
	} else {
		return nil // the basics fail: nothing below can be trusted
	}
	// One at a time: engines differ (vLLM with speculative decoding refuses min_p but takes the others).
	for name, value := range map[string]any{"top_k": 20, "min_p": 0.05, "repetition_penalty": 1.05} {
		if status, _ := ask("Reply with the word ok.", map[string]any{name: value}); status == http.StatusOK {
			found = append(found, name)
		}
	}
	if status, answer := ask("Reply with the word ok.", map[string]any{"logprobs": true, "top_logprobs": 2}); status == http.StatusOK {
		choices, _ := answer["choices"].([]any)
		if len(choices) > 0 {
			logprobs, _ := choices[0].(map[string]any)["logprobs"].(map[string]any)
			content, _ := logprobs["content"].([]any)
			if len(content) > 0 {
				found = append(found, "logprobs")
				if first, _ := content[0].(map[string]any); first != nil {
					if top, _ := first["top_logprobs"].([]any); len(top) > 0 {
						found = append(found, "top_logprobs")
					}
				}
			}
		}
	}
	tools := []map[string]any{{"type": "function", "function": map[string]any{
		"name": "get_weather", "description": "Current weather for a city",
		"parameters": map[string]any{"type": "object", "properties": map[string]any{"city": map[string]any{"type": "string"}}, "required": []string{"city"}},
	}}}
	if status, answer := ask("What is the weather in Lisbon? Use the tool.", map[string]any{
		"tools": tools, "tool_choice": map[string]any{"type": "function", "function": map[string]any{"name": "get_weather"}},
	}); status == http.StatusOK {
		if calls, _ := rentAnswerMessage(answer)["tool_calls"].([]any); len(calls) > 0 {
			found = append(found, "tools", "tool_choice")
			if status, _ := ask("What is the weather in Lisbon? Use the tool.", map[string]any{"tools": tools, "parallel_tool_calls": false}); status == http.StatusOK {
				found = append(found, "parallel_tool_calls")
			}
		}
	}
	if status, answer := ask(`Return a JSON object whose key "answer" is 4.`, map[string]any{"response_format": map[string]any{"type": "json_object"}}); status == http.StatusOK && rentAnswerJSON(answer, true) != nil {
		found = append(found, "response_format")
	}
	schema := map[string]any{"type": "json_schema", "json_schema": map[string]any{"name": "answer", "strict": true, "schema": map[string]any{
		"type": "object", "properties": map[string]any{"answer": map[string]any{"type": "integer"}}, "required": []string{"answer"}, "additionalProperties": false,
	}}}
	if status, answer := ask("What is 2 + 2?", map[string]any{"response_format": schema}); status == http.StatusOK {
		if value := rentAnswerJSON(answer, false); value != nil {
			if _, ok := value["answer"].(float64); ok {
				found = append(found, "structured_outputs", "response_format")
			}
		}
	}
	// Reasoning: a level the template takes (low, high and xhigh cover Qwen 3.5+ and DeepSeek V4), and an
	// answer that shows reasoning.
	for _, effort := range []string{"low", "high", "xhigh"} {
		status, answer := probe(map[string]any{"messages": rentProbeMessages("What is 17 * 23?"), "max_tokens": 1024, "reasoning_effort": effort})
		if status != http.StatusOK {
			continue
		}
		message := rentAnswerMessage(answer)
		for _, field := range []string{"reasoning", "reasoning_content"} {
			if text, _ := message[field].(string); strings.TrimSpace(text) != "" {
				found = append(found, "reasoning")
			}
		}
		break
	}
	return rentSortParams(found)
}

func rentProbeMessages(prompt string) []map[string]any {
	return []map[string]any{{"role": "user", "content": prompt}}
}

// rentResolveParams decides each published model's declaration: --params when given, else what probing
// the model finds when it is running (detect), else none sent (the site keeps the last declaration).
func rentResolveParams(models []string, flags map[string][]string, detect bool, running func(string) bool, probeOf func(string) rentParamProbe, status func(string, map[string]any)) map[string][]string {
	out := map[string][]string{}
	names := append([]string(nil), models...)
	sort.Strings(names)
	for _, model := range names {
		if list, ok := flags[model]; ok {
			out[model] = list
			continue
		}
		if list, ok := flags["*"]; ok {
			out[model] = list
			continue
		}
		if !detect {
			continue
		}
		if !running(model) {
			status("rent_publish_params_skipped", map[string]any{"model": model, "note": "not running, so its parameters were not probed; the listing keeps its earlier declaration. Load it and publish again, or pass --params " + model + "=<names>."})
			continue
		}
		list := rentDetectParams(probeOf(model))
		if len(list) == 0 {
			status("rent_publish_params_failed", map[string]any{"model": model, "note": "a plain request to it failed, so no parameters were detected; the listing keeps its earlier declaration."})
			continue
		}
		out[model] = list
	}
	return out
}
