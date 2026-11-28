package main

import (
	"encoding/json"
	"net/http"
	"reflect"
	"testing"
)

// fakeModel answers probes like an OpenAI-compatible server with the given features.
func fakeModel(tools, jsonMode, schema, logprobs, extraSampling, reasoningNone, thinks bool) rentParamProbe {
	return func(body map[string]any) (int, map[string]any) {
		_, topK := body["top_k"]
		_, repetition := body["repetition_penalty"]
		if (topK || repetition) && !extraSampling {
			return http.StatusBadRequest, nil
		}
		if _, ok := body["min_p"]; ok && !extraSampling {
			return http.StatusBadRequest, nil
		}
		if body["reasoning_effort"] == "none" && !reasoningNone {
			return http.StatusBadRequest, nil
		}
		message := map[string]any{"role": "assistant", "content": "ok"}
		if _, ok := body["tools"]; ok && tools {
			message["tool_calls"] = []any{map[string]any{"id": "c1", "type": "function", "function": map[string]any{"name": "get_weather", "arguments": `{"city":"Lisbon"}`}}}
		}
		if rf, ok := body["response_format"].(map[string]any); ok {
			switch {
			case rf["type"] == "json_object" && jsonMode, rf["type"] == "json_schema" && schema:
				message["content"] = `{"answer": 4}`
			}
		}
		if thinks && body["reasoning_effort"] != "none" {
			message["reasoning_content"] = "Let me think."
		}
		choice := map[string]any{"index": 0, "message": message}
		if body["logprobs"] == true && logprobs {
			choice["logprobs"] = map[string]any{"content": []any{map[string]any{"token": "ok", "logprob": -0.1, "top_logprobs": []any{map[string]any{"token": "ok", "logprob": -0.1}}}}}
		}
		// Round trip through JSON, as an answer from the wire.
		raw, _ := json.Marshal(map[string]any{"choices": []any{choice}})
		var answer map[string]any
		_ = json.Unmarshal(raw, &answer)
		return http.StatusOK, answer
	}
}

// Each feature is declared only when the model shows it: a server that takes `tools` but never calls a
// tool, or answers JSON mode with prose, does not support it.
func TestRentDetectParams(t *testing.T) {
	all := rentDetectParams(fakeModel(true, true, true, true, true, true, true))
	if !reflect.DeepEqual(all, rentParameterNames) {
		t.Fatalf("full-featured model: %v", all)
	}
	plain := rentDetectParams(fakeModel(false, false, false, false, false, false, false))
	want := []string{"seed", "stop", "temperature", "top_p", "presence_penalty", "frequency_penalty", "max_tokens"}
	if !reflect.DeepEqual(plain, want) {
		t.Fatalf("plain model: %v, want %v", plain, want)
	}
	jsonOnly := rentDetectParams(fakeModel(false, true, false, false, false, true, false))
	if !sliceContainsString(jsonOnly, "response_format") || sliceContainsString(jsonOnly, "structured_outputs") || sliceContainsString(jsonOnly, "tools") {
		t.Fatalf("JSON mode only: %v", jsonOnly)
	}
	// vLLM with speculative decoding refuses min_p only: the others are still declared.
	noMinP := rentDetectParams(func(body map[string]any) (int, map[string]any) {
		if _, ok := body["min_p"]; ok {
			return http.StatusBadRequest, nil
		}
		return fakeModel(false, false, false, false, true, true, false)(body)
	})
	if !sliceContainsString(noMinP, "top_k") || !sliceContainsString(noMinP, "repetition_penalty") || sliceContainsString(noMinP, "min_p") {
		t.Fatalf("min_p refused: %v", noMinP)
	}
	broken := rentDetectParams(func(map[string]any) (int, map[string]any) { return http.StatusInternalServerError, nil })
	if broken != nil {
		t.Fatalf("a failing server declares nothing: %v", broken)
	}
}

func TestRentParseParams(t *testing.T) {
	args := cliArgs{opts: map[string]string{}, repeated: map[string][]string{"params": {"a=logprobs,tools", "b=all", "*=none"}}}
	got, err := rentParseParams(args)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got["a"], []string{"tools", "logprobs"}) || len(got["b"]) != len(rentParameterNames) || len(got["*"]) != 0 {
		t.Fatalf("got %v", got)
	}
	bad := cliArgs{opts: map[string]string{}, repeated: map[string][]string{"params": {"a=tools,teleport"}}}
	if _, err := rentParseParams(bad); err == nil {
		t.Fatal("unknown parameter accepted")
	}
}

// --params wins over probing; a model that is not running is not probed (the listing keeps its earlier
// declaration), so publishing never starts a model just to probe it.
func TestRentResolveParams(t *testing.T) {
	probed := []string{}
	probeOf := func(model string) rentParamProbe {
		probed = append(probed, model)
		return fakeModel(true, true, true, true, true, true, true)
	}
	notes := []string{}
	got := rentResolveParams([]string{"flagged", "running", "stopped"}, map[string][]string{"flagged": {"tools"}}, true,
		func(m string) bool { return m != "stopped" }, probeOf, func(event string, _ map[string]any) { notes = append(notes, event) })
	if !reflect.DeepEqual(got["flagged"], []string{"tools"}) || len(got["running"]) != len(rentParameterNames) {
		t.Fatalf("got %v", got)
	}
	if _, ok := got["stopped"]; ok || !reflect.DeepEqual(probed, []string{"running"}) || !reflect.DeepEqual(notes, []string{"rent_publish_params_skipped"}) {
		t.Fatalf("stopped model: got %v, probed %v, notes %v", got, probed, notes)
	}
	if got := rentResolveParams([]string{"m"}, map[string][]string{}, false, func(string) bool { return true }, probeOf, func(string, map[string]any) {}); len(got) != 0 {
		t.Fatalf("--no-detect-params probed: %v", got)
	}
}
