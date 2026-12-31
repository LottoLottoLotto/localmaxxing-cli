package main

import (
	"fmt"
	"regexp"
	"strings"
)

// customEngineID is the listed engine ("Custom / other") a run names when its
// engine is not on LocalMaxxing's list; --custom-engine-name then names it.
const customEngineID = "custom"

// listedEngines mirrors the site's ENGINE_OPTIONS and ENGINE_DISPLAY_NAMES
// (lib/engineOptions.ts): the only engine names POST /api/speed-tests accepts.
var listedEngines = map[string]string{
	"llama.cpp": "llama.cpp", "bunn-llama": "Bunn Llama", "lmstudio": "LM Studio",
	"vllm": "vLLM", "sglang": "SGLang", "freetoken": "FreeToken", "ollama": "Ollama",
	"exllamav2": "ExLlamaV2", "exllamav3": "ExLlamaV3", "mlx": "MLX", "llmd": "ZML/LLMD",
	"tensorrt-llm": "TensorRT-LLM", "ninfer": "NInfer", "capy-flash": "capy-flash",
	"text-generation-webui": "text-generation-webui", "lmdeploy": "LMDeploy",
	"mlc-llm": "MLC-LLM", "tgi": "TGI", "hipfire": "hipfire", "tinygrad": "tinygrad",
	"atlas": "Atlas Inference", "lucebox": "Lucebox", "dwarfstar": "DwarfStar (antriez/ds4)",
	"ember": "Ember", "tqllm": "TQLLM", "strata": "Strata", "loculus-core": "Loculus Core",
	"e": "e (Actual Computer)", "localai": "LocalAI", "ttmx": "TenstorrentMaxxing", "tensorfold": "TensorFold", "tundra": "Tundra", customEngineID: "Custom / other",
}

// Same rules as the site's lib/customEngine.ts; the server enforces them too.
var (
	customEngineNamePattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9 ._+\-/()]*$`)
	customEngineKeyStrip    = regexp.MustCompile(`[^a-z0-9]`)
	genericCustomEngineKeys = map[string]bool{"custom": true, "other": true, "unknown": true, "none": true, "na": true, "test": true, "engine": true, "default": true}
)

func customEngineKey(name string) string {
	return customEngineKeyStrip.ReplaceAllString(strings.ToLower(name), "")
}

// listedEngine maps an engine name to the listed engine it is submitted as.
// Names outside the list are submitted as custom (unlisted reports that).
func listedEngine(name string) (engine string, unlisted bool) {
	engine = normalizeEngineName(name)
	if engine == "" {
		return "", false
	}
	if lower := strings.ToLower(strings.TrimSpace(engine)); listedEngines[lower] != "" {
		return lower, false
	}
	return customEngineID, true
}

// validateCustomEngineName checks a whitespace-normalized custom engine name
// for a run whose (listed) engine is engine.
func validateCustomEngineName(name, engine string) error {
	if engine != customEngineID {
		return cliError{"custom_engine_name_requires_custom", fmt.Sprintf("--custom-engine-name is only allowed with engine custom, not %s.", firstNonEmpty(engine, "(none)")), []string{"Submit the run with engine custom (lmx speed-test run custom ..., or --engine-name custom for a matrix) to name an engine outside LocalMaxxing's list.", "Drop --custom-engine-name for a listed engine."}, map[string]any{"engineName": engine, "customEngineName": name}}
	}
	invalid := func(message string, hints ...string) error {
		return cliError{"invalid_custom_engine_name", message, hints, map[string]any{"customEngineName": name}}
	}
	if len(name) < 2 || len(name) > 48 {
		return invalid("--custom-engine-name must be 2-48 characters.")
	}
	if strings.Contains(name, "://") || strings.HasPrefix(strings.ToLower(name), "www.") {
		return invalid("--custom-engine-name must be an engine name, not a URL.", "Pass the source repository with --engine-repository.")
	}
	if !customEngineNamePattern.MatchString(name) {
		return invalid("--custom-engine-name must start with a letter or digit and use only ASCII letters, digits, spaces and . _ + - / ( ).")
	}
	key := customEngineKey(name)
	if genericCustomEngineKeys[key] || key == customEngineKey(listedEngines[customEngineID]) {
		return invalid(fmt.Sprintf("%q is too generic for a custom engine name.", name), "Name the engine you ran, e.g. its project name.")
	}
	for id, display := range listedEngines {
		if id != customEngineID && (key == customEngineKey(id) || key == customEngineKey(display)) {
			return invalid(fmt.Sprintf("%q is the listed engine %s; submit it as engine %s instead of custom.", name, display, id))
		}
	}
	return nil
}

// submissionEngine resolves the engine a run is saved or submitted under and
// its custom engine name: --custom-engine-name, else saved (from a run file).
// An engine outside the site's list becomes custom, with a hint to name it.
func submissionEngine(engineName, saved string, args cliArgs) (engine, customName string, err error) {
	engine, unlisted := listedEngine(engineName)
	customName = strings.Join(strings.Fields(firstNonEmpty(opt(args, "custom-engine-name"), saved)), " ")
	if unlisted && customName == "" {
		printStatus(args, "custom_engine_fallback", map[string]any{
			"engine":      strings.TrimSpace(engineName),
			"submittedAs": customEngineID,
			"hint":        fmt.Sprintf("%q is not on LocalMaxxing's engine list, so the run is submitted as custom (\"Custom / other\"). Pass --custom-engine-name %s to name it; custom engine names are reviewed before they show on leaderboards.", strings.TrimSpace(engineName), shellQuote(strings.TrimSpace(engineName))),
		})
	}
	if customName == "" {
		return engine, "", nil
	}
	if err := validateCustomEngineName(customName, engine); err != nil {
		return "", "", err
	}
	return engine, customName, nil
}

// setCustomEngineName stores a resolved custom engine name on a run payload,
// or drops a stale one.
func setCustomEngineName(payload map[string]any, name string) {
	if name == "" {
		delete(payload, "customEngineName")
		return
	}
	payload["customEngineName"] = name
}

// applyCustomEnginePatch adds --custom-engine-name to a remote edit. When the
// edit also sets engineName it is resolved like a submission; otherwise the
// server checks the name against the run's stored engine.
func applyCustomEnginePatch(patch map[string]any, args cliArgs) error {
	if _, setsEngine := patch["engineName"]; setsEngine {
		engine, customName, err := submissionEngine(stringValue(patch["engineName"]), stringValue(patch["customEngineName"]), args)
		if err != nil {
			return err
		}
		patch["engineName"] = engine
		if customName != "" {
			patch["customEngineName"] = customName
		}
		return nil
	}
	name := strings.Join(strings.Fields(firstNonEmpty(opt(args, "custom-engine-name"), stringValue(patch["customEngineName"]))), " ")
	if name == "" {
		return nil
	}
	if err := validateCustomEngineName(name, customEngineID); err != nil {
		return err
	}
	patch["customEngineName"] = name
	return nil
}
