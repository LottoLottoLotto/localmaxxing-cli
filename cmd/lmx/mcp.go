package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

func mcpEndpointURL(args cliArgs) string {
	return strings.TrimRight(apiURL(args), "/") + "/api/mcp"
}

func handleMCP(sub string, args cliArgs) error {
	switch strings.ToLower(strings.TrimSpace(sub)) {
	case "", "status":
		return handleMCPStatus(args)
	case "setup", "install":
		return handleMCPSetup(args)
	case "test", "check":
		return handleMCPTest(args)
	case "serve", "stdio", "proxy":
		return handleMCPServe(args)
	default:
		return cliError{
			"unknown_command",
			"Unknown mcp subcommand: " + sub,
			[]string{"Supported: `lmx mcp` (status), `lmx mcp setup [agy|cursor|claude-code|all]`, `lmx mcp test`, `lmx mcp serve`"},
			nil,
		}
	}
}

type mcpHarnessTarget struct {
	Name       string
	ConfigPath string
}

func defaultMCPHarnessTargets() []mcpHarnessTarget {
	home, _ := os.UserHomeDir()
	if home == "" {
		return nil
	}
	return []mcpHarnessTarget{
		{Name: "agy", ConfigPath: filepath.Join(home, ".gemini", "config", "mcp_config.json")},
		{Name: "cursor", ConfigPath: filepath.Join(home, ".cursor", "mcp.json")},
		{Name: "claude-code", ConfigPath: filepath.Join(home, ".claude.json")},
	}
}

func hasLocalMaxxingMCPEntry(cfgPath string) bool {
	raw, err := os.ReadFile(cfgPath)
	if err != nil {
		return false
	}
	var doc map[string]any
	if json.Unmarshal(raw, &doc) != nil {
		return false
	}
	servers, _ := doc["mcpServers"].(map[string]any)
	_, ok := servers["localmaxxing"]
	return ok
}

func handleMCPStatus(args cliArgs) error {
	url := mcpEndpointURL(args)
	targets := defaultMCPHarnessTargets()
	items := make([]map[string]any, 0, len(targets))
	for _, t := range targets {
		items = append(items, map[string]any{
			"harness":    t.Name,
			"configPath": t.ConfigPath,
			"configured": hasLocalMaxxingMCPEntry(t.ConfigPath),
		})
	}
	if hasFlag(args, "json") {
		printJSON(args, map[string]any{
			"hostedMcpUrl": url,
			"apiKeyFound":  apiKey(args) != "",
			"harnesses":    items,
		})
		return nil
	}
	fmt.Printf("LocalMaxxing Hosted MCP Server (zero local daemon needed)\n")
	fmt.Printf("  Endpoint: %s\n", url)
	fmt.Printf("  API Key:  %v\n", apiKey(args) != "")
	for _, t := range targets {
		state := "not configured"
		if hasLocalMaxxingMCPEntry(t.ConfigPath) {
			state = "configured"
		}
		fmt.Printf("  %-12s %-15s (%s)\n", t.Name+":", state, t.ConfigPath)
	}
	fmt.Printf("\nAuto-configure your agents: lmx mcp setup\nVerify live connection:     lmx mcp test\n")
	return nil
}

func handleMCPSetup(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx mcp setup needs a saved LocalMaxxing API key (`lmx auth login`).")
	}
	want := strings.ToLower(strings.TrimSpace(firstNonEmpty(opt(args, "harness"), positional(args, 2), "all")))
	useDirectHTTP := hasFlag(args, "http")
	selfExe, err := os.Executable()
	if err != nil || selfExe == "" {
		selfExe = "lmx"
	}
	url := mcpEndpointURL(args)

	var entry map[string]any
	if useDirectHTTP {
		entry = map[string]any{
			"url": url,
			"headers": map[string]string{
				"Authorization": "Bearer " + key,
			},
		}
	} else {
		// Stdio bridge keeps the secret API key out of mcp_config.json (reads ~/.config/localmaxxing/ at runtime)
		// and works identically across Antigravity, Claude Desktop, Claude Code, Cursor, and Windsurf.
		serveArgs := []string{"mcp", "serve"}
		if customURL := opt(args, "api-url"); customURL != "" {
			serveArgs = append(serveArgs, "--api-url", customURL)
		}
		entry = map[string]any{
			"command": selfExe,
			"args":    serveArgs,
		}
	}

	var updated []string
	for _, t := range defaultMCPHarnessTargets() {
		if want != "all" && want != t.Name {
			continue
		}
		// For `all`, always configure Antigravity if ~/.gemini exists, and Cursor/Claude if their parent dir or file exists
		if want == "all" && t.Name != "agy" {
			if _, stErr := os.Stat(t.ConfigPath); stErr != nil {
				if _, dirErr := os.Stat(filepath.Dir(t.ConfigPath)); dirErr != nil || t.Name == "claude-code" {
					continue
				}
			}
		}
		if err := upsertMCPServerEntry(t.ConfigPath, "localmaxxing", entry); err != nil {
			return fmt.Errorf("configure %s (%s): %w", t.Name, t.ConfigPath, err)
		}
		updated = append(updated, fmt.Sprintf("%s (%s)", t.Name, t.ConfigPath))
	}
	if len(updated) == 0 {
		return cliError{"invalid_argument", fmt.Sprintf("Unknown --harness %q (choose agy, cursor, claude-code, or all).", want), nil, nil}
	}
	if hasFlag(args, "json") {
		printJSON(args, map[string]any{"ok": true, "mode": map[bool]string{true: "http", false: "stdio"}[useDirectHTTP], "configured": updated, "endpoint": url})
		return nil
	}
	for _, u := range updated {
		fmt.Printf("Configured LocalMaxxing MCP for %s\n", u)
	}
	fmt.Printf("Run `lmx mcp test` to verify live tool discovery and account access.\n")
	return nil
}

func upsertMCPServerEntry(cfgPath, serverName string, entry map[string]any) error {
	if err := os.MkdirAll(filepath.Dir(cfgPath), 0o700); err != nil {
		return err
	}
	doc := map[string]any{}
	if raw, err := os.ReadFile(cfgPath); err == nil && len(bytes.TrimSpace(raw)) > 0 {
		if uErr := json.Unmarshal(raw, &doc); uErr != nil {
			return fmt.Errorf("parse existing JSON: %w", uErr)
		}
	}
	servers, ok := doc["mcpServers"].(map[string]any)
	if !ok || servers == nil {
		servers = map[string]any{}
	}
	servers[serverName] = entry
	doc["mcpServers"] = servers
	formatted, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return err
	}
	formatted = append(formatted, '\n')
	return os.WriteFile(cfgPath, formatted, 0o600)
}

func callHostedMCPRPC(ctx context.Context, endpoint, key string, payload any) (int, []byte, error) {
	raw, err := json.Marshal(payload)
	if err != nil {
		return 0, nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(raw))
	if err != nil {
		return 0, nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	req.Header.Set("User-Agent", "lmx/"+version)
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	resp, err := apiHTTPClient.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	return resp.StatusCode, body, err
}

func handleMCPTest(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx mcp test needs a LocalMaxxing API key.")
	}
	endpoint := mcpEndpointURL(args)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	t0 := time.Now()
	st1, initRaw, err := callHostedMCPRPC(ctx, endpoint, key, map[string]any{
		"jsonrpc": "2.0",
		"id":      1,
		"method":  "initialize",
		"params":  map[string]any{"protocolVersion": "2025-03-26", "clientInfo": map[string]any{"name": "lmx-cli", "version": version}},
	})
	if err != nil {
		return err
	}
	if st1 != http.StatusOK {
		return fmt.Errorf("MCP initialize failed (HTTP %d): %s", st1, strings.TrimSpace(string(initRaw)))
	}

	st2, toolsRaw, err := callHostedMCPRPC(ctx, endpoint, key, map[string]any{
		"jsonrpc": "2.0",
		"id":      2,
		"method":  "tools/list",
	})
	if err != nil || st2 != http.StatusOK {
		return fmt.Errorf("MCP tools/list failed (HTTP %d): %v", st2, err)
	}
	var toolsResp struct {
		Result struct {
			Tools []struct {
				Name string `json:"name"`
			} `json:"tools"`
		} `json:"result"`
	}
	_ = json.Unmarshal(toolsRaw, &toolsResp)
	toolNames := make([]string, 0, len(toolsResp.Result.Tools))
	for _, t := range toolsResp.Result.Tools {
		toolNames = append(toolNames, t.Name)
	}

	st3, auditRaw, err := callHostedMCPRPC(ctx, endpoint, key, map[string]any{
		"jsonrpc": "2.0",
		"id":      3,
		"method":  "tools/call",
		"params":  map[string]any{"name": "audit_compute_spend", "arguments": map[string]any{}},
	})
	if err != nil || st3 != http.StatusOK {
		return fmt.Errorf("MCP audit_compute_spend failed (HTTP %d): %v", st3, err)
	}
	elapsedMs := time.Since(t0).Milliseconds()

	if hasFlag(args, "json") {
		printJSON(args, map[string]any{
			"ok":        true,
			"endpoint":  endpoint,
			"latencyMs": elapsedMs,
			"toolCount": len(toolNames),
			"tools":     toolNames,
		})
		return nil
	}
	fmt.Printf("LocalMaxxing MCP Live Check: PASS (%d ms)\n", elapsedMs)
	fmt.Printf("  Endpoint: %s\n", endpoint)
	fmt.Printf("  Tools (%d): %s\n", len(toolNames), strings.Join(toolNames, ", "))
	_ = auditRaw
	return nil
}

// handleMCPServe implements a stateless stdio <-> Streamable-HTTP MCP JSON-RPC bridge so any local
// MCP client can connect without putting raw API keys in mcp_config.json.
func handleMCPServe(args cliArgs) error {
	return serveMCPStdio(os.Stdin, os.Stdout, mcpEndpointURL(args), apiKey(args))
}

func serveMCPStdio(in io.Reader, out io.Writer, endpoint, key string) error {
	if key == "" {
		return missingAPIKey("lmx mcp serve needs a saved LocalMaxxing API key (`lmx auth login`).")
	}
	scanner := bufio.NewScanner(in)
	scanner.Buffer(make([]byte, 64*1024), 16*1024*1024)
	for scanner.Scan() {
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 {
			continue
		}
		if !json.Valid(line) {
			fmt.Fprintln(out, `{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}`)
			continue
		}
		isBatch := line[0] == '['
		expectReply := false
		var reqID any
		if isBatch {
			var batch []map[string]any
			if json.Unmarshal(line, &batch) != nil || len(batch) == 0 {
				fmt.Fprintln(out, `{"jsonrpc":"2.0","id":null,"error":{"code":-32600,"message":"Invalid Request"}}`)
				continue
			}
			for _, item := range batch {
				_, hasID := item["id"]
				method, _ := item["method"].(string)
				if hasID && !strings.HasPrefix(method, "notifications/") {
					expectReply = true
					break
				}
			}
		} else {
			var msg map[string]any
			if json.Unmarshal(line, &msg) != nil {
				fmt.Fprintln(out, `{"jsonrpc":"2.0","id":null,"error":{"code":-32600,"message":"Invalid Request"}}`)
				continue
			}
			idVal, hasID := msg["id"]
			reqID = idVal
			method, _ := msg["method"].(string)
			expectReply = hasID && !strings.HasPrefix(method, "notifications/")
		}

		ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
		status, respBody, err := callHostedMCPRPC(ctx, endpoint, key, json.RawMessage(line))
		cancel()
		if !expectReply || status == http.StatusAccepted {
			// JSON-RPC notifications expect no response frame on stdout.
			continue
		}
		if err != nil || (status != http.StatusOK && len(bytes.TrimSpace(respBody)) == 0) {
			errMsg := "upstream MCP request failed"
			if err != nil {
				errMsg = err.Error()
			}
			errFrame, _ := json.Marshal(map[string]any{
				"jsonrpc": "2.0",
				"id":      reqID,
				"error":   map[string]any{"code": -32000, "message": errMsg},
			})
			fmt.Fprintln(out, string(errFrame))
			continue
		}
		// Compact response to a single newline-delimited JSON-RPC frame per MCP stdio spec.
		var compact bytes.Buffer
		if json.Compact(&compact, bytes.TrimSpace(respBody)) == nil && compact.Len() > 0 {
			fmt.Fprintln(out, compact.String())
		}
	}
	return scanner.Err()
}
