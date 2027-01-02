package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// ── rent host: the hardware behind a listing ────────────────────────────────

// rentHardwareEvery is how often a host reports its hardware again.
var rentHardwareEvery = 6 * time.Hour

// rentHardwareReport is the part of detectHardware the site compares with the listing's hardware.
func rentHardwareReport(hw map[string]any) map[string]any {
	report := map[string]any{"hwClass": hw["hwClass"]}
	for _, key := range []string{"cpu", "ramGb", "unifiedMemoryGb"} {
		if value, ok := hw[key]; ok {
			report[key] = value
		}
	}
	switch hw["hwClass"] {
	case "UNIFIED":
		report["chip"] = hw["cpu"]
	case "DISCRETE_GPU":
		gpus, _ := hw["gpus"].([]map[string]any)
		if len(gpus) == 0 && hw["gpuName"] != nil {
			count, _ := hw["gpuCount"].(int)
			for range max(1, count) {
				gpu := map[string]any{"name": hw["gpuName"]}
				if gb, ok := hw["vramGb"]; ok {
					gpu["vramGb"] = gb
				}
				gpus = append(gpus, gpu)
			}
		}
		report["gpus"] = gpus
	}
	return report
}

// rentTargetIsLocal reports whether the target runs on this machine, so that its hardware is the listing's.
func rentTargetIsLocal(target string) bool {
	parsed, err := url.Parse(target)
	if err != nil {
		return false
	}
	if isLoopbackHost(parsed.Hostname()) {
		return true
	}
	addrs, _ := net.InterfaceAddrs()
	for _, addr := range addrs {
		if ip, ok := addr.(*net.IPNet); ok && ip.IP.String() == parsed.Hostname() {
			return true
		}
	}
	return false
}

// rentReportHardware sends the detected hardware to the site for each hosted listing and says what came of it. A site
// that does not know the request, or cannot be reached, changes nothing: hosting goes on.
func rentReportHardware(ctx context.Context, cfg rentHostConfig, hw map[string]any) {
	body, _ := json.Marshal(rentHardwareReport(hw))
	for _, listing := range cfg.Listings {
		var answer struct {
			Check    string `json:"check"`
			Filled   bool   `json:"filled"`
			Listed   string `json:"listed"`
			Detected string `json:"detected"`
		}
		if rentPostHardware(ctx, cfg, listing, body, &answer) != nil {
			continue
		}
		fields := map[string]any{"listing": listing, "detected": answer.Detected}
		if answer.Listed != "" {
			fields["listed"] = answer.Listed
		}
		switch {
		case answer.Filled:
			fields["note"] = "The listing named no hardware, so it now shows what was detected here. Correct it on the listing's edit page if it is wrong."
			cfg.Status("rent_host_hardware_filled", fields)
		case answer.Check == "MISMATCH":
			fields["note"] = "The listing names other hardware than this machine has. Renters see both, and it cannot be activated again until they agree: correct it on the listing's edit page, or host from the machine that serves the model."
			cfg.Status("rent_host_hardware_mismatch", fields)
		case answer.Check == "PARTIAL":
			fields["note"] = "This machine has only part of the listed hardware. That is fine if other machines serve the model with it."
			cfg.Status("rent_host_hardware_partial", fields)
		case answer.Check == "MATCH":
			cfg.Status("rent_host_hardware_ok", fields)
		}
	}
}

func rentPostHardware(ctx context.Context, cfg rentHostConfig, listing string, body []byte, answer any) error {
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(cfg.SiteURL, "/")+"/api/rentals/"+url.PathEscape(listing)+"/hardware", bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+cfg.APIKey)
	req.Header.Set("Content-Type", "application/json")
	res, err := cfg.Client.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return fmt.Errorf("HTTP %d", res.StatusCode)
	}
	return json.NewDecoder(io.LimitReader(res.Body, 1<<20)).Decode(answer)
}
