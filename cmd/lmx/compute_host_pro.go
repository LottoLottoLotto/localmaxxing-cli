package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/LottoLottoLotto/localmaxxing-cli/internal/computetunnel"
)

// ─── Host Idle Background Job Runner (`lmx compute host --idle-cmd`) ─────────

type idleBackgroundRunner struct {
	command     string
	mu          sync.Mutex
	cmd         *exec.Cmd
	doneCh      chan struct{}
	lastExitAt  time.Time
	pausedByPod bool
}

func newIdleBackgroundRunner(command string) *idleBackgroundRunner {
	c := strings.TrimSpace(command)
	if c == "" {
		return nil
	}
	return &idleBackgroundRunner{command: c}
}

// EnsureRunning starts the host's idle command if no renter pods are active/starting and it is not already running.
func (r *idleBackgroundRunner) EnsureRunning() {
	if r == nil || r.command == "" {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.pausedByPod = false
	if r.cmd != nil {
		select {
		case <-r.doneCh:
			r.cmd = nil
			r.doneCh = nil
		default:
			return
		}
	}
	if !r.lastExitAt.IsZero() && time.Since(r.lastExitAt) < 5*time.Second {
		return
	}

	cmd := exec.Command("sh", "-c", r.command)
	configureDetachedCommand(cmd)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		fmt.Fprintf(os.Stderr, "[idle-job] failed to start %q: %v\n", r.command, err)
		r.lastExitAt = time.Now()
		return
	}
	done := make(chan struct{})
	r.cmd = cmd
	r.doneCh = done
	pid := cmd.Process.Pid
	fmt.Printf("[idle-job] started background command (pid %d): %s\n", pid, r.command)
	go func() {
		_ = cmd.Wait()
		close(done)
		r.mu.Lock()
		r.lastExitAt = time.Now()
		wasPaused := r.pausedByPod
		r.mu.Unlock()
		if !wasPaused {
			fmt.Printf("[idle-job] background command (pid %d) exited\n", pid)
		}
	}()
}

// StopForRental synchronously terminates the running idle job before a renter pod boots so 100% of GPU VRAM is free.
func (r *idleBackgroundRunner) StopForRental() {
	if r == nil {
		return
	}
	r.mu.Lock()
	r.pausedByPod = true
	cmd := r.cmd
	done := r.doneCh
	r.mu.Unlock()

	if cmd == nil || cmd.Process == nil || done == nil {
		return
	}
	select {
	case <-done:
		r.mu.Lock()
		if r.cmd == cmd {
			r.cmd = nil
			r.doneCh = nil
		}
		r.mu.Unlock()
		return
	default:
	}

	pid := cmd.Process.Pid
	fmt.Printf("[idle-job] pausing background command (pid %d) for incoming Compute session...\n", pid)
	_ = signalDetachedProcess(pid, false)
	select {
	case <-done:
	case <-time.After(4 * time.Second):
		_ = signalDetachedProcess(pid, true)
		killCommandProcessGroup(cmd)
		select {
		case <-done:
		case <-time.After(1500 * time.Millisecond):
		}
	}

	r.mu.Lock()
	if r.cmd == cmd {
		r.cmd = nil
		r.doneCh = nil
	}
	r.mu.Unlock()
}

// ─── Host Pro Flag Helpers (Spot, Chunking, Auto-Price, Expiry, Webhooks) ────

func parseGPUChunksCSV(raw string) ([]int, error) {
	var out []int
	seen := map[int]bool{}
	for part := range strings.SplitSeq(raw, ",") {
		s := strings.TrimSpace(part)
		if s == "" {
			continue
		}
		n, err := strconv.Atoi(s)
		if err != nil || n < 1 || n > 32 {
			return nil, fmt.Errorf("invalid --gpu-chunks value %q (expected comma-separated integers 1-32, e.g. 1,2,4,8)", raw)
		}
		if !seen[n] {
			seen[n] = true
			out = append(out, n)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("--gpu-chunks cannot be empty")
	}
	return out, nil
}

// parseFlexibleFutureTime accepts RFC3339 timestamps OR relative offsets like "+2h", "+30m", "+7d", "in 2h".
func parseFlexibleFutureTime(raw string, now time.Time) (time.Time, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return time.Time{}, fmt.Errorf("empty timestamp")
	}
	sLower := strings.ToLower(strings.TrimPrefix(s, "in "))
	if strings.HasPrefix(sLower, "+") || regexp.MustCompile(`^\d+(\.\d+)?[smhd]$`).MatchString(sLower) {
		trimmed := strings.TrimPrefix(sLower, "+")
		if strings.HasSuffix(trimmed, "d") {
			days, err := strconv.ParseFloat(strings.TrimSuffix(trimmed, "d"), 64)
			if err != nil || days <= 0 {
				return time.Time{}, fmt.Errorf("invalid relative days %q", raw)
			}
			return now.Add(time.Duration(days * float64(24*time.Hour))).UTC(), nil
		}
		dur, err := time.ParseDuration(trimmed)
		if err != nil || dur <= 0 {
			return time.Time{}, fmt.Errorf("invalid relative duration %q (use +30m, +2h, +7d, or RFC3339)", raw)
		}
		return now.Add(dur).UTC(), nil
	}
	for _, layout := range []string{time.RFC3339, "2006-01-02T15:04", "2006-01-02 15:04", "2006-01-02"} {
		if t, err := time.Parse(layout, s); err == nil {
			return t.UTC(), nil
		}
	}
	return time.Time{}, fmt.Errorf("invalid timestamp %q (use RFC3339 like 2027-01-03T02:00:00Z or relative like +2h / +7d)", raw)
}

func resolveAutoMarketHourlyPrice(baseURL, gpuModel string, gpuCount int) (float64, error) {
	qs := url.Values{}
	if strings.TrimSpace(gpuModel) != "" {
		qs.Set("gpu", strings.TrimSpace(gpuModel))
	}
	res, err := fetchJSON("GET", baseURL+"/api/compute/market-stats?"+qs.Encode(), "", nil)
	if err != nil {
		return 0, err
	}
	raw, _ := json.Marshal(res)
	var out struct {
		GPUs []struct {
			GPUModel             string   `json:"gpuModel"`
			PricePerGpuMedianUsd *float64 `json:"pricePerGpuMedianUsd"`
		} `json:"gpus"`
	}
	_ = json.Unmarshal(raw, &out)
	mult := max(1, gpuCount)
	for _, g := range out.GPUs {
		if g.PricePerGpuMedianUsd != nil && *g.PricePerGpuMedianUsd > 0 {
			return math.Round((*g.PricePerGpuMedianUsd*float64(mult))*100) / 100, nil
		}
	}
	// Sensible fallback ($0.35/GPU/hr) when this GPU model has no peer listings yet.
	return math.Round((0.35*float64(mult))*100) / 100, nil
}

func parseAllowedRentersCSV(raw string) ([]string, error) {
	var out []string
	seen := map[string]bool{}
	for part := range strings.SplitSeq(raw, ",") {
		s := strings.ToLower(strings.TrimSpace(strings.TrimLeft(strings.TrimSpace(part), "@")))
		if s == "" {
			continue
		}
		if len(s) > 128 || strings.ContainsAny(s, " \t\r\n") {
			return nil, fmt.Errorf("invalid renter handle %q in --allow-renters", part)
		}
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("--allow-renters cannot be empty (use --allow-renters all to make public)")
	}
	if len(out) > 100 {
		return nil, fmt.Errorf("--allow-renters supports at most 100 usernames")
	}
	return out, nil
}

func applyHostProMachineFields(args cliArgs, payload map[string]any, allowClear bool) error {
	if ar := strings.TrimSpace(opt(args, "allow-renters")); ar != "" {
		if strings.EqualFold(ar, "all") || strings.EqualFold(ar, "public") || strings.EqualFold(ar, "none") || strings.EqualFold(ar, "clear") {
			if allowClear {
				payload["allowedRenters"] = []string{}
			}
		} else {
			renters, err := parseAllowedRentersCSV(ar)
			if err != nil {
				return cliError{"invalid_argument", err.Error(), nil, nil}
			}
			payload["allowedRenters"] = renters
		}
	}
	if sp := strings.TrimSpace(opt(args, "spot-price")); sp != "" {
		if allowClear && (strings.EqualFold(sp, "none") || strings.EqualFold(sp, "off") || strings.EqualFold(sp, "clear") || sp == "0") {
			payload["spotPricePerHourUsd"] = nil
		} else {
			v, err := strconv.ParseFloat(sp, 64)
			if err != nil || v < 0 {
				return cliError{"invalid_argument", fmt.Sprintf("invalid --spot-price %q", sp), nil, nil}
			}
			if v == 0 {
				payload["spotPricePerHourUsd"] = nil
			} else {
				payload["spotPricePerHourUsd"] = v
			}
		}
	}
	if mg := strings.TrimSpace(opt(args, "min-gpus")); mg != "" {
		n, err := strconv.Atoi(mg)
		if err != nil || n < 1 || n > 32 {
			return cliError{"invalid_argument", fmt.Sprintf("invalid --min-gpus %q (must be 1-32)", mg), nil, nil}
		}
		payload["minGpuCount"] = n
	}
	if gc := strings.TrimSpace(opt(args, "gpu-chunks")); gc != "" {
		if allowClear && (strings.EqualFold(gc, "none") || strings.EqualFold(gc, "all") || strings.EqualFold(gc, "clear")) {
			payload["allowedGpuCounts"] = []int{}
		} else {
			chunks, err := parseGPUChunksCSV(gc)
			if err != nil {
				return cliError{"invalid_argument", err.Error(), nil, nil}
			}
			payload["allowedGpuCounts"] = chunks
		}
	}
	if au := strings.TrimSpace(opt(args, "available-until")); au != "" {
		if allowClear && (strings.EqualFold(au, "none") || strings.EqualFold(au, "clear")) {
			payload["availableUntil"] = nil
		} else {
			t, err := parseFlexibleFutureTime(au, time.Now())
			if err != nil {
				return cliError{"invalid_argument", err.Error(), nil, nil}
			}
			payload["availableUntil"] = t.Format(time.RFC3339)
		}
	}
	if wh := strings.TrimSpace(opt(args, "alert-webhook")); wh != "" {
		if allowClear && (strings.EqualFold(wh, "none") || strings.EqualFold(wh, "clear")) {
			payload["alertWebhookUrl"] = nil
		} else {
			if !strings.HasPrefix(wh, "https://") {
				return cliError{"invalid_argument", "--alert-webhook must start with https://", nil, nil}
			}
			payload["alertWebhookUrl"] = wh
		}
	}
	return nil
}

func truncateHostLabel(s string, maxLen int) string {
	if len(s) <= maxLen {
		return s
	}
	if maxLen <= 3 {
		return s[:maxLen]
	}
	return s[:maxLen-1] + "…"
}

// ─── `lmx compute market-stats`: Live GPU Supply/Demand & Pricing Quantiles ──

func handleComputeMarketStats(args cliArgs) error {
	qs := url.Values{}
	if g := strings.TrimSpace(opt(args, "gpu")); g != "" {
		qs.Set("gpu", g)
	}
	if acc := strings.TrimSpace(opt(args, "accelerator")); acc != "" {
		qs.Set("accelerator", acc)
	}
	if hasFlag(args, "verified") {
		qs.Set("verified", "true")
	}
	endpoint := apiURL(args) + "/api/compute/market-stats"
	if enc := qs.Encode(); enc != "" {
		endpoint += "?" + enc
	}
	maybePrintComputeExplainOrCurl(args, "GET", endpoint, nil)
	parsed, err := fetchJSON("GET", endpoint, "", nil)
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	raw, _ := json.Marshal(parsed)
	var out struct {
		GPUs []struct {
			GPUModel                 string   `json:"gpuModel"`
			AcceleratorType          string   `json:"acceleratorType"`
			VRAMPerGpuGb             int      `json:"vramPerGpuGb"`
			OnlineGpus               int      `json:"onlineGpus"`
			RentedGpus               int      `json:"rentedGpus"`
			SpotRentedGpus           int      `json:"spotRentedGpus"`
			AvailableGpus            int      `json:"availableGpus"`
			UtilizationPct           float64  `json:"utilizationPct"`
			PricePerGpuP10Usd        *float64 `json:"pricePerGpuP10Usd"`
			PricePerGpuMedianUsd     *float64 `json:"pricePerGpuMedianUsd"`
			PricePerGpuP90Usd        *float64 `json:"pricePerGpuP90Usd"`
			SpotPricePerGpuMedianUsd *float64 `json:"spotPricePerGpuMedianUsd"`
			VerifiedTokSPerUsdMedian *float64 `json:"verifiedTokSPerUsdMedian"`
		} `json:"gpus"`
	}
	_ = json.Unmarshal(raw, &out)
	if len(out.GPUs) == 0 {
		fmt.Println("No Compute machines matched market-stats query.")
		return nil
	}
	fmtStrPtr := func(p *float64, prefix string) string {
		if p == nil {
			return "-"
		}
		return fmt.Sprintf("%s%.2f", prefix, *p)
	}
	fmt.Printf("%-28s  %-6s  %-6s  %-6s  %-7s  %-8s  %-8s  %-8s  %-8s  %-9s\n",
		"GPU MODEL", "VRAM", "ONLINE", "AVAIL", "USAGE%", "P10/HR", "MED/HR", "P90/HR", "SPOT/HR", "TOK/S/$")
	for _, g := range out.GPUs {
		tokUsd := "-"
		if g.VerifiedTokSPerUsdMedian != nil {
			tokUsd = fmt.Sprintf("%.1f", *g.VerifiedTokSPerUsdMedian)
		}
		fmt.Printf("%-28s  %-6s  %-6d  %-6d  %-6.1f%%  %-8s  %-8s  %-8s  %-8s  %-9s\n",
			truncateHostLabel(g.GPUModel, 28),
			fmt.Sprintf("%dG", g.VRAMPerGpuGb),
			g.OnlineGpus,
			g.AvailableGpus,
			g.UtilizationPct,
			fmtStrPtr(g.PricePerGpuP10Usd, "$"),
			fmtStrPtr(g.PricePerGpuMedianUsd, "$"),
			fmtStrPtr(g.PricePerGpuP90Usd, "$"),
			fmtStrPtr(g.SpotPricePerGpuMedianUsd, "$"),
			tokUsd,
		)
	}
	return nil
}

// ─── `lmx compute maint`: Scheduled Maintenance Windows ──────────────────────

func handleComputeMaint(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute maint needs your LocalMaxxing API key.")
	}
	action := strings.ToLower(strings.TrimSpace(positional(args, 2)))
	switch action {
	case "", "ls", "list":
		endpoint := apiURL(args) + "/api/compute/machines?mine=true"
		maybePrintComputeExplainOrCurl(args, "GET", endpoint, nil)
		parsed, err := fetchJSON("GET", endpoint, key, nil)
		if err != nil {
			return err
		}
		if hasFlag(args, "json") {
			printJSON(args, parsed)
			return nil
		}
		raw, _ := json.Marshal(parsed)
		var out struct {
			Machines []struct {
				ID          string `json:"id"`
				Title       string `json:"title"`
				Maintenance *struct {
					StartsAt string `json:"startsAt"`
					EndsAt   string `json:"endsAt"`
					Reason   string `json:"reason"`
					Active   bool   `json:"active"`
				} `json:"maintenance"`
			} `json:"machines"`
		}
		_ = json.Unmarshal(raw, &out)
		found := 0
		for _, m := range out.Machines {
			if m.Maintenance == nil {
				continue
			}
			found++
			state := "UPCOMING"
			if m.Maintenance.Active {
				state = "ACTIVE"
			}
			fmt.Printf("%s  %s  [%s]  %s -> %s  (%s)\n",
				m.ID, m.Title, state, m.Maintenance.StartsAt, m.Maintenance.EndsAt, firstNonEmpty(m.Maintenance.Reason, "maintenance"))
		}
		if found == 0 {
			fmt.Println("No scheduled maintenance windows on your Compute machines.")
		}
		return nil

	case "schedule", "set", "add":
		mid, err := resolveHostTargetMachineID(args, 3)
		if err != nil {
			return err
		}
		atRaw := firstNonEmpty(opt(args, "at"), opt(args, "starts-at"), "+1h")
		startsAt, err := parseFlexibleFutureTime(atRaw, time.Now())
		if err != nil {
			return cliError{"invalid_argument", err.Error(), nil, nil}
		}
		durHours := 2.0
		if dh := firstNonEmpty(opt(args, "duration-hours"), opt(args, "duration")); dh != "" {
			v, dErr := strconv.ParseFloat(dh, 64)
			if dErr != nil || v < 0.05 || v > 168 {
				return cliError{"invalid_argument", fmt.Sprintf("invalid --duration-hours %q (must be 0.05-168)", dh), nil, nil}
			}
			durHours = v
		}
		body := map[string]any{
			"startsAt":      startsAt.Format(time.RFC3339),
			"durationHours": durHours,
		}
		if r := strings.TrimSpace(opt(args, "reason")); r != "" {
			body["reason"] = r
		}
		endpoint := apiURL(args) + "/api/compute/machines/" + url.PathEscape(mid) + "/maintenance"
		maybePrintComputeExplainOrCurl(args, "POST", endpoint, body)
		parsed, err := fetchJSON("POST", endpoint, key, body)
		if err != nil {
			return err
		}
		if hasFlag(args, "json") {
			printJSON(args, parsed)
			return nil
		}
		raw, _ := json.Marshal(parsed)
		var out struct {
			NotifiedRenters int `json:"notifiedRenters"`
		}
		_ = json.Unmarshal(raw, &out)
		fmt.Printf("Scheduled maintenance on %s starting %s for %.2fh (notified %d active renter(s)).\n",
			mid, startsAt.Format(time.RFC3339), durHours, out.NotifiedRenters)
		return nil

	case "cancel", "rm", "clear", "delete":
		mid, err := resolveHostTargetMachineID(args, 3)
		if err != nil {
			return err
		}
		endpoint := apiURL(args) + "/api/compute/machines/" + url.PathEscape(mid) + "/maintenance"
		maybePrintComputeExplainOrCurl(args, "DELETE", endpoint, nil)
		parsed, err := fetchJSON("DELETE", endpoint, key, nil)
		if err != nil {
			return err
		}
		if hasFlag(args, "json") {
			printJSON(args, parsed)
			return nil
		}
		fmt.Printf("Cancelled scheduled maintenance on %s.\n", mid)
		return nil
	}
	return cliError{
		"unknown_subcommand",
		"Usage: lmx compute maint <ls|schedule|cancel> [machineId] [--at +2h] [--duration-hours 2] [--reason TEXT]",
		nil,
		nil,
	}
}

// ─── `lmx compute earnings`: Per-Machine Revenue, Daily Series & CSV Export ──

func handleComputeEarnings(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute earnings needs your LocalMaxxing API key.")
	}
	days := 30
	if d := strings.TrimSpace(opt(args, "days")); d != "" {
		n, err := strconv.Atoi(d)
		if err != nil || n < 1 || n > 365 {
			return cliError{"invalid_argument", fmt.Sprintf("invalid --days %q (must be 1-365)", d), nil, nil}
		}
		days = n
	}
	mid := strings.TrimSpace(firstNonEmpty(opt(args, "machine"), opt(args, "machine-id")))

	csvTarget := strings.TrimSpace(opt(args, "csv"))
	wantCSV := hasFlag(args, "csv") || csvTarget != ""
	if wantCSV {
		qs := url.Values{}
		qs.Set("format", "csv")
		qs.Set("days", strconv.Itoa(days))
		if mid != "" {
			qs.Set("machineId", mid)
		}
		endpoint := apiURL(args) + "/api/compute/host-stats?" + qs.Encode()
		maybePrintComputeExplainOrCurl(args, "GET", endpoint, nil)
		req, err := http.NewRequest("GET", endpoint, nil)
		if err != nil {
			return err
		}
		req.Header.Set("Authorization", "Bearer "+key)
		client := &http.Client{Timeout: 30 * time.Second}
		resp, err := client.Do(req)
		if err != nil {
			return err
		}
		defer resp.Body.Close()
		csvBytes, _ := io.ReadAll(resp.Body)
		if resp.StatusCode >= 400 {
			return fmt.Errorf("CSV export failed (HTTP %d): %s", resp.StatusCode, strings.TrimSpace(string(csvBytes)))
		}
		if csvTarget == "" || csvTarget == "-" || csvTarget == "true" {
			fmt.Print(string(csvBytes))
			return nil
		}
		if err := os.WriteFile(csvTarget, csvBytes, 0o600); err != nil {
			return err
		}
		fmt.Printf("Wrote %d bytes of host earnings CSV ledger to %s\n", len(csvBytes), csvTarget)
		return nil
	}

	endpoint := fmt.Sprintf("%s/api/compute/host-stats?days=%d", apiURL(args), days)
	maybePrintComputeExplainOrCurl(args, "GET", endpoint, nil)
	parsed, err := fetchJSON("GET", endpoint, key, nil)
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	raw, _ := json.Marshal(parsed)
	var out struct {
		Machines []struct {
			ID              string  `json:"id"`
			Title           string  `json:"title"`
			GPUModel        string  `json:"gpuModel"`
			GPUCount        int     `json:"gpuCount"`
			PricePerHourUsd float64 `json:"pricePerHourUsd"`
			SpotPriceUsd    *float64 `json:"spotPricePerHourUsd"`
			EarningsPeriod  struct {
				Days                    int     `json:"days"`
				Sessions                int     `json:"sessions"`
				GPUHours                float64 `json:"gpuHours"`
				GrossUsd                float64 `json:"grossUsd"`
				HostNetUsd              float64 `json:"hostNetUsd"`
				UtilizationPct          float64 `json:"utilizationPct"`
				CurrentRunRatePerDayUsd float64 `json:"currentRunRatePerDayUsd"`
			} `json:"earningsPeriod"`
		} `json:"machines"`
		DailySeries []struct {
			Date       string  `json:"date"`
			Sessions   int     `json:"sessions"`
			GPUHours   float64 `json:"gpuHours"`
			GrossUsd   float64 `json:"grossUsd"`
			HostNetUsd float64 `json:"hostNetUsd"`
		} `json:"dailySeries"`
		PayoutBalance struct {
			PayableNowUsd float64 `json:"payableNowUsd"`
			HeldUsd       float64 `json:"heldUsd"`
			PaidOutUsd    float64 `json:"paidOutUsd"`
		} `json:"payoutBalance"`
	}
	_ = json.Unmarshal(raw, &out)

	fmt.Printf("Compute Host Earnings (%dd window) — Payable now: $%.2f · In 14d hold: $%.2f · Paid out: $%.2f\n\n",
		days, out.PayoutBalance.PayableNowUsd, out.PayoutBalance.HeldUsd, out.PayoutBalance.PaidOutUsd)
	if len(out.Machines) > 0 {
		fmt.Printf("%-26s  %-22s  %-8s  %-9s  %-7s  %-10s  %-10s\n",
			"MACHINE ID", "TITLE", "SESSIONS", "GPU-HRS", "UTIL%", "NET USD", "RUN-RATE")
		for _, m := range out.Machines {
			if mid != "" && m.ID != mid {
				continue
			}
			fmt.Printf("%-26s  %-22s  %-8d  %-9.2f  %-6.1f%%  $%-9.2f  $%.2f/day\n",
				m.ID,
				truncateHostLabel(m.Title, 22),
				m.EarningsPeriod.Sessions,
				m.EarningsPeriod.GPUHours,
				m.EarningsPeriod.UtilizationPct,
				m.EarningsPeriod.HostNetUsd,
				m.EarningsPeriod.CurrentRunRatePerDayUsd,
			)
		}
	}
	if len(out.DailySeries) > 0 {
		fmt.Printf("\nDaily Net Revenue (%d active day(s)):\n", len(out.DailySeries))
		for _, d := range out.DailySeries {
			fmt.Printf("  %s:  $%.2f net ($%.2f gross · %.2f GPU-hrs · %d session(s))\n",
				d.Date, d.HostNetUsd, d.GrossUsd, d.GPUHours, d.Sessions)
		}
	}
	return nil
}

// ─── `lmx compute self-test`: Synthetic End-to-End Pod Test & Support Bundle ─

var redactBearerKeyRe = regexp.MustCompile(`bhk_[A-Za-z0-9_]{12,}`)

func writeSelfTestSupportBundle(dir, machineID string, report map[string]any, logs string) (string, error) {
	if dir == "" || dir == "true" {
		dir = os.TempDir()
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", err
	}
	ts := time.Now().UTC().Format("20060102T150405Z")
	safeID := firstNonEmpty(machineID, "local")
	outPath := filepath.Join(dir, fmt.Sprintf("lmx-selftest-%s-%s.tar.gz", safeID, ts))

	f, err := os.OpenFile(outPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return "", err
	}
	defer f.Close()

	gz := gzip.NewWriter(f)
	defer gz.Close()
	tw := tar.NewWriter(gz)
	defer tw.Close()

	addFile := func(name string, content []byte) error {
		redacted := redactBearerKeyRe.ReplaceAll(content, []byte("bhk_[REDACTED]"))
		hdr := &tar.Header{
			Name:    name,
			Mode:    0o600,
			Size:    int64(len(redacted)),
			ModTime: time.Now().UTC(),
		}
		if err := tw.WriteHeader(hdr); err != nil {
			return err
		}
		_, err := tw.Write(redacted)
		return err
	}

	repBytes, _ := json.MarshalIndent(report, "", "  ")
	if err := addFile("self-test-report.json", repBytes); err != nil {
		return "", err
	}
	if logs != "" {
		if err := addFile("container.log", []byte(logs)); err != nil {
			return "", err
		}
	}
	return outPath, nil
}

func handleComputeSelfTest(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute self-test needs your LocalMaxxing API key.")
	}
	t0 := time.Now()
	specs := detectLocalComputeSpecsFor(opt(args, "accelerator"))
	checks := runHostVerificationChecks(specs)

	mid, _ := resolveHostTargetMachineID(args, 2)
	if mid == "" {
		return cliError{
			"missing_machine",
			"No hosted ComputeMachine found to self-test. Start `lmx compute host` first (you can keep it `--drain` while running `lmx compute self-test <machineId>`).",
			nil,
			nil,
		}
	}

	pubKey, err := readDefaultSSHPubKey(opt(args, "ssh-key"))
	if err != nil {
		return err
	}
	base := apiURL(args)
	targetAccel := specs.AcceleratorType
	if mRes, mErr := fetchJSON("GET", base+"/api/compute/machines/"+url.PathEscape(mid), key, nil); mErr == nil {
		mRaw, _ := json.Marshal(mRes)
		var mOut struct {
			Machine struct {
				AcceleratorType string `json:"acceleratorType"`
			} `json:"machine"`
		}
		_ = json.Unmarshal(mRaw, &mOut)
		if mOut.Machine.AcceleratorType != "" {
			targetAccel = mOut.Machine.AcceleratorType
		}
	}
	if opt(args, "accelerator") == "" && targetAccel != "" && targetAccel != specs.AcceleratorType {
		specs = detectLocalComputeSpecsFor(targetAccel)
		checks = runHostVerificationChecks(specs)
	}

	launchBody := map[string]any{
		"machineId":    mid,
		"sshPublicKey": pubKey,
		"diskGb":       5,
		"selfTest":     true,
	}
	if img := strings.TrimSpace(opt(args, "image")); img != "" {
		launchBody["dockerImage"] = img
	} else if tpl := strings.TrimSpace(opt(args, "template")); tpl != "" {
		launchBody["templateId"] = tpl
	} else if targetAccel == "metal" {
		launchBody["dockerImage"] = "ghcr.io/cirruslabs/macos-tahoe-base:latest"
	} else {
		launchBody["dockerImage"] = "ubuntu:24.04"
	}

	report := map[string]any{
		"machineId":   mid,
		"startedAt":   t0.UTC().Format(time.RFC3339),
		"localChecks": checks,
	}
	var podLogs string
	finalize := func(passed bool, summary string, cause error) error {
		durMs := int(time.Since(t0).Milliseconds())
		report["passed"] = passed
		report["durationMs"] = durMs
		report["summary"] = summary
		_, _ = fetchJSON("POST", base+"/api/compute/machines/"+url.PathEscape(mid)+"/self-test", key, map[string]any{
			"passed":     passed,
			"durationMs": durMs,
			"summary":    summary,
		})
		wantBundle := hasFlag(args, "bundle") || opt(args, "bundle") != "" || (!passed && !hasFlag(args, "no-bundle"))
		if wantBundle {
			if bundlePath, bErr := writeSelfTestSupportBundle(opt(args, "bundle"), mid, report, podLogs); bErr == nil {
				report["supportBundle"] = bundlePath
				if !hasFlag(args, "json") {
					fmt.Fprintf(os.Stderr, "[self-test] wrote redacted diagnostic bundle: %s\n", bundlePath)
				}
			}
		}
		if hasFlag(args, "json") {
			printJSON(args, report)
			if !passed && cause != nil {
				return cause
			}
			return nil
		}
		if passed {
			fmt.Printf("Self-test PASSED on %s in %.1fs (%s)\n", mid, float64(durMs)/1000.0, summary)
			return nil
		}
		if cause != nil {
			return cause
		}
		return cliError{"self_test_failed", summary, nil, report}
	}

	if !hasFlag(args, "json") {
		fmt.Fprintf(os.Stderr, "[self-test] launching $0 synthetic pod on %s...\n", mid)
	}
	launched, err := fetchJSON("POST", base+"/api/compute/sessions", key, launchBody)
	if err != nil {
		return finalize(false, "synthetic session launch failed: "+err.Error(), err)
	}
	lRaw, _ := json.Marshal(launched)
	var lOut struct {
		Session struct {
			ID string `json:"id"`
		} `json:"session"`
	}
	_ = json.Unmarshal(lRaw, &lOut)
	sid := lOut.Session.ID
	report["sessionId"] = sid

	stopped := false
	stopSelfTestPod := func() {
		if stopped || sid == "" {
			return
		}
		stopped = true
		_, _ = fetchJSON("POST", base+"/api/compute/sessions/"+url.PathEscape(sid)+"/stop", key, map[string]any{"discardVolumeChanges": true})
	}
	defer stopSelfTestPod()

	// Wait for RUNNING status via control-plane API (does not require local ssh binary since we probe via HTTPS /exec!).
	deadline := time.Now().Add(180 * time.Second)
	statusURL := base + "/api/compute/sessions/" + url.PathEscape(sid)
	isRunning := false
	for time.Now().Before(deadline) {
		stRes, sErr := fetchJSON("GET", statusURL, key, nil)
		if sErr == nil {
			sRaw, _ := json.Marshal(stRes)
			var sOut struct {
				Session struct {
					Status        string `json:"status"`
					FailureReason string `json:"failureReason"`
					LastLogs      string `json:"lastLogs"`
				} `json:"session"`
			}
			_ = json.Unmarshal(sRaw, &sOut)
			if sOut.Session.LastLogs != "" {
				podLogs = sOut.Session.LastLogs
			}
			switch sOut.Session.Status {
			case "RUNNING":
				isRunning = true
			case "FAILED", "STOPPED":
				return finalize(false, fmt.Sprintf("synthetic pod %s (%s)", sOut.Session.Status, sOut.Session.FailureReason), nil)
			}
			if isRunning {
				break
			}
		}
		time.Sleep(1500 * time.Millisecond)
	}
	if !isRunning {
		return finalize(false, "timed out waiting for synthetic self-test pod to reach RUNNING", nil)
	}

	probeCmd := "echo SELF_TEST_EXEC_OK && echo probe_data > /workspace/.selftest && sync && rm -f /workspace/.selftest && df -Pk /workspace | tail -n 1"
	switch targetAccel {
	case "cuda":
		probeCmd += " && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
	case "tenstorrent":
		probeCmd += " && test -d /dev/tenstorrent && ls /dev/tenstorrent"
	case "rocm":
		probeCmd += " && test -e /dev/kfd"
	}
	execRes, exErr := fetchJSON("POST", base+"/api/compute/sessions/"+url.PathEscape(sid)+"/exec", key, map[string]any{
		"command":        []string{"sh", "-c", probeCmd},
		"timeoutSeconds": 20,
	})
	if exErr != nil {
		return finalize(false, "relay control-plane /exec probe failed: "+exErr.Error(), exErr)
	}
	var eOut computetunnel.ExecResponse
	eRaw, _ := json.Marshal(execRes)
	_ = json.Unmarshal(eRaw, &eOut)
	report["probe"] = eOut
	if eOut.ExitCode != 0 || !strings.Contains(eOut.Stdout, "SELF_TEST_EXEC_OK") {
		var msgBuf bytes.Buffer
		fmt.Fprintf(&msgBuf, "container probe exited %d: %s", eOut.ExitCode, strings.TrimSpace(firstNonEmpty(eOut.Stderr, eOut.Stdout)))
		return finalize(false, msgBuf.String(), nil)
	}

	stopSelfTestPod()
	stopWaitDeadline := time.Now().Add(12 * time.Second)
	for time.Now().Before(stopWaitDeadline) {
		stRes, sErr := fetchJSON("GET", statusURL, key, nil)
		if sErr == nil {
			sRaw, _ := json.Marshal(stRes)
			var sOut struct {
				Session struct {
					Status string `json:"status"`
				} `json:"session"`
			}
			_ = json.Unmarshal(sRaw, &sOut)
			if sOut.Session.Status == "STOPPED" || sOut.Session.Status == "FAILED" {
				break
			}
		}
		time.Sleep(500 * time.Millisecond)
	}
	return finalize(true, "relay tunnel, container rootfs, /workspace quota fsync, and accelerator passthrough verified", nil)
}
