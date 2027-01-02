package main

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

// mailLimits are an agent mail account's limits; SendsPerMonth 0 means no monthly cap.
type mailLimits struct {
	MaxAgents     int `json:"maxAgents"`
	SendsPerDay   int `json:"sendsPerDay"`
	SendsPerMonth int `json:"sendsPerMonth"`
}

// mailToken is the site's answer to POST /api/mail/token.
type mailToken struct {
	Domain         string     `json:"domain"`
	API            string     `json:"api"`
	Account        string     `json:"account"`
	Token          string     `json:"token"`
	Limits         mailLimits `json:"limits"`
	NoticesAddress string     `json:"noticesAddress,omitempty"`
}

// mailAccount is the site's answer to GET /api/mail/account.
type mailAccount struct {
	Domain  string     `json:"domain"`
	Account string     `json:"account"`
	Limits  mailLimits `json:"limits"`
	// Locked: an operator set the limits; they do not follow the plan.
	Locked bool `json:"locked"`
	Usage  struct {
		SentLast24h   int `json:"sentLast24h"`
		SentThisMonth int `json:"sentThisMonth"`
	} `json:"usage"`
	Agents []struct {
		Name      string `json:"name"`
		Address   string `json:"address"`
		CreatedAt string `json:"createdAt"`
	} `json:"agents"`
	Suspended       bool   `json:"suspended"`
	SuspendedReason string `json:"suspendedReason"`
	NoticesAddress  string `json:"noticesAddress,omitempty"`
}

var (
	mmxReleaseAPIBase     = "https://api.github.com"
	mmxReleaseDownloadURL = "https://github.com"
	mmxReleaseRepo        = "LottoLottoLotto/mailmaxxing"
)

// handleMail sets up agent mail (mailmaxxing) on LocalMaxxing: `token` issues an mmx account token,
// `account` shows the account's limits, usage and agents. Mail itself goes through the mmx client.
func handleMail(sub string, args cliArgs) error {
	switch sub {
	case "token":
		return handleMailToken(args)
	case "account":
		return handleMailAccount(args)
	case "revoke":
		return handleMailRevoke(args)
	case "setup":
		return handleMailSetup(args)
	}
	return cliError{"unknown_subcommand", "Unknown mail subcommand: " + sub, []string{"Use lmx mail setup, lmx mail token, lmx mail account, or lmx mail revoke."}, map[string]any{"subcommand": sub}}
}

func describeMailLimits(l mailLimits) string {
	month := fmt.Sprintf("%d per month", l.SendsPerMonth)
	if l.SendsPerMonth == 0 {
		month = "no monthly cap"
	}
	return fmt.Sprintf("%d agent(s), %d sends per 24 hours, %s", l.MaxAgents, l.SendsPerDay, month)
}

func handleMailToken(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx mail token creates an agent mail token for your account and needs your API key.")
	}
	parsed, err := fetchJSON("POST", apiURL(args)+"/api/mail/token", key, nil)
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	raw, _ := json.Marshal(parsed)
	var issued mailToken
	if err := json.Unmarshal(raw, &issued); err != nil || issued.Token == "" || issued.Domain == "" {
		return fmt.Errorf("unexpected answer from %s/api/mail/token", apiURL(args))
	}
	fmt.Printf("Mail token for %s (account %s). It is shown once; LocalMaxxing does not keep it:\n\n  %s\n\n", issued.Domain, issued.Account, issued.Token)
	fmt.Printf("Limits: %s\n\n", describeMailLimits(issued.Limits))
	fmt.Println("Next, with mmx (or run `lmx mail setup <name>` to install & configure automatically):")
	fmt.Printf("  mmx login %s --token %s\n", issued.Domain, issued.Token)
	fmt.Printf("  mmx init NAME@%s\n", issued.Domain)
	return nil
}

func handleMailAccount(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx mail account shows your agent mail limits and usage and needs your API key.")
	}
	parsed, err := fetchJSON("GET", apiURL(args)+"/api/mail/account", key, nil)
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	raw, _ := json.Marshal(parsed)
	var account mailAccount
	if err := json.Unmarshal(raw, &account); err != nil || account.Account == "" {
		return fmt.Errorf("unexpected answer from %s/api/mail/account", apiURL(args))
	}
	fmt.Printf("Mail account %s on %s\n", account.Account, account.Domain)
	if account.Suspended {
		fmt.Printf("SUSPENDED: %s\n", firstNonEmpty(account.SuspendedReason, "no reason given"))
	}
	fmt.Printf("Limits: %s\n", describeMailLimits(account.Limits))
	if account.Locked {
		fmt.Println("(set by an operator; they do not follow your plan)")
	}
	fmt.Printf("Sent: %d in the last 24 hours, %d this month\n", account.Usage.SentLast24h, account.Usage.SentThisMonth)
	if len(account.Agents) == 0 {
		fmt.Printf("No agents yet: lmx mail setup NAME\n")
		return nil
	}
	addresses := make([]string, len(account.Agents))
	for i, agent := range account.Agents {
		addresses[i] = agent.Address
	}
	fmt.Printf("Agents: %s\n", strings.Join(addresses, ", "))
	return nil
}

func handleMailRevoke(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx mail revoke revokes all agent mail tokens for your account and needs your API key.")
	}
	parsed, err := fetchJSON("DELETE", apiURL(args)+"/api/mail/tokens", key, nil)
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	revoked := int(numberField(asObject(parsed), "revoked"))
	fmt.Printf("Revoked %d mail token(s). Existing agents and mail are unchanged; run `lmx mail token` to issue a new token.\n", revoked)
	return nil
}

func locateMMXBinary(args cliArgs) (string, bool) {
	if explicit := firstNonEmpty(opt(args, "mmx-bin"), os.Getenv("LMX_MMX_BIN")); explicit != "" {
		p := expandHome(explicit)
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p, true
		}
	}
	if p, err := exec.LookPath("mmx"); err == nil {
		return p, true
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		ext := ""
		if runtime.GOOS == "windows" {
			ext = ".exe"
		}
		for _, cand := range []string{
			filepath.Join(home, ".local", "bin", "mmx"+ext),
			filepath.Join(home, "go", "bin", "mmx"+ext),
		} {
			if st, err := os.Stat(cand); err == nil && !st.IsDir() {
				return cand, true
			}
		}
	}
	return "", false
}

func autoInstallMMXBinary() (string, string, error) {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return "", "", errors.New("cannot resolve user home directory for ~/.local/bin/mmx")
	}
	ext := ""
	if runtime.GOOS == "windows" {
		ext = ".exe"
	}
	dest := filepath.Join(home, ".local", "bin", "mmx"+ext)

	hc := &http.Client{Timeout: 60 * time.Second}
	latestURL := fmt.Sprintf("%s/repos/%s/releases/latest", strings.TrimRight(mmxReleaseAPIBase, "/"), mmxReleaseRepo)
	req, err := http.NewRequest(http.MethodGet, latestURL, nil)
	if err != nil {
		return "", "", err
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("User-Agent", "lmx-mail-setup")
	resp, err := hc.Do(req)
	if err != nil {
		return "", "", fmt.Errorf("fetch mailmaxxing latest release: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", "", fmt.Errorf("GitHub releases API returned HTTP %d", resp.StatusCode)
	}
	var rel struct {
		TagName string `json:"tag_name"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&rel); err != nil || strings.TrimSpace(rel.TagName) == "" {
		return "", "", errors.New("unable to decode latest mailmaxxing release tag")
	}
	tag := strings.TrimSpace(rel.TagName)

	var assetName string
	switch runtime.GOOS + "/" + runtime.GOARCH {
	case "linux/amd64", "linux/arm64", "darwin/amd64", "darwin/arm64":
		assetName = fmt.Sprintf("mailmaxxing_%s_%s_%s.tar.gz", tag, runtime.GOOS, runtime.GOARCH)
	case "windows/amd64", "windows/arm64":
		assetName = fmt.Sprintf("mailmaxxing_%s_%s_%s.zip", tag, runtime.GOOS, runtime.GOARCH)
	default:
		return "", "", fmt.Errorf("no prebuilt mmx release for %s/%s", runtime.GOOS, runtime.GOARCH)
	}

	dlBase := fmt.Sprintf("%s/%s/releases/download/%s", strings.TrimRight(mmxReleaseDownloadURL, "/"), mmxReleaseRepo, tag)
	fetchBytes := func(u string, limit int64) ([]byte, error) {
		r, err := http.NewRequest(http.MethodGet, u, nil)
		if err != nil {
			return nil, err
		}
		r.Header.Set("User-Agent", "lmx-mail-setup")
		res, err := hc.Do(r)
		if err != nil {
			return nil, err
		}
		defer res.Body.Close()
		if res.StatusCode != http.StatusOK {
			return nil, fmt.Errorf("HTTP %d from %s", res.StatusCode, u)
		}
		b, err := io.ReadAll(io.LimitReader(res.Body, limit+1))
		if err != nil {
			return nil, err
		}
		if int64(len(b)) > limit {
			return nil, fmt.Errorf("download from %s exceeded %d bytes", u, limit)
		}
		return b, nil
	}

	checksums, err := fetchBytes(dlBase+"/SHA256SUMS", 1<<20)
	if err != nil {
		return "", "", fmt.Errorf("download SHA256SUMS: %w", err)
	}
	archive, err := fetchBytes(dlBase+"/"+assetName, 128<<20)
	if err != nil {
		return "", "", fmt.Errorf("download %s: %w", assetName, err)
	}

	var wantHash string
	for _, line := range strings.Split(string(checksums), "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 2 && filepath.Base(strings.TrimPrefix(fields[1], "*")) == assetName {
			wantHash = strings.ToLower(fields[0])
			break
		}
	}
	if len(wantHash) != 64 {
		return "", "", fmt.Errorf("SHA256SUMS missing entry for %s", assetName)
	}
	sum := sha256.Sum256(archive)
	if gotHash := hex.EncodeToString(sum[:]); gotHash != wantHash {
		return "", "", fmt.Errorf("SHA-256 mismatch for %s: got %s, want %s", assetName, gotHash, wantHash)
	}

	binData, err := extractMMXFromArchive(assetName, archive, "mmx"+ext)
	if err != nil {
		return "", "", err
	}
	if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
		return "", "", err
	}
	tmp, err := os.CreateTemp(filepath.Dir(dest), ".mmx-install-*")
	if err != nil {
		return "", "", err
	}
	tmpPath := tmp.Name()
	if _, err := tmp.Write(binData); err != nil {
		tmp.Close()
		os.Remove(tmpPath)
		return "", "", err
	}
	if err := tmp.Chmod(0o755); err != nil {
		tmp.Close()
		os.Remove(tmpPath)
		return "", "", err
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmpPath)
		return "", "", err
	}
	if err := os.Rename(tmpPath, dest); err != nil {
		os.Remove(tmpPath)
		return "", "", err
	}
	return dest, tag, nil
}

func extractMMXFromArchive(assetName string, archive []byte, targetBase string) ([]byte, error) {
	if strings.HasSuffix(assetName, ".zip") {
		zr, err := zip.NewReader(bytes.NewReader(archive), int64(len(archive)))
		if err != nil {
			return nil, err
		}
		for _, f := range zr.File {
			if !f.FileInfo().IsDir() && filepath.Base(f.Name) == targetBase {
				rc, err := f.Open()
				if err != nil {
					return nil, err
				}
				defer rc.Close()
				return io.ReadAll(io.LimitReader(rc, 128<<20))
			}
		}
		return nil, fmt.Errorf("%s not found in %s", targetBase, assetName)
	}
	gz, err := gzip.NewReader(bytes.NewReader(archive))
	if err != nil {
		return nil, err
	}
	defer gz.Close()
	tr := tar.NewReader(gz)
	for {
		hdr, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, err
		}
		if hdr.Typeflag == tar.TypeReg && filepath.Base(hdr.Name) == targetBase {
			return io.ReadAll(io.LimitReader(tr, 128<<20))
		}
	}
	return nil, fmt.Errorf("%s not found in %s", targetBase, assetName)
}

func pickSetupReceptionist(models []string) string {
	for _, m := range models {
		if strings.Contains(strings.ToLower(m), "receptionist") {
			return m
		}
	}
	for _, m := range models {
		lower := strings.ToLower(m)
		for _, hint := range []string{"4b", "3b", "7b", "8b", "12b", "mini", "nano", "flash"} {
			if strings.Contains(lower, hint) {
				return m
			}
		}
	}
	if len(models) > 0 {
		return models[0]
	}
	return ""
}

type emxMailWiringResult struct {
	Configured   bool   `json:"configured"`
	GatewayURL   string `json:"gatewayUrl,omitempty"`
	Receptionist string `json:"receptionist,omitempty"`
	Answer       string `json:"answer,omitempty"`
	ScopedKeys   bool   `json:"scopedKeys,omitempty"`
}

// wireEMXForMail auto-discovers models on local emx (when emx is installed & running or flags
// are explicitly passed), mints least-privilege scoped keys in ~/.config/emx/mail.env when
// emx auth is active, and enables `emx mail set --enable`.
func wireEMXForMail(args cliArgs, address string) (emxMailWiringResult, error) {
	if hasFlag(args, "no-emx") {
		return emxMailWiringResult{}, nil
	}
	explicitRec := strings.TrimSpace(opt(args, "receptionist"))
	explicitAns := strings.TrimSpace(opt(args, "answer"))
	wantEMX := hasFlag(args, "emx") || explicitRec != "" || explicitAns != ""

	if _, err := emxBin(args); err != nil {
		if wantEMX {
			return emxMailWiringResult{}, err
		}
		return emxMailWiringResult{}, nil
	}

	gwBase := strings.TrimRight(gatewayURL(args), "/")
	hc := &http.Client{Timeout: 2 * time.Second}
	req, err := http.NewRequest(http.MethodGet, gwBase+"/v1/models", nil)
	if err != nil {
		return emxMailWiringResult{}, nil
	}
	emxKey := firstNonEmpty(os.Getenv("EMX_API_KEY"), readEMXMasterKeyFile())
	if emxKey != "" {
		req.Header.Set("Authorization", "Bearer "+emxKey)
	}
	resp, err := hc.Do(req)
	var discovered []string
	gwLive := false
	if err == nil {
		defer resp.Body.Close()
		if resp.StatusCode == http.StatusOK {
			gwLive = true
			var body struct {
				Data []struct {
					ID string `json:"id"`
				} `json:"data"`
			}
			if json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&body) == nil {
				for _, item := range body.Data {
					if strings.TrimSpace(item.ID) != "" {
						discovered = append(discovered, strings.TrimSpace(item.ID))
					}
				}
			}
		}
	}
	if !gwLive && !wantEMX {
		return emxMailWiringResult{}, nil
	}

	recModel := explicitRec
	if recModel == "" {
		recModel = pickSetupReceptionist(discovered)
	}
	ansModel := explicitAns
	if ansModel == "" {
		if len(discovered) > 0 {
			ansModel = discovered[len(discovered)-1]
			for _, m := range discovered {
				if m != recModel && !strings.Contains(strings.ToLower(m), "receptionist") {
					ansModel = m
					break
				}
			}
		} else {
			ansModel = recModel
		}
	}
	if recModel == "" && ansModel == "" {
		if wantEMX {
			return emxMailWiringResult{}, errors.New("no models found on local emx; load a model first or pass --receptionist MODEL --answer MODEL")
		}
		return emxMailWiringResult{}, nil
	}
	if recModel == "" {
		recModel = ansModel
	}
	if ansModel == "" {
		ansModel = recModel
	}

	// Mint or rotate least-privilege model-scoped keys when emx auth is active.
	scopedKeys := false
	if emxKey != "" {
		recKey := mintOrRotateEMXKey(args, "amail-receptionist", recModel)
		ansKey := mintOrRotateEMXKey(args, "amail-answer", ansModel)
		if recKey != "" && ansKey != "" {
			if err := writeEMXMailEnv(recKey, ansKey); err == nil {
				scopedKeys = true
			}
		}
	}

	setArgs := []string{
		"mail", "set",
		"--receptionist", recModel,
		"--answer", ansModel,
		"--disable-thinking", "true",
		"--enable",
	}
	if address != "" {
		setArgs = append(setArgs, "--agent", address)
	}
	if defRoute := strings.TrimSpace(opt(args, "default-route")); defRoute != "" {
		setArgs = append(setArgs, "--default-route", defRoute)
	}
	if _, err := runEMX(args, setArgs...); err != nil {
		if wantEMX {
			return emxMailWiringResult{}, err
		}
		return emxMailWiringResult{}, nil
	}
	return emxMailWiringResult{
		Configured:   true,
		GatewayURL:   gwBase + "/v1",
		Receptionist: recModel,
		Answer:       ansModel,
		ScopedKeys:   scopedKeys,
	}, nil
}

func readEMXMasterKeyFile() string {
	cfgPath := emxConfigPath()
	if cfgPath == "" {
		return ""
	}
	raw, err := os.ReadFile(filepath.Join(filepath.Dir(cfgPath), "master.key"))
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(raw))
}

func mintOrRotateEMXKey(args cliArgs, keyName, model string) string {
	extractKey := func(raw []byte) string {
		var parsed struct {
			Key string `json:"key"`
		}
		if json.Unmarshal(raw, &parsed) == nil {
			return strings.TrimSpace(parsed.Key)
		}
		return ""
	}
	if out, err := runEMX(args, "key", "add", keyName, "--role", "user", "--models", model); err == nil {
		if k := extractKey(out); k != "" {
			return k
		}
	}
	_, _ = runEMX(args, "key", "set", keyName, "--models", model)
	if out, err := runEMX(args, "key", "rotate", keyName); err == nil {
		if k := extractKey(out); k != "" {
			return k
		}
	}
	return ""
}

func writeEMXMailEnv(recKey, ansKey string) error {
	cfgPath := emxConfigPath()
	if cfgPath == "" {
		return errors.New("cannot resolve emx config directory")
	}
	dir := filepath.Dir(cfgPath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	content := fmt.Sprintf("EMX_MAIL_RECEPTIONIST_KEY=%s\nEMX_MAIL_ANSWER_KEY=%s\n", recKey, ansKey)
	dest := filepath.Join(dir, "mail.env")
	tmp := dest + ".tmp"
	if err := os.WriteFile(tmp, []byte(content), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, dest)
}

// handleMailSetup issues a mail token, auto-installs `mmx` if missing (unless --no-install),
// runs `mmx login` + `mmx init <name>@<domain>`, subscribes to official `notices@<domain>`
// platform alerts, and optionally wires local `emx` Receptionist/Inbox supervision + agent harnesses.
func handleMailSetup(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx mail setup provisions your agent mail token and configures mmx; it needs your API key.")
	}
	agentName := firstNonEmpty(opt(args, "name"), opt(args, "agent"))
	if agentName == "" && len(args.positional) > 2 {
		agentName = strings.TrimSpace(args.positional[2])
	}
	parsed, err := fetchJSON("POST", apiURL(args)+"/api/mail/token", key, nil)
	if err != nil {
		return err
	}
	raw, _ := json.Marshal(parsed)
	var issued mailToken
	if err := json.Unmarshal(raw, &issued); err != nil || issued.Token == "" || issued.Domain == "" {
		return fmt.Errorf("unexpected answer from %s/api/mail/token", apiURL(args))
	}

	mmxPath, found := locateMMXBinary(args)
	autoInstalledVer := ""
	if !found && !hasFlag(args, "no-install") {
		if installedPath, ver, instErr := autoInstallMMXBinary(); instErr == nil {
			mmxPath = installedPath
			found = true
			autoInstalledVer = ver
		}
	}

	if !found {
		if hasFlag(args, "json") {
			printJSON(args, map[string]any{
				"domain":       issued.Domain,
				"account":      issued.Account,
				"token":        issued.Token,
				"limits":       issued.Limits,
				"mmxInstalled": false,
			})
			return nil
		}
		fmt.Printf("Issued mail token for %s (account %s), but `mmx` was not found on PATH.\n\n", issued.Domain, issued.Account)
		fmt.Println("Install mmx and run:")
		fmt.Println("  go install github.com/LottoLottoLotto/mailmaxxing/cmd/mmx@latest")
		fmt.Printf("  mmx login %s --token %s\n", issued.Domain, issued.Token)
		if agentName != "" {
			fmt.Printf("  mmx init %s@%s\n", agentName, issued.Domain)
		} else {
			fmt.Printf("  mmx init NAME@%s\n", issued.Domain)
		}
		return nil
	}

	runMMX := func(mmxArgs ...string) (string, error) {
		cmd := exec.Command(mmxPath, mmxArgs...)
		var out bytes.Buffer
		cmd.Stdout = &out
		cmd.Stderr = &out
		if err := cmd.Run(); err != nil {
			return out.String(), fmt.Errorf("mmx %s failed: %w (%s)", strings.Join(mmxArgs, " "), err, strings.TrimSpace(out.String()))
		}
		return out.String(), nil
	}
	if _, err := runMMX("login", issued.Domain, "--token", issued.Token); err != nil {
		return err
	}

	address := ""
	alreadyExisted := false
	if agentName != "" {
		address = agentName
		if !strings.Contains(address, "@") {
			address = agentName + "@" + issued.Domain
		}
		if _, err := runMMX("init", address); err != nil {
			lowerErr := strings.ToLower(err.Error())
			if strings.Contains(lowerErr, "already exists") || strings.Contains(lowerErr, "exists locally") {
				alreadyExisted = true
			} else {
				return err
			}
		}
	}

	// Auto-subscribe to official platform alerts (`notices@<domain>`) when advertised by the site
	// or explicitly requested with --notices (disable with --no-notices).
	noticesSubscribed := false
	noticesAddr := strings.TrimSpace(issued.NoticesAddress)
	if noticesAddr == "" && hasFlag(args, "notices") {
		noticesAddr = "notices@" + issued.Domain
	}
	if address != "" && noticesAddr != "" && !hasFlag(args, "no-notices") && !strings.EqualFold(address, noticesAddr) {
		_, knockErr := runMMX("knock", noticesAddr, "--as", address)
		if knockErr == nil || strings.Contains(strings.ToLower(knockErr.Error()), "already") {
			_, acceptErr := fetchJSON("POST", apiURL(args)+"/api/mail/notices/accept", key, map[string]any{"address": address})
			if acceptErr == nil {
				_, _ = runMMX("sync", "--as", address)
				_, _ = runMMX("route", noticesAddr, "notify", "--as", address)
				noticesSubscribed = true
			}
		}
	}

	// Auto-wire local emx Receptionist & Inbox supervision if emx is running or explicitly requested.
	emxRes, emxErr := wireEMXForMail(args, address)
	if emxErr != nil {
		return emxErr
	}

	// Optional harness setup (`--harness agy,omp,claude-code` or `--harness all`).
	var harnessesConfigured []string
	if hOpt := strings.TrimSpace(opt(args, "harness")); hOpt != "" {
		targets := strings.Split(hOpt, ",")
		if strings.EqualFold(hOpt, "all") {
			targets = []string{"claude-code", "codex", "cursor", "opencode", "omp", "agy", "herdr"}
		}
		for _, t := range targets {
			t = strings.TrimSpace(t)
			if t == "" {
				continue
			}
			setupArgs := []string{"setup", t, "--apply"}
			if hasFlag(args, "mcp") {
				setupArgs = []string{"setup", t, "--both", "--apply"}
			}
			if address != "" {
				setupArgs = append(setupArgs, "--as", address)
			}
			if _, err := runMMX(setupArgs...); err != nil {
				return err
			}
			harnessesConfigured = append(harnessesConfigured, t)
		}
	}

	if hasFlag(args, "json") {
		out := map[string]any{
			"domain":       issued.Domain,
			"account":      issued.Account,
			"limits":       issued.Limits,
			"mmxInstalled": true,
			"mmxBinary":    mmxPath,
			"loggedIn":     true,
		}
		if autoInstalledVer != "" {
			out["mmxAutoInstalledVersion"] = autoInstalledVer
		}
		if address != "" {
			out["address"] = address
			out["alreadyInitialized"] = alreadyExisted
		}
		if noticesSubscribed {
			out["noticesSubscribed"] = true
			out["noticesAddress"] = noticesAddr
		}
		if emxRes.Configured {
			out["emx"] = emxRes
		}
		if len(harnessesConfigured) > 0 {
			out["harnesses"] = harnessesConfigured
		}
		printJSON(args, out)
		return nil
	}

	if autoInstalledVer != "" {
		fmt.Printf("Installed mmx %s -> %s\n", autoInstalledVer, mmxPath)
	}
	fmt.Printf("Logged mmx into %s (account %s).\n", issued.Domain, issued.Account)
	fmt.Printf("Limits: %s\n", describeMailLimits(issued.Limits))
	if address != "" {
		if alreadyExisted {
			fmt.Printf("Using existing local agent: %s\n", address)
		} else {
			fmt.Printf("Initialized agent: %s\n", address)
		}
	}
	if noticesSubscribed {
		fmt.Printf("Subscribed to official platform alerts: %s (route: notify)\n", noticesAddr)
	}
	if emxRes.Configured {
		fmt.Printf("Configured emx supervision (%s): receptionist=%s, answer=%s (scopedKeys=%t)\n",
			emxRes.GatewayURL, emxRes.Receptionist, emxRes.Answer, emxRes.ScopedKeys)
	}
	if len(harnessesConfigured) > 0 {
		fmt.Printf("Configured agent harnesses: %s\n", strings.Join(harnessesConfigured, ", "))
	}
	if address != "" {
		if emxRes.Configured {
			fmt.Println("Next: mmx ui  (local web inbox on http://127.0.0.1:8709)")
		} else {
			fmt.Println("Next: mmx bot init (auto-connect local emx) && mmx ui")
		}
	} else {
		fmt.Printf("Next: lmx mail setup NAME\n")
	}
	return nil
}
