package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os/exec"
	"strings"
)

// mailLimits are an agent mail account's limits; SendsPerMonth 0 means no monthly cap.
type mailLimits struct {
	MaxAgents     int `json:"maxAgents"`
	SendsPerDay   int `json:"sendsPerDay"`
	SendsPerMonth int `json:"sendsPerMonth"`
}

// mailToken is the site's answer to POST /api/mail/token.
type mailToken struct {
	Domain  string     `json:"domain"`
	API     string     `json:"api"`
	Account string     `json:"account"`
	Token   string     `json:"token"`
	Limits  mailLimits `json:"limits"`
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
}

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
	fmt.Println("Next, with mmx (go install github.com/LottoLottoLotto/mailmaxxing/cmd/mmx@latest):")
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
		fmt.Printf("No agents yet: mmx init NAME@%s\n", account.Domain)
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

// handleMailSetup issues a mail token and, when `mmx` is on PATH, runs `mmx login`
// (and `mmx init <name>@<domain>` when a name is given via --name or positional arg).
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
	mmxPath, lookupErr := exec.LookPath("mmx")
	if lookupErr != nil {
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
	runMMX := func(mmxArgs ...string) error {
		cmd := exec.Command(mmxPath, mmxArgs...)
		var out bytes.Buffer
		cmd.Stdout = &out
		cmd.Stderr = &out
		if err := cmd.Run(); err != nil {
			return fmt.Errorf("mmx %s failed: %w (%s)", strings.Join(mmxArgs, " "), err, strings.TrimSpace(out.String()))
		}
		return nil
	}
	if err := runMMX("login", issued.Domain, "--token", issued.Token); err != nil {
		return err
	}
	address := ""
	if agentName != "" {
		address = agentName
		if !strings.Contains(address, "@") {
			address = agentName + "@" + issued.Domain
		}
		if err := runMMX("init", address); err != nil {
			return err
		}
	}
	if hasFlag(args, "json") {
		out := map[string]any{
			"domain":       issued.Domain,
			"account":      issued.Account,
			"limits":       issued.Limits,
			"mmxInstalled": true,
			"loggedIn":     true,
		}
		if address != "" {
			out["address"] = address
		}
		printJSON(args, out)
		return nil
	}
	fmt.Printf("Logged mmx into %s (account %s).\n", issued.Domain, issued.Account)
	fmt.Printf("Limits: %s\n", describeMailLimits(issued.Limits))
	if address != "" {
		fmt.Printf("Initialized agent: %s\n", address)
		fmt.Println("Next: mmx bot init (auto-connect local emx) && mmx ui")
	} else {
		fmt.Printf("Next: mmx init NAME@%s && mmx bot init && mmx ui\n", issued.Domain)
	}
	return nil
}
