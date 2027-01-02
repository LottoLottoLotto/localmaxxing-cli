package main

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

func handleCredits(sub string, args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx credits needs your LocalMaxxing API key.")
	}
	switch strings.ToLower(strings.TrimSpace(sub)) {
	case "", "show", "balance", "status":
		endpoint := apiURL(args) + "/api/v1/credits"
		maybePrintComputeExplainOrCurl(args, "GET", endpoint, nil)
		res, err := fetchJSON("GET", endpoint, key, nil)
		if err != nil {
			return err
		}
		if hasFlag(args, "json") {
			printJSON(args, res)
			return nil
		}
		raw, _ := json.Marshal(res)
		var out struct {
			Data struct {
				Balance           float64 `json:"balance"`
				SpendableEarnings float64 `json:"spendable_earnings"`
				EffectiveBalance  float64 `json:"effective_balance"`
				TotalCredits      float64 `json:"total_credits"`
				TotalUsage        float64 `json:"total_usage"`
			} `json:"data"`
		}
		_ = json.Unmarshal(raw, &out)
		eff := out.Data.EffectiveBalance
		if eff == 0 && (out.Data.Balance+out.Data.SpendableEarnings) > 0 {
			eff = out.Data.Balance + out.Data.SpendableEarnings
		}
		fmt.Printf("LocalMaxxing Credits & Spendable Earnings\n")
		fmt.Printf("  Credit balance:      $%.4f\n", out.Data.Balance)
		fmt.Printf("  Spendable earnings:  $%.4f (auto-applies on spend, or move via `lmx credits from-earnings`)\n", out.Data.SpendableEarnings)
		fmt.Printf("  Total spendable:     $%.4f\n", eff)
		fmt.Printf("  Lifetime added:      $%.4f\n", out.Data.TotalCredits)
		fmt.Printf("  Lifetime usage:      $%.4f\n", out.Data.TotalUsage)
		return nil

	case "from-earnings", "convert", "convert-earnings":
		body := map[string]any{}
		amtStr := strings.TrimSpace(firstNonEmpty(opt(args, "amount"), positional(args, 2)))
		if amtStr != "" && !strings.EqualFold(amtStr, "all") {
			amtStr = strings.TrimPrefix(amtStr, "$")
			val, err := strconv.ParseFloat(amtStr, 64)
			if err != nil || val <= 0 {
				return cliError{"invalid_argument", fmt.Sprintf("Invalid --amount %q (must be a positive USD number, or omit to move all spendable earnings).", amtStr), nil, nil}
			}
			body["amountUsd"] = val
		}
		endpoint := apiURL(args) + "/api/credits/from-earnings"
		maybePrintComputeExplainOrCurl(args, "POST", endpoint, body)
		res, err := fetchJSON("POST", endpoint, key, body)
		if err != nil {
			return err
		}
		if hasFlag(args, "json") {
			printJSON(args, res)
			return nil
		}
		raw, _ := json.Marshal(res)
		var out struct {
			ConvertedUSD          float64 `json:"convertedUsd"`
			BalanceUSD            float64 `json:"balanceUsd"`
			RemainingSpendableUSD float64 `json:"remainingSpendableUsd"`
		}
		_ = json.Unmarshal(raw, &out)
		fmt.Printf("Moved $%.4f of hosting earnings -> credit balance ($0 fee).\n", out.ConvertedUSD)
		fmt.Printf("  New credit balance:           $%.4f\n", out.BalanceUSD)
		fmt.Printf("  Remaining spendable earnings: $%.4f\n", out.RemainingSpendableUSD)
		return nil

	case "settings", "limits", "auto-reload":
		endpoint := apiURL(args) + "/api/credits/settings"
		patch := map[string]any{}

		if hasFlag(args, "clear-daily") {
			patch["dailySpendLimitUsd"] = nil
		} else if dStr := strings.TrimSpace(opt(args, "daily")); dStr != "" {
			dStr = strings.TrimPrefix(dStr, "$")
			if strings.EqualFold(dStr, "none") || strings.EqualFold(dStr, "off") {
				patch["dailySpendLimitUsd"] = nil
			} else {
				v, err := strconv.ParseFloat(dStr, 64)
				if err != nil || v < 0.1 {
					return cliError{"invalid_argument", fmt.Sprintf("Invalid --daily %q (must be >= 0.10 or 'none').", dStr), nil, nil}
				}
				patch["dailySpendLimitUsd"] = v
			}
		}

		if hasFlag(args, "clear-monthly") {
			patch["monthlySpendLimitUsd"] = nil
		} else if mStr := strings.TrimSpace(opt(args, "monthly")); mStr != "" {
			mStr = strings.TrimPrefix(mStr, "$")
			if strings.EqualFold(mStr, "none") || strings.EqualFold(mStr, "off") {
				patch["monthlySpendLimitUsd"] = nil
			} else {
				v, err := strconv.ParseFloat(mStr, 64)
				if err != nil || v < 0.1 {
					return cliError{"invalid_argument", fmt.Sprintf("Invalid --monthly %q (must be >= 0.10 or 'none').", mStr), nil, nil}
				}
				patch["monthlySpendLimitUsd"] = v
			}
		}

		if hasFlag(args, "enable") {
			patch["autoReloadEnabled"] = true
		} else if hasFlag(args, "disable") {
			patch["autoReloadEnabled"] = false
		}
		if tStr := strings.TrimSpace(opt(args, "threshold")); tStr != "" {
			v, err := strconv.ParseFloat(strings.TrimPrefix(tStr, "$"), 64)
			if err != nil || v < 1 {
				return cliError{"invalid_argument", fmt.Sprintf("Invalid --threshold %q (must be >= 1.00).", tStr), nil, nil}
			}
			patch["autoReloadThresholdUsd"] = v
		}
		if aStr := strings.TrimSpace(opt(args, "amount")); aStr != "" && strings.EqualFold(sub, "auto-reload") {
			v, err := strconv.ParseFloat(strings.TrimPrefix(aStr, "$"), 64)
			if err != nil || v < 5 {
				return cliError{"invalid_argument", fmt.Sprintf("Invalid --amount %q (must be >= 5.00).", aStr), nil, nil}
			}
			patch["autoReloadAmountUsd"] = v
		}
		if cStr := strings.TrimSpace(opt(args, "monthly-cap")); cStr != "" {
			v, err := strconv.ParseFloat(strings.TrimPrefix(cStr, "$"), 64)
			if err != nil || v < 5 {
				return cliError{"invalid_argument", fmt.Sprintf("Invalid --monthly-cap %q (must be >= 5.00).", cStr), nil, nil}
			}
			patch["autoReloadMonthlyCapUsd"] = v
		}

		method := "GET"
		var reqBody any
		if len(patch) > 0 {
			method = "PATCH"
			reqBody = patch
		}
		maybePrintComputeExplainOrCurl(args, method, endpoint, reqBody)
		res, err := fetchJSON(method, endpoint, key, reqBody)
		if err != nil {
			return err
		}
		if hasFlag(args, "json") {
			printJSON(args, res)
			return nil
		}
		raw, _ := json.Marshal(res)
		var s struct {
			BalanceUSD           float64 `json:"balanceUsd"`
			SpendableEarningsUSD float64 `json:"spendableEarningsUsd"`
			EffectiveBalanceUSD  float64 `json:"effectiveBalanceUsd"`
			SpendLimits          struct {
				DailyLimitUSD   *float64 `json:"dailyLimitUsd"`
				DailyUsedUSD    float64  `json:"dailyUsedUsd"`
				MonthlyLimitUSD *float64 `json:"monthlyLimitUsd"`
				MonthlyUsedUSD  float64  `json:"monthlyUsedUsd"`
			} `json:"spendLimits"`
			AutoReload struct {
				Enabled               bool     `json:"enabled"`
				HasSavedPaymentMethod bool     `json:"hasSavedPaymentMethod"`
				ThresholdUSD          *float64 `json:"thresholdUsd"`
				AmountUSD             *float64 `json:"amountUsd"`
				MonthlyCapUSD         *float64 `json:"monthlyCapUsd"`
				ReloadedThisMonthUSD  float64  `json:"reloadedThisMonthUsd"`
				LastError             *string  `json:"lastError"`
			} `json:"autoReload"`
		}
		_ = json.Unmarshal(raw, &s)
		fmtDollar := func(p *float64) string {
			if p == nil {
				return "unlimited"
			}
			return fmt.Sprintf("$%.2f", *p)
		}
		fmt.Printf("LocalMaxxing Spend Limits & Auto-Reload\n")
		fmt.Printf("  Effective spendable: $%.4f ($%.4f credits + $%.4f earnings)\n", s.EffectiveBalanceUSD, s.BalanceUSD, s.SpendableEarningsUSD)
		fmt.Printf("  UTC daily spend:     $%.4f used / %s limit\n", s.SpendLimits.DailyUsedUSD, fmtDollar(s.SpendLimits.DailyLimitUSD))
		fmt.Printf("  UTC monthly spend:   $%.4f used / %s limit\n", s.SpendLimits.MonthlyUsedUSD, fmtDollar(s.SpendLimits.MonthlyLimitUSD))
		fmt.Printf("  Auto-reload:         enabled=%v  savedCard=%v\n", s.AutoReload.Enabled, s.AutoReload.HasSavedPaymentMethod)
		if s.AutoReload.ThresholdUSD != nil || s.AutoReload.AmountUSD != nil {
			fmt.Printf("    Trigger <= %s -> reload %s (monthly cap %s, reloaded $%.2f this month)\n",
				fmtDollar(s.AutoReload.ThresholdUSD), fmtDollar(s.AutoReload.AmountUSD), fmtDollar(s.AutoReload.MonthlyCapUSD), s.AutoReload.ReloadedThisMonthUSD)
		}
		if s.AutoReload.LastError != nil && *s.AutoReload.LastError != "" {
			fmt.Printf("    Last error: %s\n", *s.AutoReload.LastError)
		}
		return nil

	case "topup", "buy", "checkout":
		amtStr := strings.TrimSpace(firstNonEmpty(opt(args, "amount"), positional(args, 2)))
		if amtStr == "" {
			amtStr = "25"
		}
		val, err := strconv.ParseFloat(strings.TrimPrefix(amtStr, "$"), 64)
		if err != nil || val < 5 || val > 2000 {
			return cliError{"invalid_argument", fmt.Sprintf("Invalid --amount %q (must be between $5 and $2,000).", amtStr), nil, nil}
		}
		body := map[string]any{
			"amountUsd":         val,
			"savePaymentMethod": hasFlag(args, "save-card"),
		}
		endpoint := apiURL(args) + "/api/stripe/checkout"
		maybePrintComputeExplainOrCurl(args, "POST", endpoint, body)
		res, err := fetchJSON("POST", endpoint, key, body)
		if err != nil {
			return err
		}
		if hasFlag(args, "json") {
			printJSON(args, res)
			return nil
		}
		raw, _ := json.Marshal(res)
		var out struct {
			URL               string  `json:"url"`
			ValueUSD          float64 `json:"valueUsd"`
			FeeUSD            float64 `json:"feeUsd"`
			TotalUSD          float64 `json:"totalUsd"`
			SavePaymentMethod bool    `json:"savePaymentMethod"`
		}
		_ = json.Unmarshal(raw, &out)
		fmt.Printf("LocalMaxxing Stripe Top-Up Link ($%.2f balance + $%.2f fee = $%.2f total)\n", out.ValueUSD, out.FeeUSD, out.TotalUSD)
		if out.SavePaymentMethod {
			fmt.Println("  Card will be authorized for bounded off-session auto-reload upon checkout.")
		}
		fmt.Printf("  Checkout URL: %s\n", out.URL)
		return nil

	default:
		return cliError{
			"unknown_command",
			"Unknown credits subcommand: " + sub,
			[]string{"Supported: `lmx credits`, `lmx credits from-earnings [--amount <usd>]`, `lmx credits limits [--daily <usd> --monthly <usd>]`, `lmx credits auto-reload [--enable|--disable --threshold <usd> --amount <usd> --monthly-cap <usd>]`, `lmx credits topup [--amount <usd> --save-card]`"},
			nil,
		}
	}
}
