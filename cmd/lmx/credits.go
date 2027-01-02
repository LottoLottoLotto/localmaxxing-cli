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

	default:
		return cliError{
			"unknown_command",
			"Unknown credits subcommand: " + sub,
			[]string{"Supported: `lmx credits` (show balance & spendable earnings), `lmx credits from-earnings [--amount <usd>]`"},
			nil,
		}
	}
}
