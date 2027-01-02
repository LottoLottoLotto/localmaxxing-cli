package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBuildRentSystemdUnitKeepsSecretsInEnvFile(t *testing.T) {
	xdg := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", xdg)

	svcName, unitPath, envPath, err := rentSystemdPaths("lmx-rent-host")
	if err != nil {
		t.Fatalf("rentSystemdPaths: %v", err)
	}
	if svcName != "lmx-rent-host.service" {
		t.Fatalf("unexpected serviceName: %s", svcName)
	}
	if unitPath != filepath.Join(xdg, "systemd", "user", "lmx-rent-host.service") {
		t.Fatalf("unexpected unitPath: %s", unitPath)
	}
	if envPath != filepath.Join(xdg, "localmaxxing", "lmx-rent-host.env") {
		t.Fatalf("unexpected envPath: %s", envPath)
	}

	for _, bad := range []string{"../escape", "bad name", "colon:unit"} {
		if _, _, _, err := rentSystemdPaths(bad); err == nil {
			t.Fatalf("expected invalid --name %q to fail", bad)
		}
	}

	apiSecret := "bhk_live_secret_host_key"
	targetSecret := "sk-emx-secret-target-key"
	unit, env := buildRentSystemdUnit(rentServiceUnitConfig{
		ServiceName: svcName,
		BinaryPath:  "/home/ttuser/.local/bin/lmx",
		UserHome:    "/home/ttuser",
		PathEnv:     "/home/ttuser/.local/bin:/usr/bin",
		EnvPath:     envPath,
		APIURL:      "https://www.localmaxxing.com",
		APIKey:      apiSecret,
		TargetKey:   targetSecret,
		Listings:    []string{"cmye18c3a002wo501216pyzpr"},
		HostFlags:   []string{"--target", "http://127.0.0.1:7810", "--model", "nemochonk-95b", "--max-concurrency", "8"},
	})

	if strings.Contains(unit, apiSecret) || strings.Contains(unit, targetSecret) {
		t.Fatalf("unit leaked secret keys into ExecStart/Environment:\n%s", unit)
	}
	for _, want := range []string{
		"After=network-online.target emx.service emx-rentals.service",
		"EnvironmentFile=" + envPath,
		"ExecStart=/home/ttuser/.local/bin/lmx rent host cmye18c3a002wo501216pyzpr --target http://127.0.0.1:7810 --model nemochonk-95b --max-concurrency 8",
		"Restart=always",
		"WantedBy=default.target",
	} {
		if !strings.Contains(unit, want) {
			t.Fatalf("unit missing %q:\n%s", want, unit)
		}
	}
	for _, want := range []string{
		"LMX_API_URL=https://www.localmaxxing.com",
		"LMX_API_KEY=" + apiSecret,
		"LMX_RENT_TARGET_KEY=" + targetSecret,
	} {
		if !strings.Contains(env, want) {
			t.Fatalf("env missing %q:\n%s", want, env)
		}
	}
}

func TestRentInstallServiceDryRunReadsTargetKeyFile(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", tmp)
	t.Setenv("LMX_API_KEY", "bhk_test_host_key_123456")
	keyFile := filepath.Join(tmp, "target.key")
	if err := os.WriteFile(keyFile, []byte("sk-emx-delegating-key\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	args := parseArgs([]string{
		"rent", "install-service", "cmye18c3a002wo501216pyzpr",
		"--target", "http://127.0.0.1:7810",
		"--target-key-file", keyFile,
		"--model", "nemochonk-95b",
		"--max-concurrency", "8",
		"--dry-run", "--json",
	})
	if err := handleRent("install-service", args); err != nil {
		t.Fatalf("handleRent install-service --dry-run: %v", err)
	}
}

func TestAppleChipParsingAndLaunchdPlistKeepSecretsOutOfPlist(t *testing.T) {
	chip, fam, variant := parseAppleChipName("Apple M1 (Virtual)")
	if chip != "Apple M1" || fam != "M1" || variant != "base" {
		t.Fatalf("parseAppleChipName(M1 Virtual) = (%q, %q, %q)", chip, fam, variant)
	}
	chip2, fam2, variant2 := parseAppleChipName("Apple M3 Max (Virtual)")
	if chip2 != "Apple M3 Max" || fam2 != "M3" || variant2 != "Max" {
		t.Fatalf("parseAppleChipName(M3 Max Virtual) = (%q, %q, %q)", chip2, fam2, variant2)
	}
	chip3, fam3, variant3 := parseAppleChipName("Apple M5 Ultra")
	if chip3 != "Apple M5 Ultra" || fam3 != "M5" || variant3 != "Ultra" {
		t.Fatalf("parseAppleChipName(M5 Ultra) = (%q, %q, %q)", chip3, fam3, variant3)
	}

	apiSecret := "bhk_mac_secret_key_999"
	targetSecret := "sk-emx-mac-target-secret"
	plist, runner, env := buildRentLaunchdPlist(rentServiceUnitConfig{
		ServiceName: "com.localmaxxing.lmx-rent-host",
		BinaryPath:  "/Users/mac/.local/bin/lmx",
		UserHome:    "/Users/mac",
		EnvPath:     "/Users/mac/.config/localmaxxing/lmx-rent-host.env",
		APIURL:      "https://www.localmaxxing.com",
		APIKey:      apiSecret,
		TargetKey:   targetSecret,
		Listings:    []string{"listing_mlx_1"},
		HostFlags:   []string{"--target", "http://127.0.0.1:7777"},
	}, "com.localmaxxing.lmx-rent-host", "/Users/mac/.config/localmaxxing/lmx-rent-host-run.sh", "/Users/mac/.config/localmaxxing/lmx-rent-host.log")

	if strings.Contains(plist, apiSecret) || strings.Contains(plist, targetSecret) {
		t.Fatalf("launchd plist leaked secrets:\n%s", plist)
	}
	if strings.Contains(runner, apiSecret) || strings.Contains(runner, targetSecret) {
		t.Fatalf("launchd runner script leaked secrets:\n%s", runner)
	}
	if !strings.Contains(plist, "<string>com.localmaxxing.lmx-rent-host</string>") {
		t.Fatalf("plist missing label:\n%s", plist)
	}
	if !strings.Contains(plist, "<key>ProcessType</key>\n  <string>Interactive</string>") {
		t.Fatalf("plist missing ProcessType=Interactive (prevents E-core/App Nap throttling):\n%s", plist)
	}
	if !strings.Contains(runner, "/usr/bin/caffeinate -ism") {
		t.Fatalf("runner script missing caffeinate -ism sleep prevention:\n%s", runner)
	}
	if !strings.Contains(env, "LMX_API_KEY="+apiSecret) || !strings.Contains(env, "LMX_RENT_TARGET_KEY="+targetSecret) {
		t.Fatalf("env missing secrets:\n%s", env)
	}
}
