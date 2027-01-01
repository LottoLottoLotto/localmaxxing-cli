package main

import (
	"maps"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLaunchEnvVars(t *testing.T) {
	t.Setenv("HF_TOKEN", "hf_from-shell")
	file := filepath.Join(t.TempDir(), ".env")
	if err := os.WriteFile(file, []byte("# keys\n\nexport WANDB_API_KEY=\"wb=1 2\"\nMODEL = a/b\nHF_TOKEN='from-file'\nEMPTY=\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	got, err := launchEnvVars(parseArgs([]string{"compute", "launch", "m", "--env-file", file, "--env", "HF_TOKEN", "--env", "A=1,2"}))
	want := map[string]string{"WANDB_API_KEY": "wb=1 2", "MODEL": "a/b", "HF_TOKEN": "hf_from-shell", "EMPTY": "", "A": "1,2"}
	if err != nil || !maps.Equal(got, want) {
		t.Errorf("got %q, %v", got, err)
	}
}

func TestLaunchEnvErrorsShowNoValues(t *testing.T) {
	file := filepath.Join(t.TempDir(), ".env")
	if err := os.WriteFile(file, []byte("hf_secret\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, flags := range [][]string{{"--env", "hf_secret"}, {"--env", "=hf_secret"}, {"--env", "bad name=hf_secret"}, {"--env-file", file}} {
		_, err := launchEnvVars(parseArgs(append([]string{"compute", "launch", "m"}, flags...)))
		if err == nil || strings.Contains(err.Error(), "secret") {
			t.Errorf("%v: %v", flags, err)
		}
	}
}
