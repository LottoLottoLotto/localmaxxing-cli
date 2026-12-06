package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anacrolix/torrent/bencode"
	"github.com/anacrolix/torrent/metainfo"
)

// pirateFaceTestCLI replaces pirateFaceCommand with a script that copies files into
// --local-dir and writes their torrent metadata to --save-torrent, or fails when files
// is nil. It returns the magnet and infohash for files.
func pirateFaceTestCLI(t *testing.T, files map[string]string) (magnet, infohash string) {
	t.Helper()
	dir := t.TempDir()
	script := filepath.Join(dir, "pf")
	previous := pirateFaceCommand
	pirateFaceCommand = script
	t.Cleanup(func() { pirateFaceCommand = previous })
	if files == nil {
		if err := os.WriteFile(script, []byte("#!/bin/sh\necho 'no peers' >&2\nexit 1\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		return "", ""
	}
	content := filepath.Join(dir, "model")
	for name, data := range files {
		path := filepath.Join(content, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	info := metainfo.Info{PieceLength: 16 << 10}
	if err := info.BuildFromFilePath(content); err != nil {
		t.Fatal(err)
	}
	infoBytes, err := bencode.Marshal(info)
	if err != nil {
		t.Fatal(err)
	}
	mi := metainfo.MetaInfo{InfoBytes: infoBytes}
	meta, err := bencode.Marshal(mi)
	if err != nil {
		t.Fatal(err)
	}
	metaFile := filepath.Join(dir, "meta.torrent")
	if err := os.WriteFile(metaFile, meta, 0o644); err != nil {
		t.Fatal(err)
	}
	body := fmt.Sprintf(`#!/bin/sh
set -e
while [ $# -gt 0 ]; do
  case "$1" in
    --local-dir) dir="$2"; shift 2 ;;
    --save-torrent) cp %q "$2"; shift 2 ;;
    --file) mkdir -p "$dir/$(dirname "$2")"; cp %q/"$2" "$dir/$2"; shift 2 ;;
    *) shift ;;
  esac
done
`, metaFile, content)
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	hash := mi.HashInfoBytes()
	return mi.Magnet(&hash, &info).String(), hash.HexString()
}

// pirateFaceTestServers starts a Hugging Face server (counting file downloads) and a
// Pirate Face server returning listing for owner/model (404 when nil).
func pirateFaceTestServers(t *testing.T, upstream map[string]string, listing map[string]any, hfDownloads map[string]int) (hf, pf *httptest.Server) {
	t.Helper()
	hf = modelSnapshotTestServer(t, upstream, func(w http.ResponseWriter, _ *http.Request, name, data string) {
		hfDownloads[name]++
		fmt.Fprint(w, data)
	})
	t.Cleanup(hf.Close)
	pf = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/torrents" || listing == nil || r.URL.Query().Get("repo") != "owner/model" {
			http.NotFound(w, r)
			return
		}
		json.NewEncoder(w).Encode(listing)
	}))
	t.Cleanup(pf.Close)
	return hf, pf
}

func pirateFaceTestArgs(t *testing.T, hf, pf *httptest.Server, root string) cliArgs {
	args := modelPullTestArgs(t, hf.URL, root)
	args.opts["source"] = "pirateface"
	args.opts["pirateface-url"] = pf.URL
	args.flags["quiet"] = true
	return args
}

func TestModelSnapshotFromPirateFaceSwarmVerifiesAgainstHuggingFace(t *testing.T) {
	upstream := map[string]string{
		"config.json":       `{"model_type":"test"}`,
		"model.safetensors": strings.Repeat("weights!", 9000), // spans several pieces
		"tokenizer.json":    `{"vocab":{}}`,
	}
	// The torrent's tokenizer.json differs from Hugging Face's: it must be rejected and
	// fetched from Hugging Face; a file missing from the torrent also comes from there.
	torrentFiles := map[string]string{
		"config.json":       upstream["config.json"],
		"model.safetensors": upstream["model.safetensors"],
		"tokenizer.json":    `{"vocab":{"x"}}`,
	}
	upstream["README.md"] = "readme"
	magnet, infohash := pirateFaceTestCLI(t, torrentFiles)
	var listed []map[string]string
	for name := range torrentFiles {
		listed = append(listed, map[string]string{"path": name, "sha256": modelPullTestSource(torrentFiles[name]).ExpectedHash})
	}
	hfDownloads := map[string]int{}
	hf, pf := pirateFaceTestServers(t, upstream, map[string]any{"repoId": "owner/model", "seeders": 1, "files": listed, "infohash": infohash, "magnet": magnet}, hfDownloads)
	root := filepath.Join(t.TempDir(), "store")
	args := pirateFaceTestArgs(t, hf, pf, root)

	if err := handleModelSnapshot("owner/model", args); err != nil {
		t.Fatal(err)
	}
	snapshot := modelSnapshotTestResult(t, args)
	if snapshot.State != "ready" {
		t.Fatalf("snapshot state = %q", snapshot.State)
	}
	for name, expected := range upstream {
		data, err := os.ReadFile(filepath.Join(snapshot.Path, filepath.FromSlash(name)))
		if err != nil || string(data) != expected {
			t.Fatalf("%s = %q, %v", name, data, err)
		}
	}
	// The listing's tokenizer.json SHA-256 does not match Hugging Face's, so it is never
	// taken from the swarm; README.md is not in the torrent.
	want := map[string]int{"tokenizer.json": 1, "README.md": 1}
	if fmt.Sprint(hfDownloads) != fmt.Sprint(want) {
		t.Fatalf("Hugging Face downloads = %v, want %v", hfDownloads, want)
	}
	if _, err := os.Stat(filepath.Join(root, "torrents")); !os.IsNotExist(err) {
		t.Fatalf("torrent working directory left behind: %v", err)
	}
}

func TestModelSnapshotRejectsSwarmBytesThatFailHuggingFaceHash(t *testing.T) {
	upstream := map[string]string{"model.safetensors": strings.Repeat("good", 5000)}
	// The listing claims Hugging Face's SHA-256, but the swarm serves other bytes.
	bad := map[string]string{"model.safetensors": strings.Repeat("evil", 5000)}
	magnet, infohash := pirateFaceTestCLI(t, bad)
	listed := []map[string]string{{"path": "model.safetensors", "sha256": modelPullTestSource(upstream["model.safetensors"]).ExpectedHash}}
	hfDownloads := map[string]int{}
	hf, pf := pirateFaceTestServers(t, upstream, map[string]any{"repoId": "owner/model", "seeders": 1, "files": listed, "infohash": infohash, "magnet": magnet}, hfDownloads)
	root := filepath.Join(t.TempDir(), "store")
	args := pirateFaceTestArgs(t, hf, pf, root)

	if err := handleModelSnapshot("owner/model", args); err != nil {
		t.Fatal(err)
	}
	snapshot := modelSnapshotTestResult(t, args)
	data, err := os.ReadFile(filepath.Join(snapshot.Path, "model.safetensors"))
	if err != nil || string(data) != upstream["model.safetensors"] {
		t.Fatalf("served bytes = %.20q…, %v", data, err)
	}
	if hfDownloads["model.safetensors"] != 1 {
		t.Fatalf("Hugging Face downloads = %v", hfDownloads)
	}
}

func TestModelSnapshotFallsBackWhenPirateFaceCannotHelp(t *testing.T) {
	upstream := map[string]string{"model.safetensors": "weights"}
	listed := []map[string]string{{"path": "model.safetensors", "sha256": modelPullTestSource(upstream["model.safetensors"]).ExpectedHash}}
	// No peer ever answers this magnet.
	deadMagnet := "magnet:?xt=urn:btih:" + strings.Repeat("ab", 20) + "&x.pe=127.0.0.1:9"
	pirateFaceTestCLI(t, nil)
	for name, listing := range map[string]map[string]any{
		"not listed": nil,
		"no peers":   {"repoId": "owner/model", "seeders": 0, "files": listed, "infohash": strings.Repeat("ab", 20), "magnet": deadMagnet},
	} {
		t.Run(name, func(t *testing.T) {
			hfDownloads := map[string]int{}
			hf, pf := pirateFaceTestServers(t, upstream, listing, hfDownloads)
			args := pirateFaceTestArgs(t, hf, pf, filepath.Join(t.TempDir(), "store"))
			if err := handleModelSnapshot("owner/model", args); err != nil {
				t.Fatal(err)
			}
			if snapshot := modelSnapshotTestResult(t, args); snapshot.State != "ready" || hfDownloads["model.safetensors"] != 1 {
				t.Fatalf("state %q, Hugging Face downloads %v", snapshot.State, hfDownloads)
			}
		})
	}
}

func TestModelDownloadSourceOption(t *testing.T) {
	for value, want := range map[string]string{"": "huggingface", "hf": "huggingface", "PirateFace": "pirateface", "pf": "pirateface"} {
		got, err := modelDownloadSource(cliArgs{opts: map[string]string{"source": value}})
		if err != nil || got != want {
			t.Fatalf("--source %q = %q, %v", value, got, err)
		}
	}
	if _, err := modelDownloadSource(cliArgs{opts: map[string]string{"source": "ipfs"}}); err == nil {
		t.Fatal("unknown source accepted")
	}
}
