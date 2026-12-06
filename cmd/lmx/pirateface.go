package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Pirate Face (pirateface.co) lists Hugging Face models as BitTorrent swarms. With
// --source pirateface, model pull/snapshot fetch files from the swarm and check every
// file against Hugging Face's own hash, exactly as for a Hugging Face download; files
// the swarm does not supply in time come from Hugging Face.

const defaultPirateFaceURL = "https://pirateface.co"

// Variables tests can override.
var (
	pirateFaceStallTimeout = 30 * time.Second
	pirateFaceCommand      = "pf"
)

type pirateFaceListing struct {
	RepoID   string `json:"repoId"`
	Revision string `json:"revision"`
	Seeders  int    `json:"seeders"`
	Leechers int    `json:"leechers"`
	Files    []struct {
		Path   string `json:"path"`
		SHA256 string `json:"sha256"`
	} `json:"files"`
	Infohash string `json:"infohash"`
	Magnet   string `json:"magnet"`
}

// modelDownloadSource reads --source: "huggingface" (default) or "pirateface".
func modelDownloadSource(args cliArgs) (string, error) {
	switch source := strings.ToLower(strings.TrimSpace(opt(args, "source"))); source {
	case "", "huggingface", "hf":
		return "huggingface", nil
	case "pirateface", "pirate-face", "pf":
		return "pirateface", nil
	default:
		return "", cliError{"invalid_option", "--source must be huggingface or pirateface", nil, nil}
	}
}

func pirateFaceURL(args cliArgs) string {
	if value := opt(args, "pirateface-url"); value != "" {
		return strings.TrimRight(value, "/")
	}
	if value := os.Getenv("LMX_PIRATEFACE_URL"); value != "" {
		return strings.TrimRight(value, "/")
	}
	return defaultPirateFaceURL
}

// lookupPirateFace returns the repository's listing, or nil when Pirate Face does not
// list it (or lists it only behind license terms the downloader must accept on the site).
func lookupPirateFace(client *http.Client, base, repo string) (*pirateFaceListing, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/api/torrents?"+url.Values{"repo": {repo}}.Encode(), nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "localmaxxing-cli/"+version)
	response, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("Pirate Face lookup failed: %w", err)
	}
	defer response.Body.Close()
	if response.StatusCode == http.StatusNotFound {
		return nil, nil
	}
	if response.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("Pirate Face lookup returned HTTP %d", response.StatusCode)
	}
	var listing pirateFaceListing
	if err := json.NewDecoder(io.LimitReader(response.Body, 8<<20)).Decode(&listing); err != nil {
		return nil, fmt.Errorf("invalid Pirate Face listing: %w", err)
	}
	if listing.Magnet == "" || !strings.HasPrefix(listing.Magnet, "magnet:?") {
		return nil, nil
	}
	if !modelPullHex(listing.Infohash, 20) {
		return nil, errors.New("Pirate Face listing has an invalid infohash")
	}
	if listing.Revision != "" && !modelPullHex(listing.Revision, 20) {
		return nil, errors.New("Pirate Face listing has an invalid revision")
	}
	listing.Infohash = strings.ToLower(listing.Infohash)
	listing.Revision = strings.ToLower(listing.Revision)
	return &listing, nil
}

// pirateFaceListingFor looks the repository up when --source pirateface is set. It
// returns the revision to download: the explicit --revision, else Pirate Face's pinned
// revision so the swarm's files match.
func pirateFaceListingFor(args cliArgs, client *http.Client, repo string) (*pirateFaceListing, string, error) {
	revision := opt(args, "revision")
	source, err := modelDownloadSource(args)
	if err != nil || source != "pirateface" {
		return nil, revision, err
	}
	listing, err := lookupPirateFace(client, pirateFaceURL(args), repo)
	if err != nil {
		return nil, revision, err
	}
	if listing == nil {
		printStatus(args, "pirateface_not_listed", map[string]any{"repo": repo, "fallback": "huggingface"})
		return nil, revision, nil
	}
	if revision == "" && listing.Revision != "" {
		revision = listing.Revision
	}
	printStatus(args, "pirateface_listing", map[string]any{"repo": repo, "revision": listing.Revision, "seeders": listing.Seeders, "infohash": listing.Infohash})
	return listing, revision, nil
}

// pirateFaceSwarm holds files the swarm delivered, waiting for acquireModelPull to
// verify them against Hugging Face's hashes and move them into the store.
type pirateFaceSwarm struct {
	dir   string
	mu    sync.Mutex        // snapshot workers take files concurrently
	files map[string]string // repository file -> path under dir
}

// take moves a swarm copy of source to part when its bytes match Hugging Face's
// hash. A copy that fails verification is deleted and the file comes from Hugging Face.
func (s *pirateFaceSwarm) take(args cliArgs, source modelPullSource, part string) (string, bool) {
	if s == nil {
		return "", false
	}
	s.mu.Lock()
	path, ok := s.files[source.File]
	delete(s.files, source.File)
	s.mu.Unlock()
	if !ok {
		return "", false
	}
	digest, err := verifyModelPullFile(path, source)
	if err != nil {
		os.Remove(path)
		printStatus(args, "pirateface_file_rejected", map[string]any{"file": source.File, "reason": err.Error(), "fallback": "huggingface"})
		return "", false
	}
	os.Remove(part)
	os.Remove(part + ".chunks")
	if err := os.Rename(path, part); err != nil {
		return "", false
	}
	return digest, true
}

// cleanup removes the swarm's working directory once the command finished. After an
// interruption the directory stays so a rerun resumes from the pieces already on disk.
func (s *pirateFaceSwarm) cleanup(ctx context.Context) {
	if s == nil || ctx.Err() != nil {
		return
	}
	os.RemoveAll(s.dir)
	os.Remove(filepath.Dir(s.dir)) // the torrents directory, when no other download uses it
}

// pirateFaceWanted reports whether the swarm should fetch source: not already in the
// store or the Hugging Face cache, and listed by Pirate Face with matching contents.
func pirateFaceWanted(root string, listing *pirateFaceListing, source modelPullSource) bool {
	if destination, err := modelArtifactPath(root, source.Repo, source.Revision, source.File); err != nil {
		return false
	} else if _, err := os.Lstat(destination); err == nil {
		return false
	}
	for _, candidate := range modelPullCachePaths(source) {
		if info, err := os.Stat(candidate); err == nil && info.Size() == source.Size {
			return false
		}
	}
	for _, file := range listing.Files {
		if file.Path != source.File {
			continue
		}
		// Pirate Face records file SHA-256s; Hugging Face gives SHA-256 only for LFS files.
		return source.Integrity != "sha256" || strings.EqualFold(file.SHA256, source.ExpectedHash)
	}
	return false
}

// runPirateFaceSwarm downloads the wanted sources with the pf CLI. Files it does not
// deliver fall back to Hugging Face; a missing CLI or interruption returns an error.
func runPirateFaceSwarm(d *modelDownloader, root string, listing *pirateFaceListing, sources []modelPullSource) (*pirateFaceSwarm, error) {
	if listing == nil {
		return nil, nil
	}
	var wanted []modelPullSource
	for _, source := range sources {
		if pirateFaceWanted(root, listing, source) {
			wanted = append(wanted, source)
		}
	}
	if len(wanted) == 0 {
		return nil, nil
	}
	options, err := parseTorrentOptions(d.args)
	if err != nil {
		return nil, err
	}
	swarm := &pirateFaceSwarm{dir: filepath.Join(root, "torrents", listing.Infohash), files: map[string]string{}}
	meta := torrentMetaPath(root, listing.Infohash)
	for _, dir := range []string{swarm.dir, filepath.Dir(meta)} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return nil, err
		}
	}
	// cache the .torrent so model seed works without a peer online
	args := []string{"download", listing.RepoID, "--local-dir", swarm.dir, "--save-torrent", meta}
	if listing.Revision != "" {
		args = append(args, "--revision", listing.Revision)
	}
	for _, source := range wanted {
		args = append(args, "--file", source.File)
	}
	if !options.Upload {
		args = append(args, "--no-upload")
	}
	if options.NoDHT {
		args = append(args, "--no-dht")
	}
	for _, limit := range []struct {
		flag string
		rate int64
	}{{"--max-upload-rate", options.UploadLimit}, {"--max-download-rate", options.DownloadLimit}} {
		if limit.rate > 0 {
			args = append(args, limit.flag, strconv.FormatFloat(float64(limit.rate)/1e6, 'f', -1, 64))
		}
	}
	cmd := exec.CommandContext(d.ctx, pirateFaceCommand, args...)
	cmd.Env = append(os.Environ(), "PF_STALL_TIMEOUT="+fmt.Sprint(pirateFaceStallTimeout.Seconds()))
	if options.ListenPort > 0 {
		cmd.Env = append(cmd.Env, fmt.Sprintf("PF_LISTEN=0.0.0.0:%d,[::]:%d", options.ListenPort, options.ListenPort))
	}
	var stderr strings.Builder
	cmd.Stderr = &stderr
	printStatus(d.args, "pirateface_swarm_start", map[string]any{"files": len(wanted), "seeders": listing.Seeders, "engine": "pf"})
	if err := cmd.Run(); err != nil {
		if d.ctx.Err() != nil {
			return nil, d.ctx.Err()
		}
		if errors.Is(err, exec.ErrNotFound) {
			return nil, errors.New("--source pirateface needs the pf CLI on PATH (install pirateface 0.2.44 or newer)")
		}
		reason := strings.TrimSpace(stderr.String())
		if i := strings.LastIndexByte(reason, '\n'); i >= 0 {
			reason = strings.TrimSpace(reason[i+1:])
		}
		printStatus(d.args, "pirateface_swarm_unavailable", map[string]any{"reason": reason, "fallback": "huggingface"})
		return swarm, nil
	}
	for _, source := range wanted {
		path := filepath.Join(swarm.dir, filepath.FromSlash(source.File))
		if info, err := os.Stat(path); err == nil && info.Size() == source.Size {
			swarm.files[source.File] = path
			d.received.Add(info.Size())
		}
	}
	printStatus(d.args, "pirateface_swarm_done", map[string]any{"filesFromSwarm": len(swarm.files), "filesFromHuggingFace": len(wanted) - len(swarm.files)})
	return swarm, nil
}

// pirateFacePlan summarizes the listing for dry-run plans; nil when not using Pirate Face.
func pirateFacePlan(listing *pirateFaceListing) map[string]any {
	if listing == nil {
		return nil
	}
	return map[string]any{"revision": listing.Revision, "seeders": listing.Seeders, "infohash": listing.Infohash, "files": len(listing.Files)}
}
