package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	computeVolumeCacheDir       = "/tmp/lmx-compute-volcache"
	computeVolumeCacheMaxBytes  = 4 * 1024 * 1024 * 1024 // 4 GiB max local SHA-256 cache
	computeVolumeTransferMaxSec = 900                    // 15m transfer timeout for large multi-GB workspaces
)

type computeVolumeRestoreSpec struct {
	VolumeID    string
	DownloadURL string
	SHA256      string
	SizeBytes   int64
	Error       string
}

type computeVolumeUploadSpec struct {
	VolumeID  string
	UploadURL string
	MaxBytes  int64
}

func parseVolumeRestoreSpec(raw any) *computeVolumeRestoreSpec {
	obj := asObject(raw)
	if obj == nil {
		return nil
	}
	vid := computeStringField(obj, "volumeId")
	if vid == "" {
		return nil
	}
	var sz int64
	if f, ok := obj["sizeBytes"].(float64); ok && f > 0 {
		sz = int64(f)
	}
	return &computeVolumeRestoreSpec{
		VolumeID:    vid,
		DownloadURL: computeStringField(obj, "downloadUrl"),
		SHA256:      strings.ToLower(strings.TrimSpace(computeStringField(obj, "sha256"))),
		SizeBytes:   sz,
		Error:       computeStringField(obj, "error"),
	}
}

func parseVolumeUploadSpec(raw any) *computeVolumeUploadSpec {
	obj := asObject(raw)
	if obj == nil {
		return nil
	}
	vid := computeStringField(obj, "volumeId")
	u := computeStringField(obj, "uploadUrl")
	if vid == "" || u == "" {
		return nil
	}
	maxB := int64(20) * 1024 * 1024 * 1024
	if f, ok := obj["maxBytes"].(float64); ok && f > 0 {
		maxB = int64(f)
	}
	return &computeVolumeUploadSpec{
		VolumeID:  vid,
		UploadURL: u,
		MaxBytes:  maxB,
	}
}

func volumeCacheFilePath(volumeID, shaHex string) string {
	safeID := strings.Map(func(r rune) rune {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			return r
		}
		return '_'
	}, volumeID)
	safeSha := strings.ToLower(strings.TrimSpace(shaHex))
	if len(safeSha) != 64 {
		return ""
	}
	return filepath.Join(computeVolumeCacheDir, safeID+"-"+safeSha+".tar.gz")
}

func verifyFileSHA256(path, expectedHex string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return false
	}
	return strings.EqualFold(hex.EncodeToString(h.Sum(nil)), expectedHex)
}

func pruneVolumeCache() {
	entries, err := os.ReadDir(computeVolumeCacheDir)
	if err != nil {
		return
	}
	type item struct {
		path    string
		size    int64
		modTime time.Time
	}
	var items []item
	var total int64
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		info, iErr := e.Info()
		if iErr != nil {
			continue
		}
		p := filepath.Join(computeVolumeCacheDir, e.Name())
		items = append(items, item{path: p, size: info.Size(), modTime: info.ModTime()})
		total += info.Size()
	}
	if total <= computeVolumeCacheMaxBytes && hostFreeDiskGb() >= 6 {
		return
	}
	sort.Slice(items, func(i, j int) bool { return items[i].modTime.Before(items[j].modTime) })
	target := int64(computeVolumeCacheMaxBytes / 2)
	if hostFreeDiskGb() < 6 {
		target = 0
	}
	for _, it := range items {
		if total <= target {
			break
		}
		_ = os.Remove(it.path)
		total -= it.size
	}
}

// restorePortableVolume downloads a portable `.tar.gz` volume directly from Hetzner S3 / BYO S3
// (or reuses a cryptographically verified local SHA-256 cache hit) and extracts it inside an
// isolated `--network none --cap-drop ALL` helper container mounted to `dockerVolName:/workspace`.
func restorePortableVolume(dockerImage, dockerVolName string, spec *computeVolumeRestoreSpec) error {
	if spec == nil {
		return nil
	}
	if spec.Error != "" {
		return fmt.Errorf("volume restore unavailable: %s", spec.Error)
	}
	if spec.DownloadURL == "" {
		return nil
	}

	var archivePath string
	removeAfter := false

	// 1. Check local SHA-256 volume cache first (0s local re-mount when landing on the same host).
	if spec.SHA256 != "" {
		if cached := volumeCacheFilePath(spec.VolumeID, spec.SHA256); cached != "" {
			if verifyFileSHA256(cached, spec.SHA256) {
				now := time.Now()
				_ = os.Chtimes(cached, now, now)
				archivePath = cached
				fmt.Printf("[volume] local SHA-256 cache hit for %s (%s...)\n", spec.VolumeID, spec.SHA256[:12])
			} else {
				_ = os.Remove(cached)
			}
		}
	}

	// 2. Direct HTTPS GET from Hetzner Object Storage / BYO S3 (0 bytes touch lmx-relay or VPS).
	if archivePath == "" {
		_ = os.MkdirAll(computeVolumeCacheDir, 0o700)
		tmpFile, err := os.CreateTemp(computeVolumeCacheDir, "dl-"+spec.VolumeID+"-*.tar.gz")
		if err != nil {
			return fmt.Errorf("create volume download temp file: %w", err)
		}
		tmpPath := tmpFile.Name()

		ctx, cancel := context.WithTimeout(context.Background(), computeVolumeTransferMaxSec*time.Second)
		defer cancel()
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, spec.DownloadURL, nil)
		if err != nil {
			_ = tmpFile.Close()
			_ = os.Remove(tmpPath)
			return fmt.Errorf("build volume download request: %w", err)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			_ = tmpFile.Close()
			_ = os.Remove(tmpPath)
			return fmt.Errorf("download portable volume: %w", err)
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			bodySnippet, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
			_ = resp.Body.Close()
			_ = tmpFile.Close()
			_ = os.Remove(tmpPath)
			return fmt.Errorf("download portable volume HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(bodySnippet)))
		}

		maxDownload := int64(500) * 1024 * 1024 * 1024
		if freeB := hostFreeDiskBytes(); freeB > 2*1024*1024*1024 {
			maxDownload = min(maxDownload, freeB-1024*1024*1024)
		}
		hasher := sha256.New()
		written, copyErr := io.Copy(io.MultiWriter(tmpFile, hasher), io.LimitReader(resp.Body, maxDownload+1))
		_ = resp.Body.Close()
		_ = tmpFile.Close()
		if copyErr != nil {
			_ = os.Remove(tmpPath)
			return fmt.Errorf("read portable volume stream: %w", copyErr)
		}
		if written > maxDownload {
			_ = os.Remove(tmpPath)
			return fmt.Errorf("portable volume exceeds available host scratch disk")
		}
		gotSha := hex.EncodeToString(hasher.Sum(nil))
		if spec.SHA256 != "" && !strings.EqualFold(gotSha, spec.SHA256) {
			_ = os.Remove(tmpPath)
			return fmt.Errorf("portable volume SHA-256 mismatch (expected %s, got %s)", spec.SHA256, gotSha)
		}

		// Promote to local cache if host disk has comfortable headroom; otherwise delete right after unpack.
		if cached := volumeCacheFilePath(spec.VolumeID, gotSha); cached != "" && hostFreeDiskGb() >= 6 && written <= computeVolumeCacheMaxBytes {
			if os.Rename(tmpPath, cached) == nil {
				archivePath = cached
				pruneVolumeCache()
			} else {
				archivePath = tmpPath
				removeAfter = true
			}
		} else {
			archivePath = tmpPath
			removeAfter = true
		}
		fmt.Printf("[volume] downloaded %s (%.2f MiB, sha256=%s...)\n", spec.VolumeID, float64(written)/(1024*1024), gotSha[:12])
	}

	if removeAfter {
		defer os.Remove(archivePath)
	}

	// 3. Extract inside an isolated `--network none --cap-drop ALL` helper container so tar-slip onto the host is impossible.
	f, err := os.Open(archivePath)
	if err != nil {
		return fmt.Errorf("open downloaded volume archive: %w", err)
	}
	defer f.Close()

	var stderr bytes.Buffer
	unpackCmd := exec.Command(
		"docker", "run", "--rm", "-i",
		"--network", "none",
		"--security-opt", "no-new-privileges",
		"--cap-drop", "ALL",
		"--cap-add", "CHOWN",
		"--cap-add", "DAC_OVERRIDE",
		"--cap-add", "FOWNER",
		"--pids-limit", "64",
		"-v", dockerVolName+":/workspace:rw",
		dockerImage,
		"tar", "-xzf", "-", "-C", "/workspace",
	)
	unpackCmd.Stdin = f
	unpackCmd.Stderr = &stderr
	if err := unpackCmd.Run(); err != nil {
		return fmt.Errorf("extract portable volume into /workspace: %v (%s)", err, strings.TrimSpace(stderr.String()))
	}
	return nil
}

type countHashWriter struct {
	w       io.Writer
	h       io.Writer
	written int64
	limit   int64
}

func (c *countHashWriter) Write(p []byte) (int, error) {
	if c.limit > 0 && c.written+int64(len(p)) > c.limit {
		return 0, fmt.Errorf("portable volume exceeded quota (%d bytes max)", c.limit)
	}
	n, err := c.w.Write(p)
	if n > 0 {
		_, _ = c.h.Write(p[:n])
		c.written += int64(n)
	}
	return n, err
}

// syncPortableVolumeToS3 archives `dockerVolName` (/workspace) inside an isolated `--network none`
// helper container and uploads `.tar.gz` directly via presigned HTTPS PUT to Hetzner S3 / BYO S3.
func syncPortableVolumeToS3(dockerImage, dockerVolName string, spec *computeVolumeUploadSpec) (sizeBytes int64, shaHex string, err error) {
	if spec == nil || spec.UploadURL == "" {
		return 0, "", nil
	}
	_ = os.MkdirAll(computeVolumeCacheDir, 0o700)
	tmpFile, err := os.CreateTemp(computeVolumeCacheDir, "up-"+spec.VolumeID+"-*.tar.gz")
	if err != nil {
		return 0, "", fmt.Errorf("create temp volume archive: %w", err)
	}
	tmpPath := tmpFile.Name()
	keepTmp := false
	defer func() {
		if !keepTmp {
			_ = os.Remove(tmpPath)
		}
	}()

	maxAllowed := spec.MaxBytes
	if maxAllowed <= 0 {
		maxAllowed = 20 * 1024 * 1024 * 1024
	}
	if freeB := hostFreeDiskBytes(); freeB > 1536*1024*1024 {
		maxAllowed = min(maxAllowed, freeB-1024*1024*1024)
	}

	hasher := sha256.New()
	chw := &countHashWriter{w: tmpFile, h: hasher, limit: maxAllowed}
	var stderr bytes.Buffer
	packCmd := exec.Command(
		"docker", "run", "--rm",
		"--network", "none",
		"--security-opt", "no-new-privileges",
		"--cap-drop", "ALL",
		"--cap-add", "DAC_OVERRIDE",
		"--pids-limit", "64",
		"-v", dockerVolName+":/workspace:ro",
		dockerImage,
		"tar", "-czf", "-", "-C", "/workspace", ".",
	)
	packCmd.Stdout = chw
	packCmd.Stderr = &stderr
	packErr := packCmd.Run()
	_ = tmpFile.Close()
	if packErr != nil {
		return 0, "", fmt.Errorf("pack /workspace volume: %v (%s)", packErr, strings.TrimSpace(stderr.String()))
	}

	sizeBytes = chw.written
	shaHex = hex.EncodeToString(hasher.Sum(nil))

	if err := uploadFileToPresignedS3(tmpPath, sizeBytes, spec.UploadURL); err != nil {
		return 0, "", err
	}

	if cached := volumeCacheFilePath(spec.VolumeID, shaHex); cached != "" && hostFreeDiskGb() >= 6 && sizeBytes <= computeVolumeCacheMaxBytes {
		if os.Rename(tmpPath, cached) == nil {
			keepTmp = true
			pruneVolumeCache()
		}
	}
	fmt.Printf("[volume] synced %s -> S3 (%.2f MiB, sha256=%s...)\n", spec.VolumeID, float64(sizeBytes)/(1024*1024), shaHex[:12])
	return sizeBytes, shaHex, nil
}

// volumeUploadClient speaks HTTP/1.1 only. Over HTTP/2 Hetzner Object Storage takes 64 KiB per round trip,
// which is 0.4 MB/s from another continent.
var volumeUploadClient = &http.Client{Transport: &http.Transport{
	Proxy:               http.ProxyFromEnvironment,
	TLSHandshakeTimeout: 10 * time.Second,
	TLSNextProto:        map[string]func(string, *tls.Conn) http.RoundTripper{},
}}

func uploadFileToPresignedS3(filePath string, sizeBytes int64, uploadURL string) error {
	f, err := os.Open(filePath)
	if err != nil {
		return fmt.Errorf("open archive for S3 upload: %w", err)
	}
	defer f.Close()

	ctx, cancel := context.WithTimeout(context.Background(), computeVolumeTransferMaxSec*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPut, uploadURL, f)
	if err != nil {
		return fmt.Errorf("build S3 PUT request: %w", err)
	}
	req.ContentLength = sizeBytes
	req.Header.Set("Content-Type", "application/gzip")

	resp, err := volumeUploadClient.Do(req)
	if err != nil {
		return fmt.Errorf("upload volume to S3: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		bodySnippet, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return fmt.Errorf("S3 PUT HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(bodySnippet)))
	}
	return nil
}

// ─── Renter / Agent CLI: `lmx compute volume <ls|create|download|push|sync|rm>` ───

func handleComputeVolume(args cliArgs) error {
	sub := positional(args, 2)
	switch sub {
	case "", "ls", "list":
		return handleComputeVolumeList(args)
	case "create", "new":
		return handleComputeVolumeCreate(args)
	case "download", "pull", "export":
		return handleComputeVolumeDownload(args)
	case "push", "upload", "seed":
		return handleComputeVolumePush(args)
	case "sync", "checkpoint":
		return handleComputeVolumeSync(args)
	case "rm", "delete", "remove":
		return handleComputeVolumeDelete(args)
	}
	return cliError{
		"unknown_subcommand",
		"Unknown compute volume subcommand: " + sub,
		[]string{"Use: lmx compute volume ls | create | download | push | sync | rm"},
		map[string]any{"subcommand": sub},
	}
}

func handleComputeVolumeList(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute volume ls needs your LocalMaxxing API key.")
	}
	parsed, err := fetchJSON("GET", apiURL(args)+"/api/compute/volumes", key, nil)
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	raw, _ := json.Marshal(parsed)
	var out struct {
		Volumes []struct {
			ID         string `json:"id"`
			Name       string `json:"name"`
			Provider   string `json:"provider"`
			QuotaGb    int    `json:"quotaGb"`
			SizeBytes  int64  `json:"sizeBytes"`
			SyncCount  int    `json:"syncCount"`
			S3Bucket   string `json:"s3Bucket"`
			S3Endpoint string `json:"s3Endpoint"`
		} `json:"volumes"`
	}
	_ = json.Unmarshal(raw, &out)
	if len(out.Volumes) == 0 {
		fmt.Println("No portable compute volumes yet. Create one with `lmx compute volume create <name>`.")
		return nil
	}
	fmt.Printf("%-26s %-10s %-12s %-8s %-8s %s\n", "ID", "PROVIDER", "STORED", "QUOTA", "SYNCS", "NAME")
	for _, v := range out.Volumes {
		sz := "empty"
		if v.SizeBytes > 0 {
			sz = fmt.Sprintf("%.1f MiB", float64(v.SizeBytes)/(1024*1024))
		}
		name := v.Name
		if v.Provider == "BYO_S3" && v.S3Bucket != "" {
			name += fmt.Sprintf(" (s3://%s)", v.S3Bucket)
		}
		fmt.Printf("%-26s %-10s %-12s %-8s %-8d %s\n",
			v.ID, v.Provider, sz, fmt.Sprintf("%d GiB", v.QuotaGb), v.SyncCount, name)
	}
	return nil
}

func handleComputeVolumeCreate(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute volume create needs your LocalMaxxing API key.")
	}
	name := firstNonEmpty(opt(args, "name"), positional(args, 3))
	if name == "" {
		return cliError{"missing_argument", "Usage: lmx compute volume create <name> [--quota-gb 20] [--s3-endpoint URL --s3-bucket B --s3-key-id ID --s3-secret SEC]", nil, nil}
	}
	provider := strings.ToUpper(strings.TrimSpace(opt(args, "provider")))
	s3Endpoint := opt(args, "s3-endpoint")
	s3Bucket := opt(args, "s3-bucket")
	if provider == "" {
		if s3Endpoint != "" || s3Bucket != "" {
			provider = "BYO_S3"
		} else {
			provider = "MANAGED"
		}
	}
	body := map[string]any{
		"name":     name,
		"provider": provider,
	}
	if q := opt(args, "quota-gb"); q != "" {
		n, err := strconv.Atoi(q)
		if err != nil || n < 1 || n > 500 {
			return cliError{"invalid_argument", fmt.Sprintf("invalid --quota-gb %q (must be 1-500)", q), nil, nil}
		}
		body["quotaGb"] = n
	}
	if provider == "BYO_S3" {
		body["s3Endpoint"] = s3Endpoint
		body["s3Bucket"] = s3Bucket
		if r := opt(args, "s3-region"); r != "" {
			body["s3Region"] = r
		}
		if k := opt(args, "s3-object-key"); k != "" {
			body["s3ObjectKey"] = k
		}
		body["s3AccessKeyId"] = opt(args, "s3-key-id")
		body["s3SecretAccessKey"] = opt(args, "s3-secret")
		body["s3ForcePathStyle"] = !hasFlag(args, "no-s3-path-style")
	}

	parsed, err := fetchJSON("POST", apiURL(args)+"/api/compute/volumes", key, body)
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	raw, _ := json.Marshal(parsed)
	var out struct {
		Volume struct {
			ID       string `json:"id"`
			Name     string `json:"name"`
			Provider string `json:"provider"`
			QuotaGb  int    `json:"quotaGb"`
		} `json:"volume"`
	}
	_ = json.Unmarshal(raw, &out)
	fmt.Printf("Created portable volume %s (%s · %s · %d GiB max)\n", out.Volume.ID, out.Volume.Name, out.Volume.Provider, out.Volume.QuotaGb)
	fmt.Printf("Attach to any rental: lmx compute launch <machineId> --volume %s --wait\n", out.Volume.ID)
	return nil
}

func handleComputeVolumeDownload(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute volume download needs your LocalMaxxing API key.")
	}
	volID := positional(args, 3)
	if volID == "" {
		return cliError{"missing_argument", "Usage: lmx compute volume download <volumeId> [outputPath.tar.gz]", nil, nil}
	}
	parsed, err := fetchJSON("GET", apiURL(args)+"/api/compute/volumes/"+url.PathEscape(volID)+"/download", key, nil)
	if err != nil {
		return err
	}
	raw, _ := json.Marshal(parsed)
	var meta struct {
		VolumeID    string `json:"volumeId"`
		Filename    string `json:"filename"`
		SizeBytes   int64  `json:"sizeBytes"`
		SHA256      string `json:"sha256"`
		DownloadURL string `json:"downloadUrl"`
	}
	_ = json.Unmarshal(raw, &meta)
	outPath := firstNonEmpty(positional(args, 4), opt(args, "path"), meta.Filename, volID+".tar.gz")

	ctx, cancel := context.WithTimeout(context.Background(), computeVolumeTransferMaxSec*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, meta.DownloadURL, nil)
	if err != nil {
		return err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("download volume archive: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return fmt.Errorf("download HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(b)))
	}

	if dir := filepath.Dir(outPath); dir != "" && dir != "." {
		_ = os.MkdirAll(dir, 0o755)
	}
	f, err := os.Create(outPath)
	if err != nil {
		return err
	}
	hasher := sha256.New()
	written, copyErr := io.Copy(io.MultiWriter(f, hasher), resp.Body)
	_ = f.Close()
	if copyErr != nil {
		_ = os.Remove(outPath)
		return copyErr
	}
	gotSha := hex.EncodeToString(hasher.Sum(nil))
	if meta.SHA256 != "" && !strings.EqualFold(gotSha, meta.SHA256) {
		_ = os.Remove(outPath)
		return fmt.Errorf("downloaded archive SHA-256 mismatch (expected %s, got %s)", meta.SHA256, gotSha)
	}
	if hasFlag(args, "json") {
		printJSON(args, map[string]any{
			"volumeId":  volID,
			"path":      outPath,
			"sizeBytes": written,
			"sha256":    gotSha,
		})
		return nil
	}
	fmt.Printf("Downloaded portable volume %s -> %s (%.2f MiB, sha256=%s...)\n", volID, outPath, float64(written)/(1024*1024), gotSha[:12])
	fmt.Printf("Extract anywhere: mkdir -p workspace && tar -xzf %s -C workspace\n", outPath)
	return nil
}

func packLocalDirToTarGz(srcDir string) (tmpPath string, sizeBytes int64, shaHex string, err error) {
	tmpFile, err := os.CreateTemp("", "lmx-vol-push-*.tar.gz")
	if err != nil {
		return "", 0, "", err
	}
	tmpPath = tmpFile.Name()
	hasher := sha256.New()
	cw := &countHashWriter{w: tmpFile, h: hasher}
	gz := gzip.NewWriter(cw)
	tw := tar.NewWriter(gz)

	walkErr := filepath.WalkDir(srcDir, func(path string, d fs.DirEntry, wErr error) error {
		if wErr != nil {
			return wErr
		}
		rel, rErr := filepath.Rel(srcDir, path)
		if rErr != nil || rel == "." {
			return rErr
		}
		info, iErr := d.Info()
		if iErr != nil {
			return iErr
		}
		var linkTarget string
		if info.Mode()&os.ModeSymlink != 0 {
			linkTarget, _ = os.Readlink(path)
		}
		hdr, hErr := tar.FileInfoHeader(info, linkTarget)
		if hErr != nil {
			return hErr
		}
		hdr.Name = filepath.ToSlash(rel)
		if d.IsDir() && !strings.HasSuffix(hdr.Name, "/") {
			hdr.Name += "/"
		}
		if err := tw.WriteHeader(hdr); err != nil {
			return err
		}
		if info.Mode().IsRegular() {
			rf, oErr := os.Open(path)
			if oErr != nil {
				return oErr
			}
			_, cErr := io.Copy(tw, rf)
			_ = rf.Close()
			return cErr
		}
		return nil
	})
	_ = tw.Close()
	_ = gz.Close()
	_ = tmpFile.Close()
	if walkErr != nil {
		_ = os.Remove(tmpPath)
		return "", 0, "", walkErr
	}
	return tmpPath, cw.written, hex.EncodeToString(hasher.Sum(nil)), nil
}

func handleComputeVolumePush(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute volume push needs your LocalMaxxing API key.")
	}
	volID := positional(args, 3)
	srcPath := positional(args, 4)
	if volID == "" || srcPath == "" {
		return cliError{"missing_argument", "Usage: lmx compute volume push <volumeId> <localDirOrTarGz>", nil, nil}
	}
	st, err := os.Stat(srcPath)
	if err != nil {
		return err
	}

	var archivePath string
	var sizeBytes int64
	var shaHex string
	if st.IsDir() {
		tmpP, sz, sh, pErr := packLocalDirToTarGz(srcPath)
		if pErr != nil {
			return fmt.Errorf("pack local directory: %w", pErr)
		}
		defer os.Remove(tmpP)
		archivePath, sizeBytes, shaHex = tmpP, sz, sh
	} else {
		f, oErr := os.Open(srcPath)
		if oErr != nil {
			return oErr
		}
		h := sha256.New()
		n, cErr := io.Copy(h, f)
		_ = f.Close()
		if cErr != nil {
			return cErr
		}
		archivePath, sizeBytes, shaHex = srcPath, n, hex.EncodeToString(h.Sum(nil))
	}

	upRes, err := fetchJSON("POST", apiURL(args)+"/api/compute/volumes/"+url.PathEscape(volID)+"/upload", key, map[string]any{})
	if err != nil {
		return err
	}
	upRaw, _ := json.Marshal(upRes)
	var upMeta struct {
		UploadURL string `json:"uploadUrl"`
		MaxBytes  int64  `json:"maxBytes"`
	}
	_ = json.Unmarshal(upRaw, &upMeta)
	if upMeta.MaxBytes > 0 && sizeBytes > upMeta.MaxBytes {
		return fmt.Errorf("archive size (%d bytes) exceeds volume quota (%d bytes)", sizeBytes, upMeta.MaxBytes)
	}
	if err := uploadFileToPresignedS3(archivePath, sizeBytes, upMeta.UploadURL); err != nil {
		return err
	}
	confirmed, err := fetchJSON("PATCH", apiURL(args)+"/api/compute/volumes/"+url.PathEscape(volID)+"/upload", key, map[string]any{
		"sizeBytes": sizeBytes,
		"sha256":    shaHex,
	})
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, confirmed)
		return nil
	}
	fmt.Printf("Uploaded %s -> portable volume %s (%.2f MiB, sha256=%s...)\n", srcPath, volID, float64(sizeBytes)/(1024*1024), shaHex[:12])
	return nil
}

func handleComputeVolumeSync(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute volume sync needs your LocalMaxxing API key.")
	}
	sessionID := positional(args, 3)
	if sessionID == "" {
		return cliError{"missing_argument", "Usage: lmx compute volume sync <sessionId> [--wait]", nil, nil}
	}
	parsed, err := fetchJSON("POST", apiURL(args)+"/api/compute/sessions/"+url.PathEscape(sessionID)+"/sync-volume", key, map[string]any{})
	if err != nil {
		return err
	}
	raw, _ := json.Marshal(parsed)
	var queued struct {
		VolumeID string `json:"volumeId"`
	}
	_ = json.Unmarshal(raw, &queued)

	if hasFlag(args, "wait") && queued.VolumeID != "" {
		deadline := time.Now().Add(120 * time.Second)
		for time.Now().Before(deadline) {
			time.Sleep(1500 * time.Millisecond)
			vRes, vErr := fetchJSON("GET", apiURL(args)+"/api/compute/volumes/"+url.PathEscape(queued.VolumeID), key, nil)
			if vErr != nil {
				continue
			}
			vRaw, _ := json.Marshal(vRes)
			var vOut struct {
				Volume struct {
					PendingSync   bool   `json:"pendingSync"`
					LastSyncError string `json:"lastSyncError"`
				} `json:"volume"`
			}
			_ = json.Unmarshal(vRaw, &vOut)
			if !vOut.Volume.PendingSync {
				if vOut.Volume.LastSyncError != "" {
					return fmt.Errorf("live volume sync failed: %s", vOut.Volume.LastSyncError)
				}
				parsed = vRes
				break
			}
		}
	}

	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	fmt.Printf("Live volume checkpoint synced for session %s (volume %s).\n", sessionID, queued.VolumeID)
	return nil
}

func handleComputeVolumeDelete(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute volume rm needs your LocalMaxxing API key.")
	}
	volID := positional(args, 3)
	if volID == "" {
		return cliError{"missing_argument", "Usage: lmx compute volume rm <volumeId>", nil, nil}
	}
	parsed, err := fetchJSON("DELETE", apiURL(args)+"/api/compute/volumes/"+url.PathEscape(volID), key, nil)
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	fmt.Printf("Deleted portable volume %s.\n", volID)
	return nil
}
