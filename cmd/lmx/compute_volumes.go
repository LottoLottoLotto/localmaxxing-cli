package main

import (
	"archive/tar"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

type computeVolumeRestoreSpec struct {
	VolumeID     string
	DownloadURL  string
	SHA256       string
	SizeBytes    int64
	Error        string
	DeltaRestore *computeVolumeDeltaRestoreSpec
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
	deltaRaw := obj["delta"]
	if deltaRaw == nil {
		deltaRaw = obj["deltaRestore"]
	}
	return &computeVolumeRestoreSpec{
		VolumeID:     vid,
		DownloadURL:  computeStringField(obj, "downloadUrl"),
		SHA256:       strings.ToLower(strings.TrimSpace(computeStringField(obj, "sha256"))),
		SizeBytes:    sz,
		Error:        computeStringField(obj, "error"),
		DeltaRestore: parseDeltaRestoreSpec(deltaRaw),
	}
}

// ─── Renter / Agent CLI: `lmx compute volume <ls|create|download|push|sync|resize|rm>` ───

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
	case "resize":
		return handleComputeVolumeResize(args)
	case "rm", "delete", "remove":
		return handleComputeVolumeDelete(args)
	case "migrate", "clone", "copy":
		return handleComputeVolumeMigrate(args)
	}
	return cliError{
		"unknown_subcommand",
		"Unknown compute volume subcommand: " + sub,
		[]string{"Use: lmx compute volume ls | create | download | push | migrate | sync | resize | rm"},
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
		Delta       any    `json:"delta"`
	}
	_ = json.Unmarshal(raw, &meta)
	outPath := firstNonEmpty(positional(args, 4), opt(args, "path"), opt(args, "out"), meta.Filename, volID+".tar.gz")

	if deltaSpec := parseDeltaRestoreSpec(meta.Delta); deltaSpec != nil {
		progress := newTransferProgress("restore")
		progress.size.Store(meta.SizeBytes)
		stopPrinting := printTransfer(args, progress)
		written, dErr := exportDeltaVolumeToTarGz(context.Background(), deltaSpec, outPath, progress)
		stopPrinting()
		if dErr != nil {
			return dErr
		}
		if hasFlag(args, "json") {
			printJSON(args, map[string]any{"volumeId": volID, "path": outPath, "sizeBytes": written, "sha256": meta.SHA256})
			return nil
		}
		if !hasFlag(args, "quiet") {
			fmt.Printf("Downloaded portable volume %s -> %s (%.2f MiB)\n", volID, outPath, float64(written)/(1024*1024))
			fmt.Printf("Extract anywhere: mkdir -p workspace && tar -xzf %s -C workspace\n", outPath)
		}
		return nil
	}

	if dir := filepath.Dir(outPath); dir != "" && dir != "." {
		_ = os.MkdirAll(dir, 0o755)
	}
	f, err := os.Create(outPath)
	if err != nil {
		return err
	}
	hasher := sha256.New()
	download := openVolumeDownload(context.Background(), meta.DownloadURL, meta.SizeBytes)
	progress := newTransferProgress("restore")
	progress.size.Store(meta.SizeBytes)
	download.progress = progress
	stopPrinting := printTransfer(args, progress)
	written, copyErr := io.Copy(io.MultiWriter(f, hasher), download)
	stopPrinting()
	_ = download.Close()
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
	if !hasFlag(args, "quiet") {
		fmt.Printf("Downloaded portable volume %s -> %s (%.2f MiB, sha256=%s...)\n", volID, outPath, float64(written)/(1024*1024), gotSha[:12])
		fmt.Printf("Extract anywhere: mkdir -p workspace && tar -xzf %s -C workspace\n", outPath)
	}
	return nil
}

// writeDirArchive writes a directory to w as .tar.
func writeDirArchive(w io.Writer, srcDir string) error {
	tw := tar.NewWriter(w)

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
	return errors.Join(walkErr, tw.Close())
}

func dirBytes(dir string) (total int64) {
	_ = filepath.WalkDir(dir, func(_ string, entry fs.DirEntry, err error) error {
		if err == nil && entry.Type().IsRegular() {
			if info, err := entry.Info(); err == nil {
				total += info.Size()
			}
		}
		return nil
	})
	return total
}

// printTransfer prints the progress of a transfer this process makes, until the returned function is called.
func printTransfer(args cliArgs, progress *transferProgress) (stop func()) {
	done := make(chan struct{})
	finished := make(chan struct{})
	printer := transferPrinter{json: hasFlag(args, "json"), printed: time.Now()}
	go func() {
		defer close(finished)
		ticker := time.NewTicker(time.Second)
		defer ticker.Stop()
		for {
			select {
			case <-done:
				return
			case now := <-ticker.C:
				report := progress.report(now)
				printer.print(&report)
			}
		}
	}()
	return func() { close(done); <-finished }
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

	progress := newTransferProgress("save")
	uploader := volumeUploader{
		endpoint:   apiURL(args) + "/api/compute/volumes/" + url.PathEscape(volID) + "/upload",
		apiKey:     key,
		stallLimit: volumeStallLimit,
		progress:   progress,
		onRetry:    func(err error) { fmt.Fprintf(os.Stderr, "[volume] %v; trying again\n", err) },
	}
	if st.IsDir() {
		progress.rawTotal.Store(dirBytes(srcPath))
		stopPrinting := printTransfer(args, progress)
		deltaSaved, deltaErr := pushLocalDirDelta(context.Background(), uploader, srcPath)
		stopPrinting()
		if deltaErr == nil {
			if hasFlag(args, "json") {
				printJSON(args, map[string]any{
					"volumeId":      volID,
					"sizeBytes":     deltaSaved.SizeBytes,
					"uploadedBlobs": deltaSaved.UploadedBlobs,
					"uploadedBytes": deltaSaved.UploadedBytes,
					"reusedBlobs":   deltaSaved.ReusedBlobs,
					"sha256":        deltaSaved.SHA256,
				})
				return nil
			}
			if !hasFlag(args, "quiet") {
				fmt.Printf("Uploaded %s -> portable volume %s (%.2f MiB stored; %d new chunk(s) = %.2f MiB sent, %d reused)\n",
					srcPath, volID, float64(deltaSaved.SizeBytes)/(1024*1024), deltaSaved.UploadedBlobs, float64(deltaSaved.UploadedBytes)/(1024*1024), deltaSaved.ReusedBlobs)
			}
			return nil
		}
		if !errors.Is(deltaErr, errDeltaUnsupported) {
			return deltaErr
		}
		progress = newTransferProgress("save")
	}

	var archive io.Reader
	var minBytes int64
	if st.IsDir() {
		packed, pipe := io.Pipe()
		defer packed.Close()
		go func() { pipe.CloseWithError(writeDirArchive(pipe, srcPath)) }()
		progress.rawTotal.Store(dirBytes(srcPath))
		compressed, _ := gzipReader(&countingReader{packed, &progress.raw})
		defer compressed.Close()
		archive = compressed
	} else {
		f, oErr := os.Open(srcPath)
		if oErr != nil {
			return oErr
		}
		defer f.Close()
		archive, minBytes = f, st.Size()
		progress.size.Store(st.Size())
	}
	uploader.progress = progress
	stopPrinting := printTransfer(args, progress)
	stored, err := uploader.upload(context.Background(), archive, minBytes)
	stopPrinting()
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, map[string]any{"volumeId": volID, "sizeBytes": stored.SizeBytes, "sha256": stored.SHA256})
		return nil
	}
	if !hasFlag(args, "quiet") {
		fmt.Printf("Uploaded %s -> portable volume %s (%.2f MiB, sha256=%s...)\n", srcPath, volID, float64(stored.SizeBytes)/(1024*1024), stored.SHA256[:12])
	}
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
		deadline := time.Now().Add(volumeWaitLimit(args))
		printer := transferPrinter{json: hasFlag(args, "json")}
		for {
			if time.Now().After(deadline) {
				return cliError{"wait_timeout", "the checkpoint is still being saved", []string{"See: lmx compute volume ls", "Wait longer with --wait-timeout SECONDS."}, nil}
			}
			time.Sleep(1500 * time.Millisecond)
			if session, err := fetchJSON("GET", apiURL(args)+"/api/compute/sessions/"+url.PathEscape(sessionID), key, nil); err == nil {
				raw, _ := json.Marshal(session)
				var out struct {
					Session struct {
						Transfer *transferReport `json:"transfer"`
					} `json:"session"`
				}
				_ = json.Unmarshal(raw, &out)
				printer.print(out.Session.Transfer)
			}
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
	if !hasFlag(args, "wait") {
		fmt.Printf("Checkpoint of session %s to volume %s requested; its host saves it now.\n", sessionID, queued.VolumeID)
		return nil
	}
	fmt.Printf("Live volume checkpoint synced for session %s (volume %s).\n", sessionID, queued.VolumeID)
	return nil
}

// volumeWaitLimit is how long --wait waits for a volume to be saved or restored.
func volumeWaitLimit(args cliArgs) time.Duration {
	if seconds, err := strconv.Atoi(opt(args, "wait-timeout")); err == nil && seconds > 0 {
		return time.Duration(seconds) * time.Second
	}
	return 24 * time.Hour
}

func handleComputeVolumeResize(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute volume resize needs your LocalMaxxing API key.")
	}
	volID := positional(args, 3)
	quota, err := strconv.Atoi(opt(args, "quota-gb"))
	if volID == "" || err != nil || quota < 1 || quota > 500 {
		return cliError{"invalid_argument", "Usage: lmx compute volume resize <volumeId> --quota-gb 1-500", nil, nil}
	}
	parsed, err := fetchJSON("PATCH", apiURL(args)+"/api/compute/volumes/"+url.PathEscape(volID), key, map[string]any{"quotaGb": quota})
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	fmt.Printf("Volume %s now takes up to %d GiB.\n", volID, quota)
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

// handleComputeVolumeMigrate streams a volume from one storage backend to another (e.g. MANAGED Hetzner S3 ->
// off-site BYO_S3 bucket, or off-site BYO_S3 -> MANAGED) with SHA-256 verification and optional --delete-source.
func handleComputeVolumeMigrate(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute volume migrate needs your LocalMaxxing API key.")
	}
	srcID := positional(args, 3)
	dstID := positional(args, 4)
	if srcID == "" || dstID == "" || srcID == dstID {
		return cliError{"missing_argument", "Usage: lmx compute volume migrate <srcVolumeId> <dstVolumeId> [--delete-source]", nil, nil}
	}

	tmpDir, err := os.MkdirTemp("", "lmx-vol-migrate-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmpDir)

	tarPath := filepath.Join(tmpDir, "migrated.tar.gz")
	extractDir := filepath.Join(tmpDir, "extracted")
	if err := os.MkdirAll(extractDir, 0o700); err != nil {
		return err
	}

	dlArgs := cliArgs{
		positional:   []string{"compute", "volume", "download", srcID, tarPath},
		opts:         map[string]string{"api-url": apiURL(args), "api-key": key},
		flags:        map[string]bool{"quiet": true, "json": hasFlag(args, "json")},
		provided:     map[string]bool{},
		repeated:     map[string][]string{},
		jsonPrinted:  new(bool),
		jsonFallback: new(any),
	}
	if hasFlag(args, "json") {
		// Suppress intermediate JSON prints during composite migrate.
		dlArgs.flags["json"] = false
	}
	if err := handleComputeVolumeDownload(dlArgs); err != nil {
		return fmt.Errorf("download source volume %s: %w", srcID, err)
	}

	// Unpack into clean staging directory so destination receives deduplicated 16 MiB delta chunks (or .tar.gz fallback).
	tf, err := os.Open(tarPath)
	if err != nil {
		return err
	}
	uzErr := extractTarGzToDir(tf, extractDir)
	_ = tf.Close()

	pushTarget := extractDir
	if uzErr != nil {
		// Fallback to raw .tar.gz push if archive had unusual tar headers.
		pushTarget = tarPath
	}

	pushArgs := cliArgs{
		positional:   []string{"compute", "volume", "push", dstID, pushTarget},
		opts:         map[string]string{"api-url": apiURL(args), "api-key": key},
		flags:        map[string]bool{"quiet": true},
		provided:     map[string]bool{},
		repeated:     map[string][]string{},
		jsonPrinted:  new(bool),
		jsonFallback: new(any),
	}
	if err := handleComputeVolumePush(pushArgs); err != nil {
		return fmt.Errorf("upload destination volume %s: %w", dstID, err)
	}

	deletedSource := false
	if hasFlag(args, "delete-source") {
		if _, dErr := fetchJSON("DELETE", apiURL(args)+"/api/compute/volumes/"+url.PathEscape(srcID), key, nil); dErr != nil {
			return fmt.Errorf("migrated to %s, but deleting source volume %s failed: %w", dstID, srcID, dErr)
		}
		deletedSource = true
	}

	if hasFlag(args, "json") {
		printJSON(args, map[string]any{
			"ok":            true,
			"srcVolumeId":   srcID,
			"dstVolumeId":   dstID,
			"deletedSource": deletedSource,
		})
		return nil
	}
	fmt.Printf("Migrated portable volume %s -> %s (deletedSource=%v)\n", srcID, dstID, deletedSource)
	return nil
}

func extractTarGzToDir(r io.Reader, destDir string) error {
	gz, err := gzip.NewReader(r)
	if err != nil {
		return err
	}
	defer gz.Close()
	absDest, err := filepath.Abs(destDir)
	if err != nil {
		return err
	}
	tr := tar.NewReader(gz)
	for {
		hdr, err := tr.Next()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}
		cleanRel := filepath.Clean(filepath.FromSlash(hdr.Name))
		if cleanRel == "." || cleanRel == "" {
			continue
		}
		target := filepath.Join(absDest, cleanRel)
		if target != absDest && !strings.HasPrefix(target, absDest+string(os.PathSeparator)) {
			return fmt.Errorf("unsafe tar entry path %q", hdr.Name)
		}
		switch hdr.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(target, 0o755); err != nil {
				return err
			}
		case tar.TypeReg, tar.TypeRegA:
			if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
				return err
			}
			mode := fs.FileMode(hdr.Mode) & 0o777
			if mode == 0 {
				mode = 0o644
			}
			out, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode)
			if err != nil {
				return err
			}
			_, cErr := io.Copy(out, tr)
			_ = out.Close()
			if cErr != nil {
				return cErr
			}
		case tar.TypeSymlink:
			linkClean := filepath.Clean(filepath.FromSlash(hdr.Linkname))
			if filepath.IsAbs(linkClean) || strings.HasPrefix(linkClean, "..") {
				continue
			}
			_ = os.MkdirAll(filepath.Dir(target), 0o755)
			_ = os.Remove(target)
			_ = os.Symlink(hdr.Linkname, target)
		}
	}
}
