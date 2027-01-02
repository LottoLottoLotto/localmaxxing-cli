package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/klauspost/pgzip"
)

// Content-addressed 16 MiB chunked delta volume transfers: unchanged chunks already stored in R2
// upload 0 bytes on stop/checkpoint, and blobs cached locally on the host restore in 0 network bytes.

const deltaChunkBytes = 16 * 1024 * 1024

var errDeltaUnsupported = errors.New("delta volume endpoint unsupported on server")

type volumeDeltaEntry struct {
	Path     string   `json:"path"`
	Type     string   `json:"type"` // dir, file, symlink, fifo
	Mode     int64    `json:"mode"`
	UID      int      `json:"uid"`
	GID      int      `json:"gid"`
	Mtime    int64    `json:"mtime"`
	Size     int64    `json:"size,omitempty"`
	Linkname string   `json:"linkname,omitempty"`
	Chunks   []string `json:"chunks,omitempty"`
}

type volumeDeltaManifest struct {
	Version int                `json:"version"`
	Entries []volumeDeltaEntry `json:"entries"`
	Blobs   map[string]int64   `json:"blobs"`
}

type computeVolumeDeltaRestoreSpec struct {
	Manifest     volumeDeltaManifest `json:"manifest"`
	DownloadURLs map[string]string   `json:"downloadUrls"`
}

type volumeDeltaSaved struct {
	SizeBytes       int64
	UploadedBlobs   int
	UploadedBytes   int64
	ReusedBlobs     int
	SHA256          string
}

func hostVolumeBlobCacheDir() string {
	if xdg := strings.TrimSpace(os.Getenv("XDG_CACHE_HOME")); xdg != "" {
		p := filepath.Join(xdg, "localmaxxing", "volume-blobs")
		if os.MkdirAll(p, 0o700) == nil {
			return p
		}
	}
	if dir, err := os.UserCacheDir(); err == nil && dir != "" {
		p := filepath.Join(dir, "localmaxxing", "volume-blobs")
		if os.MkdirAll(p, 0o700) == nil {
			return p
		}
	}
	p := filepath.Join(os.TempDir(), "lmx-volume-blobs")
	_ = os.MkdirAll(p, 0o700)
	return p
}

func cleanArchiveRelPath(raw string) (string, bool) {
	p := strings.TrimPrefix(strings.TrimSpace(raw), "./")
	p = strings.TrimPrefix(p, "/")
	if p == "" || p == "." {
		return "", false
	}
	cleaned := path.Clean(p)
	if cleaned == "." || cleaned == ".." || strings.HasPrefix(cleaned, "../") {
		return "", false
	}
	if cleaned == "lost+found" || strings.HasPrefix(cleaned, "lost+found/") {
		return "", false
	}
	return cleaned, true
}

func compressChunkPgzip(raw []byte) ([]byte, error) {
	var buf bytes.Buffer
	gz, err := pgzip.NewWriterLevel(&buf, pgzip.BestSpeed)
	if err != nil {
		return nil, err
	}
	if _, err := gz.Write(raw); err != nil {
		_ = gz.Close()
		return nil, err
	}
	if err := gz.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func cacheCompressedBlob(hash string, compressed []byte) string {
	cacheDir := hostVolumeBlobCacheDir()
	dst := filepath.Join(cacheDir, hash+".gz")
	if st, err := os.Stat(dst); err == nil && st.Size() == int64(len(compressed)) {
		return dst
	}
	tmp := fmt.Sprintf("%s.tmp.%d", dst, os.Getpid())
	if os.WriteFile(tmp, compressed, 0o600) == nil {
		if os.Rename(tmp, dst) == nil {
			return dst
		}
		_ = os.Remove(tmp)
	}
	return ""
}

// readVerifiedCachedBlob reads and decompresses a locally cached `.gz` chunk and verifies its SHA-256.
func readVerifiedCachedBlob(hash string) ([]byte, bool) {
	p := filepath.Join(hostVolumeBlobCacheDir(), hash+".gz")
	f, err := os.Open(p)
	if err != nil {
		return nil, false
	}
	defer f.Close()
	gr, err := gzip.NewReader(f)
	if err != nil {
		return nil, false
	}
	raw, err := io.ReadAll(gr)
	_ = gr.Close()
	if err != nil {
		return nil, false
	}
	sum := sha256.Sum256(raw)
	if hex.EncodeToString(sum[:]) != hash {
		_ = os.Remove(p)
		return nil, false
	}
	return raw, true
}

// saveTarStreamDelta reads a tar stream, deduplicates 16 MiB chunks against the volume's existing R2 blobs,
// uploads ONLY new/changed chunks in parallel, and commits the updated delta manifest.
func saveTarStreamDelta(
	ctx context.Context,
	uploader volumeUploader, // uploader.endpoint ends with /upload; delta uses /delta
	tarStream io.Reader,
) (volumeDeltaSaved, error) {
	deltaEndpoint := strings.TrimSuffix(uploader.endpoint, "/upload") + "/delta"
	deltaUploader := uploader
	deltaUploader.endpoint = deltaEndpoint

	tr := tar.NewReader(tarStream)
	var entries []volumeDeltaEntry
	uniqueOrder := []string{}
	blobFiles := map[string]string{} // hash -> local .gz path
	blobSizes := map[string]int64{}  // hash -> compressed size

	buf := make([]byte, deltaChunkBytes)
	var totalRaw int64
	for {
		hdr, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return volumeDeltaSaved{}, err
		}
		rel, ok := cleanArchiveRelPath(hdr.Name)
		if !ok {
			continue
		}
		entry := volumeDeltaEntry{
			Path:  rel,
			Mode:  hdr.Mode & 0o7777,
			UID:   hdr.Uid,
			GID:   hdr.Gid,
			Mtime: hdr.ModTime.Unix(),
		}
		switch hdr.Typeflag {
		case tar.TypeDir:
			entry.Type = "dir"
		case tar.TypeSymlink:
			entry.Type = "symlink"
			entry.Linkname = hdr.Linkname
		case tar.TypeFifo:
			entry.Type = "fifo"
		case tar.TypeReg, tar.TypeRegA:
			entry.Type = "file"
			entry.Size = hdr.Size
			var chunks []string
			for {
				n, rErr := io.ReadFull(tr, buf)
				if n > 0 {
					totalRaw += int64(n)
					if uploader.progress != nil {
						uploader.progress.raw.Store(totalRaw)
					}
					sum := sha256.Sum256(buf[:n])
					h := hex.EncodeToString(sum[:])
					chunks = append(chunks, h)
					if _, seen := blobSizes[h]; !seen {
						comp, cErr := compressChunkPgzip(buf[:n])
						if cErr != nil {
							return volumeDeltaSaved{}, cErr
						}
						cachedPath := cacheCompressedBlob(h, comp)
						if cachedPath == "" {
							tmpF, tErr := os.CreateTemp("", "lmx-delta-*.gz")
							if tErr != nil {
								return volumeDeltaSaved{}, tErr
							}
							_, _ = tmpF.Write(comp)
							_ = tmpF.Close()
							cachedPath = tmpF.Name()
							defer os.Remove(cachedPath)
						}
						blobFiles[h] = cachedPath
						blobSizes[h] = int64(len(comp))
						uniqueOrder = append(uniqueOrder, h)
					}
				}
				if errors.Is(rErr, io.EOF) || errors.Is(rErr, io.ErrUnexpectedEOF) {
					break
				}
				if rErr != nil {
					return volumeDeltaSaved{}, rErr
				}
			}
			entry.Chunks = chunks
		default:
			// Unix domain sockets and device nodes cannot be archived across pods; skip cleanly.
			continue
		}
		entries = append(entries, entry)
	}

	var begun struct {
		VolumeID      string            `json:"volumeId"`
		MaxBytes      int64             `json:"maxBytes"`
		ExistingBytes int64             `json:"existingBytes"`
		UploadURLs    map[string]string `json:"uploadUrls"`
	}
	if err := deltaUploader.call(ctx, http.MethodPost, "", map[string]any{"chunks": uniqueOrder}, &begun); err != nil {
		if status, _ := volumeRefusal(err); status == http.StatusNotFound || status == http.StatusMethodNotAllowed {
			return volumeDeltaSaved{}, errDeltaUnsupported
		}
		return volumeDeltaSaved{}, err
	}

	var totalNeededBytes int64
	for _, h := range uniqueOrder {
		if _, need := begun.UploadURLs[h]; need {
			totalNeededBytes += blobSizes[h]
		}
	}
	if uploader.progress != nil {
		uploader.progress.restart()
		uploader.progress.size.Store(max(1, totalNeededBytes))
	}

	// Upload only missing/changed chunks in parallel (4 workers over HTTP/1.1).
	sending, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	sem := make(chan struct{}, volumePartsInFlight)
	var wg sync.WaitGroup
	uploadedSizes := map[string]int64{}
	var mu sync.Mutex

	for h, putURL := range begun.UploadURLs {
		h, putURL := h, putURL
		gzPath := blobFiles[h]
		gzSize := blobSizes[h]
		wg.Add(1)
		go func() {
			defer wg.Done()
			select {
			case sem <- struct{}{}:
				defer func() { <-sem }()
			case <-sending.Done():
				return
			}
			err := deltaUploader.retry(sending, func() error {
				rawGz, rErr := os.ReadFile(gzPath)
				if rErr != nil {
					return rErr
				}
				putCtx, putCancel := context.WithCancelCause(sending)
				defer putCancel(nil)
				stalled := time.AfterFunc(volumePartStall, func() { putCancel(errors.New("no progress")) })
				defer stalled.Stop()

				var reader io.Reader = bytes.NewReader(rawGz)
				var counted *watchedReader
				if uploader.progress != nil {
					counted = &watchedReader{Reader: reader, timer: stalled, sent: &uploader.progress.sent}
					reader = counted
				}
				stored := false
				defer func() {
					if !stored && counted != nil {
						uploader.progress.sent.Add(-counted.read.Load())
					}
				}()
				req, reqErr := http.NewRequestWithContext(putCtx, http.MethodPut, putURL, reader)
				if reqErr != nil {
					return reqErr
				}
				req.ContentLength = int64(len(rawGz))
				req.Header.Set("Content-Type", "application/gzip")
				resp, doErr := volumeUploadClient.Do(req)
				if doErr != nil {
					return withoutURL(doErr)
				}
				defer resp.Body.Close()
				ans, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
				if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusCreated {
					return fmt.Errorf("upload blob %s: HTTP %d: %s", h[:12], resp.StatusCode, strings.TrimSpace(string(ans)))
				}
				stored = true
				return nil
			})
			if err != nil {
				cancel(err)
				return
			}
			mu.Lock()
			uploadedSizes[h] = gzSize
			mu.Unlock()
		}()
	}
	wg.Wait()
	if err := context.Cause(sending); err != nil {
		return volumeDeltaSaved{}, err
	}

	var committed struct {
		Volume struct {
			SizeBytes int64  `json:"sizeBytes"`
			SHA256    string `json:"sha256"`
		} `json:"volume"`
	}
	if err := deltaUploader.call(ctx, http.MethodPatch, "", map[string]any{
		"entries":       entries,
		"uploadedBlobs": uploadedSizes,
	}, &committed); err != nil {
		if _, code := volumeRefusal(err); code == "volume_quota_exceeded" {
			return volumeDeltaSaved{}, volumeTooLargeError{atLeast: totalNeededBytes, message: err.Error()}
		}
		return volumeDeltaSaved{}, err
	}

	return volumeDeltaSaved{
		SizeBytes:     committed.Volume.SizeBytes,
		UploadedBlobs: len(uploadedSizes),
		UploadedBytes: totalNeededBytes,
		ReusedBlobs:   len(uniqueOrder) - len(uploadedSizes),
		SHA256:        committed.Volume.SHA256,
	}, nil
}

// fetchVerifiedDeltaBlob returns uncompressed chunk bytes (from local host cache or presigned GET URL).
func fetchVerifiedDeltaBlob(ctx context.Context, hash, getURL string, progress *transferProgress) ([]byte, bool, error) {
	if raw, ok := readVerifiedCachedBlob(hash); ok {
		return raw, true, nil
	}
	if getURL == "" {
		return nil, false, fmt.Errorf("missing download URL for chunk %s", hash[:12])
	}
	var compressed []byte
	var lastErr error
	for attempt := 0; attempt < 5; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return nil, false, ctx.Err()
			case <-time.After(time.Duration(attempt) * time.Second):
			}
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, getURL, nil)
		if err != nil {
			return nil, false, err
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			lastErr = withoutURL(err)
			continue
		}
		data, rErr := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if rErr != nil {
			lastErr = withoutURL(rErr)
			continue
		}
		if resp.StatusCode != http.StatusOK {
			lastErr = fmt.Errorf("blob %s HTTP %d", hash[:12], resp.StatusCode)
			if resp.StatusCode < 500 && resp.StatusCode != http.StatusTooManyRequests {
				return nil, false, lastErr
			}
			continue
		}
		compressed = data
		lastErr = nil
		break
	}
	if lastErr != nil {
		return nil, false, lastErr
	}
	if progress != nil {
		progress.sent.Add(int64(len(compressed)))
	}
	gr, err := gzip.NewReader(bytes.NewReader(compressed))
	if err != nil {
		return nil, false, fmt.Errorf("decompress chunk %s: %w", hash[:12], err)
	}
	raw, err := io.ReadAll(gr)
	_ = gr.Close()
	if err != nil {
		return nil, false, fmt.Errorf("decompress chunk %s: %w", hash[:12], err)
	}
	sum := sha256.Sum256(raw)
	if got := hex.EncodeToString(sum[:]); got != hash {
		return nil, false, fmt.Errorf("chunk integrity mismatch (got %s, want %s)", got[:12], hash[:12])
	}
	cacheCompressedBlob(hash, compressed)
	return raw, false, nil
}

// writeManifestAsTar streams a reconstructed POSIX tar archive from a delta manifest into `dst`.
func writeManifestAsTar(ctx context.Context, spec *computeVolumeDeltaRestoreSpec, dst io.Writer, progress *transferProgress) (cachedBlobs, fetchedBlobs int, err error) {
	// Pre-fetch missing blobs in parallel into the local host blob cache so tar streaming is sequential & fast.
	var missing []string
	var missingBytes int64
	seen := map[string]bool{}
	for _, e := range spec.Manifest.Entries {
		for _, h := range e.Chunks {
			if seen[h] {
				continue
			}
			seen[h] = true
			if _, ok := readVerifiedCachedBlob(h); ok {
				cachedBlobs++
			} else {
				missing = append(missing, h)
				missingBytes += spec.Manifest.Blobs[h]
			}
		}
	}
	if progress != nil {
		progress.restart()
		progress.size.Store(max(1, missingBytes))
	}

	fetching, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	sem := make(chan struct{}, volumePartsInFlight)
	var wg sync.WaitGroup
	for _, h := range missing {
		h := h
		u := spec.DownloadURLs[h]
		wg.Add(1)
		go func() {
			defer wg.Done()
			select {
			case sem <- struct{}{}:
				defer func() { <-sem }()
			case <-fetching.Done():
				return
			}
			if _, _, fErr := fetchVerifiedDeltaBlob(fetching, h, u, progress); fErr != nil {
				cancel(fErr)
			}
		}()
	}
	wg.Wait()
	if cErr := context.Cause(fetching); cErr != nil {
		return cachedBlobs, 0, cErr
	}
	fetchedBlobs = len(missing)

	tw := tar.NewWriter(dst)
	for _, e := range spec.Manifest.Entries {
		rel, ok := cleanArchiveRelPath(e.Path)
		if !ok {
			continue
		}
		hdr := &tar.Header{
			Name:    rel,
			Mode:    e.Mode,
			Uid:     e.UID,
			Gid:     e.GID,
			ModTime: time.Unix(e.Mtime, 0),
			Format:  tar.FormatPAX,
		}
		switch e.Type {
		case "dir":
			hdr.Typeflag = tar.TypeDir
			if !strings.HasSuffix(hdr.Name, "/") {
				hdr.Name += "/"
			}
			if err := tw.WriteHeader(hdr); err != nil {
				return cachedBlobs, fetchedBlobs, err
			}
		case "symlink":
			hdr.Typeflag = tar.TypeSymlink
			hdr.Linkname = e.Linkname
			if err := tw.WriteHeader(hdr); err != nil {
				return cachedBlobs, fetchedBlobs, err
			}
		case "fifo":
			hdr.Typeflag = tar.TypeFifo
			if err := tw.WriteHeader(hdr); err != nil {
				return cachedBlobs, fetchedBlobs, err
			}
		case "file":
			hdr.Typeflag = tar.TypeReg
			hdr.Size = e.Size
			if err := tw.WriteHeader(hdr); err != nil {
				return cachedBlobs, fetchedBlobs, err
			}
			var written int64
			for _, h := range e.Chunks {
				raw, _, bErr := fetchVerifiedDeltaBlob(ctx, h, spec.DownloadURLs[h], nil)
				if bErr != nil {
					return cachedBlobs, fetchedBlobs, bErr
				}
				if _, wErr := tw.Write(raw); wErr != nil {
					return cachedBlobs, fetchedBlobs, wErr
				}
				written += int64(len(raw))
			}
			if written != e.Size {
				return cachedBlobs, fetchedBlobs, fmt.Errorf("restored file %s size %d != manifest %d", rel, written, e.Size)
			}
		}
	}
	return cachedBlobs, fetchedBlobs, tw.Close()
}

func restoreWorkspaceDelta(ctx context.Context, image, sessionID string, spec *computeVolumeDeltaRestoreSpec, progress *transferProgress) error {
	name := "lmx-restore-" + sessionID + "-" + randomHex16()[:8]
	var tarCmd *exec.Cmd
	if wsDir := tartExistingWorkspaceMountDir(sessionID); wsDir != "" {
		tarCmd = exec.Command("tar", "-xf", "-", "-C", wsDir)
	} else {
		tarCmd = exec.Command("docker", volumeTarArgs(name, image, sessionID, "rw", []string{"CHOWN", "DAC_OVERRIDE", "FOWNER"}, "-xf", "-", "-C", "/workspace")...)
	}
	var stderr bytes.Buffer
	tarCmd.Stderr = &stderr
	stdin, err := tarCmd.StdinPipe()
	if err != nil {
		return err
	}
	if err := tarCmd.Start(); err != nil {
		return fmt.Errorf("unpack delta volume: %w", err)
	}
	cached, fetched, writeErr := writeManifestAsTar(ctx, spec, &tarInput{stdin}, progress)
	_ = stdin.Close()
	tarErr := tarCmd.Wait()
	if writeErr != nil {
		return writeErr
	}
	if tarErr != nil {
		return fmt.Errorf("unpack delta volume into /workspace: %w (%s)", tarErr, lastBytes(stderr.String(), 300))
	}
	fmt.Printf("[volume] delta restored (%d cached blobs, %d downloaded blobs)\n", cached, fetched)
	return nil
}

func exportDeltaVolumeToTarGz(ctx context.Context, spec *computeVolumeDeltaRestoreSpec, destPath string, progress *transferProgress) (int64, error) {
	if err := os.MkdirAll(filepath.Dir(destPath), 0o755); err != nil {
		return 0, err
	}
	tmpPath := destPath + ".part"
	f, err := os.OpenFile(tmpPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return 0, err
	}
	gz, err := pgzip.NewWriterLevel(f, pgzip.BestSpeed)
	if err != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return 0, err
	}
	_, _, wErr := writeManifestAsTar(ctx, spec, gz, progress)
	cErr := gz.Close()
	fErr := f.Close()
	if wErr != nil || cErr != nil || fErr != nil {
		_ = os.Remove(tmpPath)
		if wErr != nil {
			return 0, wErr
		}
		if cErr != nil {
			return 0, cErr
		}
		return 0, fErr
	}
	st, err := os.Stat(tmpPath)
	if err != nil {
		_ = os.Remove(tmpPath)
		return 0, err
	}
	if err := os.Rename(tmpPath, destPath); err != nil {
		_ = os.Remove(tmpPath)
		return 0, err
	}
	return st.Size(), nil
}

// pushLocalDirDelta streams a local directory as a tar stream into saveTarStreamDelta.
func pushLocalDirDelta(ctx context.Context, uploader volumeUploader, srcDir string) (volumeDeltaSaved, error) {
	pr, pw := io.Pipe()
	go func() {
		tw := tar.NewWriter(pw)
		walkErr := filepath.WalkDir(srcDir, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			rel, err := filepath.Rel(srcDir, p)
			if err != nil {
				return err
			}
			rel = filepath.ToSlash(rel)
			if rel == "." || rel == "" {
				return nil
			}
			info, err := os.Lstat(p)
			if err != nil {
				return err
			}
			var linkTarget string
			if info.Mode()&os.ModeSymlink != 0 {
				linkTarget, err = os.Readlink(p)
				if err != nil {
					return err
				}
			}
			hdr, err := tar.FileInfoHeader(info, linkTarget)
			if err != nil {
				return err
			}
			hdr.Name = rel
			if info.IsDir() && !strings.HasSuffix(hdr.Name, "/") {
				hdr.Name += "/"
			}
			if err := tw.WriteHeader(hdr); err != nil {
				return err
			}
			if info.Mode().IsRegular() {
				f, err := os.Open(p)
				if err != nil {
					return err
				}
				_, cErr := io.Copy(tw, f)
				_ = f.Close()
				if cErr != nil {
					return cErr
				}
			}
			return nil
		})
		if closeErr := tw.Close(); walkErr == nil {
			walkErr = closeErr
		}
		pw.CloseWithError(walkErr)
	}()
	return saveTarStreamDelta(ctx, uploader, pr)
}

func parseDeltaRestoreSpec(raw any) *computeVolumeDeltaRestoreSpec {
	obj := asObject(raw)
	if obj == nil {
		return nil
	}
	b, err := json.Marshal(obj)
	if err != nil {
		return nil
	}
	var out computeVolumeDeltaRestoreSpec
	if json.Unmarshal(b, &out) != nil || out.Manifest.Version != 1 {
		return nil
	}
	return &out
}
