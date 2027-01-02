package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Portable volumes travel as one .tar.gz, straight between this machine and object storage. Uploads are
// multipart (a single PUT ends at 5 GB) and streamed from tar, so a save needs memory for the parts in flight
// but no disk.

const (
	volumePartsInFlight = 4
	// volumePartStall ends the try of a part that stopped moving. A slow connection is no reason.
	volumePartStall = 2 * time.Minute
	// volumeStallLimit is how long a transfer someone waits for goes without progress before it fails.
	volumeStallLimit = 10 * time.Minute
	volumeRetryMax   = time.Minute
)

// volumeUploadClient speaks HTTP/1.1 only. Over HTTP/2 Hetzner Object Storage takes 64 KiB per round trip,
// which is 0.4 MB/s from another continent.
var volumeUploadClient = &http.Client{Transport: &http.Transport{
	Proxy:               http.ProxyFromEnvironment,
	TLSHandshakeTimeout: 10 * time.Second,
	IdleConnTimeout:     30 * time.Second,
	MaxIdleConnsPerHost: volumePartsInFlight,
	TLSNextProto:        map[string]func(string, *tls.Conn) http.RoundTripper{},
}}

type volumeArchive struct {
	SizeBytes int64
	SHA256    string
}

// volumeUploader uploads archives to one volume, as its owner or, with sessionID, as the host of a session.
type volumeUploader struct {
	endpoint  string // .../api/compute/volumes/<id>/upload
	apiKey    string
	sessionID string
	// stallLimit ends the upload when one request kept failing for that long; 0 never does.
	stallLimit time.Duration
	// progress, if set, follows the upload.
	progress *transferProgress
	// onRetry, if set, hears of every failure that will be tried again.
	onRetry func(error)
}

// volumeTooLargeError is an archive over the volume's quota. Nothing of it is stored.
type volumeTooLargeError struct {
	atLeast int64
	message string
}

func (e volumeTooLargeError) Error() string { return e.message }

// volumeRefusal is the HTTP status and error code of the site turning a request down for good: trying the
// same again would not help. Status 0 is any other error.
func volumeRefusal(err error) (status int, code string) {
	var refused cliError
	if !errors.As(err, &refused) || refused.Code != "api_error" {
		return 0, ""
	}
	status, _ = strconv.Atoi(strings.SplitN(refused.Message, " ", 2)[0])
	if status < 400 || status >= 500 || status == http.StatusRequestTimeout || status == http.StatusTooManyRequests {
		return 0, ""
	}
	return status, computeStringField(asObject(refused.Details), "code")
}

// retry repeats try, with growing pauses, until it succeeds, is refused for good, or stallLimit passes.
func (u volumeUploader) retry(ctx context.Context, try func() error) error {
	started := time.Now()
	for pause := time.Second; ; pause = min(pause*2, volumeRetryMax) {
		err := try()
		if err == nil {
			return nil
		}
		if ctx.Err() != nil {
			return context.Cause(ctx)
		}
		if status, _ := volumeRefusal(err); status != 0 {
			return err
		}
		if u.stallLimit > 0 && time.Since(started) > u.stallLimit {
			return err
		}
		if u.onRetry != nil {
			u.onRetry(err)
		}
		select {
		case <-ctx.Done():
			return context.Cause(ctx)
		case <-time.After(pause):
		}
	}
}

func (u volumeUploader) withSession(body map[string]any) map[string]any {
	if u.sessionID != "" {
		body["sessionId"] = u.sessionID
	}
	return body
}

func (u volumeUploader) call(ctx context.Context, method, path string, body map[string]any, into any) error {
	body = u.withSession(body)
	return u.retry(ctx, func() error {
		answer, err := fetchJSONContext(ctx, method, u.endpoint+path, u.apiKey, body)
		if err != nil || into == nil {
			return err
		}
		raw, err := json.Marshal(answer)
		if err != nil {
			return err
		}
		return json.Unmarshal(raw, into)
	})
}

// upload stores everything archive yields as the volume's new content, which changes only once all of it is
// there. minBytes is what the archive is known to take at least.
func (u volumeUploader) upload(ctx context.Context, archive io.Reader, minBytes int64) (volumeArchive, error) {
	var begun struct {
		UploadID string `json:"uploadId"`
		PartSize int    `json:"partSize"`
		MaxBytes int64  `json:"maxBytes"`
	}
	if err := u.call(ctx, http.MethodPost, "", map[string]any{"minBytes": minBytes}, &begun); err != nil {
		if _, code := volumeRefusal(err); code == "volume_quota_exceeded" {
			return volumeArchive{}, volumeTooLargeError{atLeast: minBytes, message: err.Error()}
		}
		return volumeArchive{}, err
	}
	if begun.UploadID == "" || begun.PartSize <= 0 {
		return volumeArchive{}, errors.New("the site did not start the upload")
	}
	stored, err := u.uploadParts(ctx, archive, begun.UploadID, begun.PartSize, begun.MaxBytes)
	if err != nil {
		// The parts sent so far are kept, and cost, until the upload is given up.
		abortCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 15*time.Second)
		defer cancel()
		_, _ = fetchJSONContext(abortCtx, http.MethodDelete, u.endpoint, u.apiKey, u.withSession(map[string]any{"uploadId": begun.UploadID}))
	}
	return stored, err
}

func (u volumeUploader) uploadParts(ctx context.Context, archive io.Reader, uploadID string, partSize int, maxBytes int64) (volumeArchive, error) {
	sending, stop := context.WithCancelCause(ctx)
	defer stop(nil)

	// Each buffer is a part in flight; they are allocated as the archive turns out to need them.
	buffers := make(chan []byte, volumePartsInFlight)
	for range volumePartsInFlight {
		buffers <- nil
	}
	var (
		workers sync.WaitGroup
		mu      sync.Mutex
		etags   []string
		size    int64
		readErr error
	)
	hash := sha256.New()
	for number := 1; readErr == nil; number++ {
		var buffer []byte
		select {
		case buffer = <-buffers:
		case <-sending.Done():
			workers.Wait()
			return volumeArchive{}, context.Cause(sending)
		}
		if buffer == nil {
			buffer = make([]byte, partSize)
		}
		var n int
		n, readErr = io.ReadFull(archive, buffer)
		if readErr != nil && !errors.Is(readErr, io.EOF) && !errors.Is(readErr, io.ErrUnexpectedEOF) {
			stop(readErr)
			break
		}
		if n == 0 {
			if u.progress != nil {
				u.progress.size.Store(size)
			}
			break
		}
		size += int64(n)
		if u.progress != nil {
			u.progress.packed.Store(size)
			if readErr != nil {
				u.progress.size.Store(size)
			}
		}
		if maxBytes > 0 && size > maxBytes {
			stop(volumeTooLargeError{
				atLeast: size,
				message: fmt.Sprintf("the archive is over the volume's %d GiB; raise it: lmx compute volume resize", maxBytes>>30),
			})
			break
		}
		hash.Write(buffer[:n])
		mu.Lock()
		etags = append(etags, "")
		mu.Unlock()
		workers.Add(1)
		go func() {
			defer workers.Done()
			etag, err := u.uploadPart(sending, uploadID, number, buffer[:n])
			if err != nil {
				stop(err)
				return
			}
			mu.Lock()
			etags[number-1] = etag
			mu.Unlock()
			buffers <- buffer
		}()
	}
	workers.Wait()
	if err := context.Cause(sending); err != nil {
		return volumeArchive{}, err
	}
	if size == 0 {
		return volumeArchive{}, errors.New("the archive is empty")
	}
	stored := volumeArchive{SizeBytes: size, SHA256: hex.EncodeToString(hash.Sum(nil))}
	return stored, u.call(ctx, http.MethodPatch, "", map[string]any{
		"uploadId": uploadID, "etags": etags, "sizeBytes": stored.SizeBytes, "sha256": stored.SHA256,
	}, nil)
}

func (u volumeUploader) uploadPart(ctx context.Context, uploadID string, number int, part []byte) (etag string, err error) {
	err = u.retry(ctx, func() error {
		// A new URL for every try: they expire, and a try can come hours after the last.
		var signed struct {
			URL string `json:"url"`
		}
		if err := u.call(ctx, http.MethodPost, "/part", map[string]any{"uploadId": uploadID, "partNumber": number}, &signed); err != nil {
			return err
		}
		sent := &atomic.Int64{}
		if u.progress != nil {
			sent = &u.progress.sent
		}
		putCtx, cancel := context.WithCancelCause(ctx)
		defer cancel(nil)
		stalled := time.AfterFunc(volumePartStall, func() { cancel(errors.New("no progress")) })
		defer stalled.Stop()
		counted := &watchedReader{Reader: bytes.NewReader(part), timer: stalled, sent: sent}
		stored := false
		defer func() {
			if !stored {
				sent.Add(-counted.read.Load()) // to be sent again
			}
		}()
		req, err := http.NewRequestWithContext(putCtx, http.MethodPut, signed.URL, counted)
		if err != nil {
			return err
		}
		req.ContentLength = int64(len(part))
		resp, err := volumeUploadClient.Do(req)
		if err != nil {
			return fmt.Errorf("upload part %d: %w", number, withoutURL(err))
		}
		defer resp.Body.Close()
		answer, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		etag = resp.Header.Get("ETag")
		if resp.StatusCode != http.StatusOK || etag == "" {
			return fmt.Errorf("upload part %d: object storage answered HTTP %d: %s", number, resp.StatusCode, strings.TrimSpace(string(answer)))
		}
		stored = true
		return nil
	})
	return etag, err
}

// watchedReader puts off a timer with every read, and counts.
type watchedReader struct {
	io.Reader
	timer *time.Timer
	sent  *atomic.Int64
	read  atomic.Int64
}

func (w *watchedReader) Read(p []byte) (int, error) {
	w.timer.Reset(volumePartStall)
	n, err := w.Reader.Read(p)
	w.sent.Add(int64(n))
	w.read.Add(int64(n))
	return n, err
}

// withoutURL drops the URL from an HTTP client error: a presigned one is a secret.
func withoutURL(err error) error {
	var failed *url.Error
	if errors.As(err, &failed) {
		return failed.Err
	}
	return err
}

// volumeDownload reads an object of a known size, continuing where it was when the connection breaks.
type volumeDownload struct {
	ctx        context.Context
	url        string
	size       int64
	offset     int64
	body       io.ReadCloser
	progressAt time.Time
	progress   *transferProgress // may be nil
	retryPause time.Duration
}

func openVolumeDownload(ctx context.Context, url string, size int64) *volumeDownload {
	return &volumeDownload{ctx: ctx, url: url, size: size, progressAt: time.Now(), retryPause: time.Second}
}

func (d *volumeDownload) Read(p []byte) (int, error) {
	for {
		if d.offset >= d.size {
			return 0, io.EOF
		}
		err := d.open()
		if err == nil {
			var n int
			n, err = d.body.Read(p)
			if n > 0 {
				d.offset += int64(n)
				if d.progress != nil {
					d.progress.sent.Store(d.offset)
				}
				d.progressAt, d.retryPause = time.Now(), time.Second
				return n, nil
			}
			if err == nil {
				continue
			}
			d.Close()
		}
		var final volumeGoneError
		if errors.As(err, &final) || d.ctx.Err() != nil || time.Since(d.progressAt) > volumeStallLimit {
			return 0, fmt.Errorf("download volume (at %d of %d bytes): %w", d.offset, d.size, withoutURL(err))
		}
		select {
		case <-d.ctx.Done():
		case <-time.After(d.retryPause):
			d.retryPause = min(d.retryPause*2, volumeRetryMax)
		}
	}
}

// volumeGoneError is an answer that no retry changes.
type volumeGoneError struct{ status int }

func (e volumeGoneError) Error() string {
	return fmt.Sprintf("object storage answered HTTP %d", e.status)
}

func (d *volumeDownload) open() error {
	if d.body != nil {
		return nil
	}
	req, err := http.NewRequestWithContext(d.ctx, http.MethodGet, d.url, nil)
	if err != nil {
		return err
	}
	want := http.StatusOK
	if d.offset > 0 {
		want = http.StatusPartialContent
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", d.offset))
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	if resp.StatusCode != want {
		resp.Body.Close()
		if resp.StatusCode < 500 && resp.StatusCode != http.StatusTooManyRequests {
			return volumeGoneError{resp.StatusCode}
		}
		return fmt.Errorf("object storage answered HTTP %d", resp.StatusCode)
	}
	d.body = resp.Body
	return nil
}

func (d *volumeDownload) Close() error {
	if d.body == nil {
		return nil
	}
	err := d.body.Close()
	d.body = nil
	return err
}

// volumeTarArgs runs tar from the pod's own image on its /workspace, in a container that can do nothing else.
func volumeTarArgs(name, image, sessionID, mode string, caps []string, tarArgs ...string) []string {
	args := []string{
		"run", "--rm", "-i", "--name", name,
		"--label", "lmx.compute.helper=" + sessionID,
		// Docker otherwise keeps a copy of all output on disk, several times its size when it is binary.
		"--log-driver", "none",
		"--network", "none",
		"--security-opt", "no-new-privileges",
		"--cap-drop", "ALL",
		"--pids-limit", "64",
		"--user", "0",
	}
	for _, capability := range caps {
		args = append(args, "--cap-add", capability)
	}
	args = append(args, "-v", "lmx-ws-"+sessionID+":/workspace:"+mode, "--entrypoint", "tar", image)
	return append(args, tarArgs...)
}

// workspaceArchive streams a session's /workspace as .tar. Its end is io.EOF only if tar succeeded.
type workspaceArchive struct {
	cmd        *exec.Cmd
	name       string
	stdout     io.ReadCloser
	stderr     bytes.Buffer
	live       bool
	isLocalTar bool
}

// openWorkspaceArchive starts tar. live is a workspace still in use, where files changing meanwhile are fine.
func openWorkspaceArchive(image, sessionID string, live bool) (*workspaceArchive, error) {
	archive := &workspaceArchive{name: "lmx-save-" + sessionID + "-" + randomHex16()[:8], live: live}
	if wsDir := tartExistingWorkspaceMountDir(sessionID); wsDir != "" {
		archive.isLocalTar = true
		archive.cmd = exec.Command("tar",
			"--exclude=./lost+found",
			"--exclude=./.DS_Store",
			"--exclude=./.fseventsd",
			"--exclude=./.Spotlight-V100",
			"--exclude=./.Trashes",
			"-cf", "-", "-C", wsDir, ".",
		)
	} else {
		archive.cmd = exec.Command("docker", volumeTarArgs(archive.name, image, sessionID, "ro", []string{"DAC_OVERRIDE"}, "--exclude=./lost+found", "-S", "-cf", "-", "-C", "/workspace", ".")...)
	}
	archive.cmd.Stderr = &archive.stderr
	var err error
	if archive.stdout, err = archive.cmd.StdoutPipe(); err != nil {
		return nil, err
	}
	if err := archive.cmd.Start(); err != nil {
		return nil, fmt.Errorf("pack /workspace: %w", err)
	}
	return archive, nil
}

func (a *workspaceArchive) Read(p []byte) (int, error) {
	n, err := a.stdout.Read(p)
	if err != io.EOF {
		return n, err
	}
	if waitErr := a.cmd.Wait(); waitErr != nil {
		// GNU tar exits 1 when files changed while it read them, and 2 when it failed.
		if !a.live || a.cmd.ProcessState.ExitCode() != 1 {
			return n, fmt.Errorf("pack /workspace: %w (%s)", waitErr, lastBytes(a.stderr.String(), 300))
		}
	}
	return n, io.EOF
}

// stop makes reads end, from any goroutine.
func (a *workspaceArchive) stop() {
	_ = a.stdout.Close()
	_ = a.cmd.Process.Kill()
}

// Close ends tar, which may still be running. Nothing may read any more.
func (a *workspaceArchive) Close() error {
	if a.cmd.ProcessState == nil {
		// stop first: docker does not remove a container while output of it waits for a client that is there.
		a.stop()
		if !a.isLocalTar {
			_ = exec.Command("docker", "rm", "-f", a.name).Run()
		}
		_ = a.cmd.Wait()
	}
	return nil
}

func lastBytes(text string, limit int) string {
	text = strings.TrimSpace(text)
	return text[max(0, len(text)-limit):]
}

// stoppedWorkspaceBytes measures the /workspace of a session whose container does not run.
func stoppedWorkspaceBytes(image, sessionID string) int64 {
	if wsDir := tartExistingWorkspaceMountDir(sessionID); wsDir != "" {
		return localDirBytes(wsDir)
	}
	out, err := exec.Command("docker", "run", "--rm", "--network", "none", "--cap-drop", "ALL", "--cap-add", "DAC_OVERRIDE", "--user", "0",
		"--label", "lmx.compute.helper="+sessionID, "-v", "lmx-ws-"+sessionID+":/workspace:ro", "--entrypoint", "du", image, "-sk", "/workspace").Output()
	if err != nil {
		return 0
	}
	kib, _, _ := strings.Cut(string(out), "\t")
	n, _ := strconv.ParseInt(strings.TrimSpace(kib), 10, 64)
	return n * 1024
}

// saveWorkspace uploads a session's /workspace to its volume once (using content-addressed 16 MiB delta
// chunks when supported by the server, or falling back to a monolithic .tar.gz multipart upload).
func saveWorkspace(ctx context.Context, uploader volumeUploader, image string, live bool, minBytes int64) (volumeArchive, error) {
	if minBytes == 0 {
		deltaArch, err := openWorkspaceArchive(image, uploader.sessionID, live)
		if err != nil {
			return volumeArchive{}, err
		}
		stopDelta := context.AfterFunc(ctx, deltaArch.stop)
		saved, deltaErr := saveTarStreamDelta(ctx, uploader, deltaArch)
		stopDelta()
		_ = deltaArch.Close()
		if deltaErr == nil {
			fmt.Printf("[volume] delta sync session %s: %d new chunk(s) (%0.2f MiB sent), %d reused chunk(s)\n",
				uploader.sessionID, saved.UploadedBlobs, float64(saved.UploadedBytes)/(1<<20), saved.ReusedBlobs)
			return volumeArchive{SizeBytes: saved.SizeBytes, SHA256: saved.SHA256}, nil
		}
		if !errors.Is(deltaErr, errDeltaUnsupported) {
			return volumeArchive{}, deltaErr
		}
	}
	archive, err := openWorkspaceArchive(image, uploader.sessionID, live)
	if err != nil {
		return volumeArchive{}, err
	}
	defer archive.Close()
	source := io.Reader(archive)
	if uploader.progress != nil {
		uploader.progress.restart()
		source = &countingReader{archive, &uploader.progress.raw}
	}
	compressed, done := gzipReader(source)
	defer func() {
		archive.stop()
		_ = compressed.Close()
		<-done
	}()
	// Ends a read that waits for tar.
	defer context.AfterFunc(ctx, archive.stop)()
	return uploader.upload(ctx, compressed, minBytes)
}

// saveEndedWorkspace saves the /workspace of a session that is over, for as long as the site takes it: nobody
// has another copy. It returns an error only when the site no longer does, or ctx ends.
func saveEndedWorkspace(ctx context.Context, uploader volumeUploader, image string) (volumeArchive, error) {
	var minBytes int64
	for pause := 5 * time.Second; ; pause = min(pause*2, volumeRetryMax) {
		stored, err := saveWorkspace(ctx, uploader, image, false, minBytes)
		if err == nil {
			return stored, nil
		}
		if ctx.Err() != nil {
			return volumeArchive{}, context.Cause(ctx)
		}
		switch status, code := volumeRefusal(err); {
		case status == http.StatusForbidden, status == http.StatusNotFound, code == "session_ended":
			return volumeArchive{}, err
		}
		var tooLarge volumeTooLargeError
		if errors.As(err, &tooLarge) {
			// Worth reading it all again only once the volume takes more.
			minBytes = max(minBytes, tooLarge.atLeast)
		}
		if uploader.onRetry != nil {
			uploader.onRetry(err)
		}
		select {
		case <-ctx.Done():
			return volumeArchive{}, context.Cause(ctx)
		case <-time.After(pause):
		}
	}
}

// tarInput keeps taking data after tar stopped reading: it may be done before the padding at an archive's end,
// and its exit status says whether it was.
type tarInput struct{ pipe io.Writer }

func (t *tarInput) Write(p []byte) (int, error) {
	if t.pipe != nil {
		if _, err := t.pipe.Write(p); err != nil {
			t.pipe = nil
		}
	}
	return len(p), nil
}

// restoreWorkspace fills a new session's /workspace from its volume.
func restoreWorkspace(ctx context.Context, image, sessionID string, spec *computeVolumeRestoreSpec, progress *transferProgress) error {
	if spec == nil {
		return nil
	}
	if spec.Error != "" {
		return fmt.Errorf("volume restore unavailable: %s", spec.Error)
	}
	if spec.DeltaRestore != nil {
		if free := hostFreeDiskBytes(); free > 0 && spec.SizeBytes > 0 && free < spec.SizeBytes+2<<30 {
			return fmt.Errorf("the volume takes at least %d GiB and the host has %d GiB free", spec.SizeBytes>>30, free>>30)
		}
		return restoreWorkspaceDelta(ctx, image, sessionID, spec.DeltaRestore, progress)
	}
	if spec.DownloadURL == "" || spec.SizeBytes <= 0 {
		return nil
	}
	if free := hostFreeDiskBytes(); free > 0 && free < spec.SizeBytes+2<<30 {
		return fmt.Errorf("the volume takes at least %d GiB and the host has %d GiB free", spec.SizeBytes>>30, free>>30)
	}
	name := "lmx-restore-" + sessionID + "-" + randomHex16()[:8]
	var tarCmd *exec.Cmd
	if wsDir := tartExistingWorkspaceMountDir(sessionID); wsDir != "" {
		tarCmd = exec.Command("tar", "-xzf", "-", "-C", wsDir)
	} else {
		tarCmd = exec.Command("docker", volumeTarArgs(name, image, sessionID, "rw", []string{"CHOWN", "DAC_OVERRIDE", "FOWNER"}, "-xzf", "-", "-C", "/workspace")...)
	}
	var stderr bytes.Buffer
	tarCmd.Stderr = &stderr
	stdin, err := tarCmd.StdinPipe()
	if err != nil {
		return err
	}
	if err := tarCmd.Start(); err != nil {
		return fmt.Errorf("unpack volume: %w", err)
	}
	download := openVolumeDownload(ctx, spec.DownloadURL, spec.SizeBytes)
	if progress != nil {
		progress.restart()
		progress.size.Store(spec.SizeBytes)
		download.progress = progress
	}
	defer download.Close()
	hash := sha256.New()
	_, copyErr := io.Copy(io.MultiWriter(hash, &tarInput{stdin}), download)
	_ = stdin.Close()
	tarErr := tarCmd.Wait()
	if tarErr != nil {
		return fmt.Errorf("unpack volume into /workspace: %w (%s)", tarErr, lastBytes(stderr.String(), 300))
	}
	if copyErr != nil {
		return copyErr
	}
	if got := hex.EncodeToString(hash.Sum(nil)); spec.SHA256 != "" && !strings.EqualFold(got, spec.SHA256) {
		return fmt.Errorf("the volume's archive is damaged (SHA-256 %s, expected %s)", got, spec.SHA256)
	}
	fmt.Printf("[volume] restored %s (%.2f MiB)\n", spec.VolumeID, float64(spec.SizeBytes)/(1<<20))
	return nil
}
