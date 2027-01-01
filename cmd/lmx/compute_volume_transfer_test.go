package main

import (
	"bytes"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

// volumeSite is the site and its object storage: multipart uploads to one volume.
type volumeSite struct {
	*httptest.Server
	mu        sync.Mutex
	maxBytes  int64
	failParts int // PUTs still to be answered with a 503
	ended     bool
	parts     map[int][]byte
	stored    []byte
	begun     int
	aborted   int
}

func newVolumeSite(t *testing.T) *volumeSite {
	site := &volumeSite{maxBytes: 1 << 30}
	mux := http.NewServeMux()
	refuse := func(w http.ResponseWriter, code string) {
		w.WriteHeader(http.StatusConflict)
		_ = json.NewEncoder(w).Encode(map[string]any{"error": code, "code": code})
	}
	api := func(handle func(w http.ResponseWriter, body map[string]any)) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			site.mu.Lock()
			defer site.mu.Unlock()
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			if body["sessionId"] != "s1" {
				w.WriteHeader(http.StatusUnauthorized)
			} else if site.ended {
				refuse(w, "session_ended")
			} else {
				handle(w, body)
			}
		}
	}
	mux.HandleFunc("POST /upload", api(func(w http.ResponseWriter, body map[string]any) {
		if int64(body["minBytes"].(float64)) > site.maxBytes {
			refuse(w, "volume_quota_exceeded")
			return
		}
		site.begun++
		site.parts = map[int][]byte{}
		_ = json.NewEncoder(w).Encode(map[string]any{"uploadId": "u", "partSize": 1000, "maxBytes": site.maxBytes})
	}))
	mux.HandleFunc("POST /upload/part", api(func(w http.ResponseWriter, body map[string]any) {
		_ = json.NewEncoder(w).Encode(map[string]any{"url": fmt.Sprintf("%s/s3/%v", site.URL, body["partNumber"])})
	}))
	mux.HandleFunc("PATCH /upload", api(func(w http.ResponseWriter, body map[string]any) {
		site.stored = nil
		for i, etag := range body["etags"].([]any) {
			if etag != fmt.Sprintf(`"e%d"`, i+1) {
				t.Errorf("part %d has ETag %v", i+1, etag)
			}
			site.stored = append(site.stored, site.parts[i+1]...)
		}
		_, _ = io.WriteString(w, "{}")
	}))
	mux.HandleFunc("DELETE /upload", api(func(w http.ResponseWriter, _ map[string]any) { site.aborted++ }))
	mux.HandleFunc("PUT /s3/{part}", func(w http.ResponseWriter, r *http.Request) {
		data, _ := io.ReadAll(r.Body)
		site.mu.Lock()
		defer site.mu.Unlock()
		if site.failParts > 0 {
			site.failParts--
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		number, _ := strconv.Atoi(r.PathValue("part"))
		site.parts[number] = data
		w.Header().Set("ETag", fmt.Sprintf(`"e%d"`, number))
	})
	site.Server = httptest.NewServer(mux)
	t.Cleanup(site.Close)
	return site
}

func (s *volumeSite) uploader() volumeUploader {
	return volumeUploader{endpoint: s.URL + "/upload", apiKey: "k", sessionID: "s1"}
}

func randomBytes(n int) []byte {
	data := make([]byte, n)
	_, _ = rand.Read(data)
	return data
}

func TestVolumeUploadSurvivesFailingParts(t *testing.T) {
	site := newVolumeSite(t)
	site.failParts = 3
	var mu sync.Mutex
	retries := 0
	uploader := site.uploader()
	uploader.onRetry = func(error) { mu.Lock(); retries++; mu.Unlock() }
	// More parts than are in flight at once, and a last one that is not full.
	data := randomBytes(9_500)
	stored, err := uploader.upload(t.Context(), bytes.NewReader(data), 0)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(site.stored, data) || stored.SizeBytes != int64(len(data)) {
		t.Errorf("stored %d bytes of %d, in the wrong order or damaged", len(site.stored), len(data))
	}
	if retries != 3 || site.aborted != 0 {
		t.Errorf("%d retries, %d aborts", retries, site.aborted)
	}
}

// A tar that fails ends the stream early: what was read must not replace the volume's content.
func TestVolumeUploadKeepsTheOldContentWhenTheArchiveFails(t *testing.T) {
	site := newVolumeSite(t)
	site.stored = []byte("the last good save")
	broken := errors.New("tar: disk error")
	archive := io.MultiReader(bytes.NewReader(randomBytes(2_500)), iotestErrReader{broken})
	if _, err := site.uploader().upload(t.Context(), archive, 0); !errors.Is(err, broken) {
		t.Fatalf("got %v", err)
	}
	if string(site.stored) != "the last good save" || site.aborted != 1 {
		t.Errorf("stored %q, %d aborts", site.stored, site.aborted)
	}
}

type iotestErrReader struct{ err error }

func (r iotestErrReader) Read([]byte) (int, error) { return 0, r.err }

func TestVolumeUploadOverQuota(t *testing.T) {
	site := newVolumeSite(t)
	site.maxBytes = 3_000
	var tooLarge volumeTooLargeError
	if _, err := site.uploader().upload(t.Context(), bytes.NewReader(randomBytes(9_000)), 0); !errors.As(err, &tooLarge) || tooLarge.atLeast <= 3_000 {
		t.Fatalf("got %v", err)
	}
	if site.stored != nil || site.aborted != 1 {
		t.Errorf("stored %d bytes, %d aborts", len(site.stored), site.aborted)
	}
	// Known to be too large: refused before anything is read.
	if _, err := site.uploader().upload(t.Context(), iotestErrReader{errors.New("read")}, tooLarge.atLeast); !errors.As(err, &tooLarge) {
		t.Errorf("got %v", err)
	}
	if site.begun != 1 {
		t.Errorf("%d uploads begun", site.begun)
	}
}

func TestVolumeUploadStopsWhenTheSessionEnded(t *testing.T) {
	site := newVolumeSite(t)
	site.ended = true
	_, err := site.uploader().upload(t.Context(), bytes.NewReader(randomBytes(10)), 0)
	if _, code := volumeRefusal(err); code != "session_ended" {
		t.Errorf("got %v", err)
	}
}

func TestVolumeDownloadContinuesAfterABrokenConnection(t *testing.T) {
	data := randomBytes(300_000)
	var ranges []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ranges = append(ranges, r.Header.Get("Range"))
		from := 0
		if spec, ok := strings.CutPrefix(r.Header.Get("Range"), "bytes="); ok {
			from, _ = strconv.Atoi(strings.TrimSuffix(spec, "-"))
			w.Header().Set("Content-Length", strconv.Itoa(len(data)-from))
			w.WriteHeader(http.StatusPartialContent)
		} else {
			w.Header().Set("Content-Length", strconv.Itoa(len(data)))
		}
		to := len(data)
		if len(ranges) == 1 {
			to = 100_000
		}
		_, _ = w.Write(data[from:to])
		if to < len(data) {
			panic(http.ErrAbortHandler)
		}
	}))
	defer server.Close()
	got, err := io.ReadAll(openVolumeDownload(t.Context(), server.URL, int64(len(data))))
	if err != nil || !bytes.Equal(got, data) {
		t.Fatalf("got %d bytes, %v", len(got), err)
	}
	if len(ranges) != 2 || ranges[1] == "" {
		t.Errorf("ranges %q", ranges)
	}
}

func TestVolumeDownloadGivesUpOnARefusal(t *testing.T) {
	server := httptest.NewServer(http.NotFoundHandler())
	defer server.Close()
	started := time.Now()
	if _, err := io.ReadAll(openVolumeDownload(t.Context(), server.URL, 10)); err == nil || time.Since(started) > 5*time.Second {
		t.Errorf("got %v after %s", err, time.Since(started))
	}
}
