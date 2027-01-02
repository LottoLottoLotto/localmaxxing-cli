package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"sync/atomic"
	"time"

	"github.com/klauspost/pgzip"
)

// transferProgress follows one volume transfer. The counters may be written from anywhere; report and its
// samples belong to one goroutine.
type transferProgress struct {
	kind string // save, checkpoint or restore
	// rawTotal is what the workspace holds and raw how much of it was read: together with packed, what that came
	// to compressed, they tell how large the archive will be.
	rawTotal, raw, packed atomic.Int64
	// size is the size of the archive once it is known.
	size atomic.Int64
	sent atomic.Int64
	// started is when this try began, in Unix nanoseconds.
	started atomic.Int64

	samples []transferSample
	printed time.Time
}

type transferSample struct {
	at   time.Time
	sent int64
}

// transferWindow is how far back the speed is measured.
const transferWindow = time.Minute

// transferReport is what the site and the CLI show (ComputeTransfer in the site's lib/compute.ts).
type transferReport struct {
	Kind           string  `json:"kind"`
	DoneBytes      int64   `json:"doneBytes"`
	TotalBytes     int64   `json:"totalBytes"`
	BytesPerSecond int64   `json:"bytesPerSecond"`
	EtaSeconds     *int64  `json:"etaSeconds"`
	Percent        float64 `json:"percent,omitempty"`
}

func newTransferProgress(kind string) *transferProgress {
	progress := &transferProgress{kind: kind, printed: time.Now()}
	progress.restart()
	return progress
}

// restart begins a try, forgetting one that failed.
func (p *transferProgress) restart() {
	p.raw.Store(0)
	p.packed.Store(0)
	p.size.Store(0)
	p.sent.Store(0)
	p.started.Store(time.Now().UnixNano())
}

func (p *transferProgress) report(now time.Time) transferReport {
	report := transferReport{Kind: p.kind, DoneBytes: p.sent.Load(), TotalBytes: p.size.Load()}
	if report.TotalBytes == 0 {
		raw, packed, rawTotal := p.raw.Load(), p.packed.Load(), p.rawTotal.Load()
		report.TotalBytes = rawTotal
		if raw > 0 && packed > 0 {
			report.TotalBytes = int64(float64(max(rawTotal, raw)) * float64(packed) / float64(raw))
		}
	}
	report.TotalBytes = max(report.TotalBytes, report.DoneBytes)

	if n := len(p.samples); n > 0 && p.samples[n-1].sent > report.DoneBytes {
		p.samples = nil // it started again
	}
	if len(p.samples) == 0 {
		p.samples = append(p.samples, transferSample{time.Unix(0, p.started.Load()), 0})
	}
	p.samples = append(p.samples, transferSample{now, report.DoneBytes})
	for len(p.samples) > 2 && now.Sub(p.samples[1].at) >= transferWindow {
		p.samples = p.samples[1:]
	}
	first := p.samples[0]
	if elapsed := now.Sub(first.at).Seconds(); elapsed >= 1 {
		report.BytesPerSecond = int64(float64(report.DoneBytes-first.sent) / elapsed)
	}
	if report.BytesPerSecond > 0 {
		eta := (report.TotalBytes - report.DoneBytes) / report.BytesPerSecond
		report.EtaSeconds = &eta
	}
	if report.TotalBytes > 0 {
		report.Percent = float64(report.DoneBytes) / float64(report.TotalBytes) * 100
	}
	return report
}

var transferLabels = map[string]string{"save": "Saving", "checkpoint": "Saving a checkpoint", "restore": "Loading the volume"}

func (r transferReport) String() string {
	left := ""
	if r.EtaSeconds != nil {
		left = ", about " + roughDuration(*r.EtaSeconds) + " left"
	}
	return fmt.Sprintf("%s: %.0f%% (%.2f of about %.2f GB), %.1f MB/s%s",
		firstNonEmpty(transferLabels[r.Kind], r.Kind), r.Percent, float64(r.DoneBytes)/1e9, float64(r.TotalBytes)/1e9, float64(r.BytesPerSecond)/1e6, left)
}

func roughDuration(seconds int64) string {
	switch {
	case seconds < 90:
		return fmt.Sprintf("%d s", seconds)
	case seconds < 5400:
		return fmt.Sprintf("%d min", (seconds+30)/60)
	}
	return fmt.Sprintf("%.1f h", float64(seconds)/3600)
}

// transferPrinter tells whoever waits for a transfer how it goes, on stderr: a line every interval, or with
// --json an NDJSON event.
type transferPrinter struct {
	json    bool
	printed time.Time
}

const transferPrintInterval = 10 * time.Second

func (p *transferPrinter) print(report *transferReport) {
	if report == nil || time.Since(p.printed) < transferPrintInterval {
		return
	}
	p.printed = time.Now()
	if p.json {
		line, _ := json.Marshal(struct {
			Event string `json:"event"`
			transferReport
		}{"transfer", *report})
		fmt.Fprintln(os.Stderr, string(line))
		return
	}
	fmt.Fprintln(os.Stderr, report.String())
}

// countingReader adds what is read to a counter.
type countingReader struct {
	io.Reader
	count *atomic.Int64
}

func (c *countingReader) Read(p []byte) (int, error) {
	n, err := c.Reader.Read(p)
	c.count.Add(int64(n))
	return n, err
}

// gzipReader compresses what it reads from source. Fast rather than small: most of a workspace is model weights,
// which do not compress. done is closed once source is no longer read.
func gzipReader(source io.Reader) (compressed *io.PipeReader, done <-chan struct{}) {
	reader, writer := io.Pipe()
	finished := make(chan struct{})
	go func() {
		defer close(finished)
		gz, err := pgzip.NewWriterLevel(writer, pgzip.BestSpeed)
		if err == nil {
			_, err = io.Copy(gz, source)
		}
		if err == nil {
			err = gz.Close()
		}
		writer.CloseWithError(err)
	}()
	return reader, finished
}

// measureUploadMbps is the upload speed to a nearby server, or 0: what there is to go by before the first save.
func measureUploadMbps() int {
	const size = 4_000_000
	client := &http.Client{Timeout: 10 * time.Second}
	started := time.Now()
	resp, err := client.Post("https://speed.cloudflare.com/__up", "application/octet-stream", strings.NewReader(strings.Repeat("0", size)))
	if err != nil {
		return 0
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)
	if resp.StatusCode != http.StatusOK {
		return 0
	}
	return megabits(size, time.Since(started))
}

func megabits(bytes int64, elapsed time.Duration) int {
	return min(100_000, max(1, int(float64(bytes)*8/1e6/max(elapsed.Seconds(), 0.001))))
}
