package main

import (
	"bytes"
	"compress/gzip"
	"io"
	"testing"
	"time"
)

func TestTransferReportEstimates(t *testing.T) {
	start := time.Now()
	at := func(seconds int) time.Time { return start.Add(time.Duration(seconds) * time.Second) }
	progress := newTransferProgress("save")
	progress.started.Store(start.UnixNano())
	progress.rawTotal.Store(1000)

	if first := progress.report(at(0)); first.TotalBytes != 1000 || first.EtaSeconds != nil {
		t.Errorf("before anything moved: %+v", first)
	}
	// Half of the workspace came to a quarter of its size: the archive will be about 250 bytes.
	progress.raw.Store(500)
	progress.packed.Store(125)
	progress.sent.Store(50)
	report := progress.report(at(10))
	if report.TotalBytes != 250 || report.BytesPerSecond != 5 || report.EtaSeconds == nil || *report.EtaSeconds != 40 || report.Percent != 20 {
		t.Errorf("halfway: %+v", report)
	}
	// The speed is that of the last minute, not of the whole transfer.
	progress.size.Store(1250)
	for second := 20; second <= 120; second += 10 {
		progress.sent.Add(100)
		report = progress.report(at(second))
	}
	if report.BytesPerSecond != 10 {
		t.Errorf("sped up: %+v", report)
	}
	// Starting again after a failure is not a negative speed.
	progress.restart()
	progress.started.Store(at(125).UnixNano())
	progress.sent.Store(10)
	if report = progress.report(at(130)); report.BytesPerSecond != 2 {
		t.Errorf("restarted: %+v", report)
	}
}

func TestUploadProgressCountsWhatIsStored(t *testing.T) {
	site := newVolumeSite(t)
	site.failParts = 2
	uploader := site.uploader()
	uploader.progress = newTransferProgress("save")
	data := randomBytes(5_500)
	if _, err := uploader.upload(t.Context(), bytes.NewReader(data), 0); err != nil {
		t.Fatal(err)
	}
	if sent, size := uploader.progress.sent.Load(), uploader.progress.size.Load(); sent != 5_500 || size != 5_500 {
		t.Errorf("sent %d, size %d", sent, size)
	}
}

func TestGzipReader(t *testing.T) {
	data := bytes.Repeat([]byte("workspace "), 50_000)
	compressed, done := gzipReader(bytes.NewReader(data))
	gz, err := gzip.NewReader(compressed)
	if err != nil {
		t.Fatal(err)
	}
	if got, err := io.ReadAll(gz); err != nil || !bytes.Equal(got, data) {
		t.Errorf("%d bytes, %v", len(got), err)
	}
	<-done

	// A source that fails must not look like the end of the archive.
	compressed, done = gzipReader(io.MultiReader(bytes.NewReader(data), iotestErrReader{io.ErrClosedPipe}))
	if _, err := io.ReadAll(compressed); err != io.ErrClosedPipe {
		t.Errorf("got %v", err)
	}
	<-done
}
