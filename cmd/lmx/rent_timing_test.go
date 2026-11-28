package main

import (
	"encoding/json"
	"io"
	"strings"
	"testing"
	"time"
)

// slowBody hands out its parts one Read at a time, sleeping before the part at `delayAt`.
type slowBody struct {
	parts   []string
	delayAt int
	delay   time.Duration
}

func (b *slowBody) Read(p []byte) (int, error) {
	if len(b.parts) == 0 {
		return 0, io.EOF
	}
	if b.delayAt == 0 {
		time.Sleep(b.delay)
	}
	b.delayAt--
	n := copy(p, b.parts[0])
	b.parts = b.parts[1:]
	return n, nil
}

func (b *slowBody) Close() error { return nil }

func readTiming(t *testing.T, out string) (body string, timing map[string]any) {
	t.Helper()
	i := strings.Index(out, rentTimingPrefix)
	if i < 0 {
		return out, nil
	}
	line := strings.TrimSpace(out[i+len(rentTimingPrefix):])
	if err := json.Unmarshal([]byte(line), &timing); err != nil {
		t.Fatalf("timing line %q: %v", line, err)
	}
	return out[:i], timing
}

// The answer passes through unchanged and ends with the time to its first output event (a role-only
// event is not output; reasoning is), split across reads mid-line.
func TestRentTimingAppendsFirstOutputTime(t *testing.T) {
	var tracker rentTimingTracker
	timed := tracker.begin()
	stream := []string{
		"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
		"data: {\"choices\":[{\"delta\":{\"reaso",
		"ning\":\"hm\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
		"data: [DONE]\n\n",
	}
	b := &rentTimingBody{body: &slowBody{parts: stream, delayAt: 1, delay: 60 * time.Millisecond}, request: timed}
	out, err := io.ReadAll(b)
	timed.done()
	if err != nil {
		t.Fatal(err)
	}
	body, timing := readTiming(t, string(out))
	if body != strings.Join(stream, "") {
		t.Fatalf("stream changed: %q", body)
	}
	if timing == nil || timing["v"] != float64(1) || timing["alone"] != true {
		t.Fatalf("timing %v", timing)
	}
	if ms := timing["ttft_ms"].(float64); ms < 60 || ms > 1000 {
		t.Fatalf("ttft_ms %v, want the 60 ms wait before the reasoning event", ms)
	}
}

// Another request at the server when this one is sent, or started before its first output, makes it
// not alone; an answer with no output gets no timing line.
func TestRentTimingAloneAndNoOutput(t *testing.T) {
	var tracker rentTimingTracker
	first := tracker.begin()
	second := tracker.begin()
	second.output()
	if second.alone {
		t.Fatal("sent while another request was at the server: not alone")
	}
	first.output()
	if first.alone {
		t.Fatal("another request started before its first output: not alone")
	}
	first.done()
	second.done()
	third := tracker.begin()
	third.output()
	if !third.alone {
		t.Fatal("nothing else at the server: alone")
	}
	third.done()

	quiet := tracker.begin()
	out, _ := io.ReadAll(&rentTimingBody{body: io.NopCloser(strings.NewReader("data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: [DONE]\n\n")), request: quiet})
	quiet.done()
	if strings.Contains(string(out), rentTimingPrefix) {
		t.Fatalf("no output, yet a timing line: %q", out)
	}
}
