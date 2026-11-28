package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"sync/atomic"
	"time"
)

// Host-side timing of rental requests, for LocalMaxxing's prefill speed.
//
// The site can time a request only from its own side: its time to first output also holds the
// internet, the relay and any wait for a slot, which on a fast host is most of a short prompt's time.
// So `lmx rent host` times each streamed answer where it meets the inference server: from sending the
// request to the first event carrying output (content, reasoning or a tool call). It appends that to
// the stream as one SSE comment, which the site reads and removes before the renter sees the stream:
//
//	: lmx-timing {"v":1,"ttft_ms":412,"alone":true}
//
// `alone` says no other rental request was at the server between sending this one and its first
// output on this agent, so the time is the server reading this prompt rather than waiting for others.

const rentTimingPrefix = ": lmx-timing "

// rentTimingTracker counts the requests this agent has at the inference server.
type rentTimingTracker struct {
	active  atomic.Int64
	started atomic.Int64
}

// begin marks a request sent to the server; done must be called when its answer ends.
func (t *rentTimingTracker) begin() *rentTimedRequest {
	return &rentTimedRequest{tracker: t, sent: time.Now(), activeAtStart: t.active.Add(1), startsAtStart: t.started.Add(1)}
}

type rentTimedRequest struct {
	tracker       *rentTimingTracker
	sent          time.Time
	activeAtStart int64
	startsAtStart int64
	firstOutput   time.Duration
	alone         bool
	measured      bool
}

func (r *rentTimedRequest) done() { r.tracker.active.Add(-1) }

// output records the first output: alone when no other request was at the server when this one was
// sent and none started since.
func (r *rentTimedRequest) output() {
	if r.measured {
		return
	}
	r.measured = true
	r.firstOutput = time.Since(r.sent)
	r.alone = r.activeAtStart == 1 && r.tracker.started.Load() == r.startsAtStart
}

// comment is the timing line appended at the end of the stream; nil when no output was seen.
func (r *rentTimedRequest) comment() []byte {
	if !r.measured {
		return nil
	}
	return fmt.Appendf(nil, "%s{\"v\":1,\"ttft_ms\":%d,\"alone\":%t}\n\n", rentTimingPrefix, r.firstOutput.Milliseconds(), r.alone)
}

// rentTimingBody passes an SSE answer through unchanged, watches it for the first output event, and
// appends the timing comment when it ends.
type rentTimingBody struct {
	body    io.ReadCloser
	request *rentTimedRequest
	line    []byte
	tail    []byte
	ended   bool
}

func (b *rentTimingBody) Read(p []byte) (int, error) {
	if b.ended {
		if len(b.tail) == 0 {
			return 0, io.EOF
		}
		n := copy(p, b.tail)
		b.tail = b.tail[n:]
		return n, nil
	}
	n, err := b.body.Read(p)
	if n > 0 && !b.request.measured {
		b.scan(p[:n])
	}
	if err == io.EOF {
		b.ended = true
		b.tail = b.request.comment()
		if len(b.tail) > 0 {
			err = nil
		}
	}
	return n, err
}

func (b *rentTimingBody) Close() error { return b.body.Close() }

// scan looks at complete lines until the first output event.
func (b *rentTimingBody) scan(chunk []byte) {
	for len(chunk) > 0 && !b.request.measured {
		i := bytes.IndexByte(chunk, '\n')
		if i < 0 {
			if len(b.line)+len(chunk) <= 1<<20 { // a longer line is never the small first event
				b.line = append(b.line, chunk...)
			}
			return
		}
		line := append(b.line, chunk[:i]...)
		b.line = b.line[:0]
		chunk = chunk[i+1:]
		if rentEventHasOutput(bytes.TrimRight(line, "\r")) {
			b.request.output()
		}
	}
}

// rentEventHasOutput reports whether an SSE line is a data event carrying generated output.
func rentEventHasOutput(line []byte) bool {
	data, ok := bytes.CutPrefix(line, []byte("data:"))
	if !ok {
		return false
	}
	data = bytes.TrimSpace(data)
	if len(data) == 0 || data[0] != '{' {
		return false
	}
	var event struct {
		Choices []struct {
			Text  string `json:"text"`
			Delta struct {
				Content          string          `json:"content"`
				Reasoning        string          `json:"reasoning"`
				ReasoningContent string          `json:"reasoning_content"`
				ToolCalls        json.RawMessage `json:"tool_calls"`
			} `json:"delta"`
		} `json:"choices"`
	}
	if json.Unmarshal(data, &event) != nil {
		return false
	}
	for _, c := range event.Choices {
		d := c.Delta
		if c.Text != "" || d.Content != "" || d.Reasoning != "" || d.ReasoningContent != "" || (len(d.ToolCalls) > 0 && string(d.ToolCalls) != "null") {
			return true
		}
	}
	return false
}
