package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"
)

func TestRentHardwareReport(t *testing.T) {
	nvidia := map[string]any{"cpu": "AMD EPYC", "ramGb": 64}
	applyNvidiaSMIHardware(nvidia, "NVIDIA GeForce RTX 4090, 24564\nNVIDIA GeForce RTX 3090, 24576\n")
	report := rentHardwareReport(nvidia)
	gpus := report["gpus"].([]map[string]any)
	if len(gpus) != 2 || gpus[1]["name"] != "NVIDIA GeForce RTX 3090" || gpus[1]["vramGb"] != 24.0 || report["ramGb"] != 64 {
		t.Fatalf("two cards: %v", report)
	}
	tt := map[string]any{}
	applyTenstorrentBoards(tt, []string{"p300c", "p300c", "p300c", "p300c"}) // a QuietBox 2: two cards of two chips
	if gpus := rentHardwareReport(tt)["gpus"].([]map[string]any); len(gpus) != 2 || gpus[0]["name"] != "Tenstorrent P300" {
		t.Fatalf("one entry per card: %v", gpus)
	}
	mac := rentHardwareReport(map[string]any{"hwClass": "UNIFIED", "cpu": "Apple M3 Ultra", "unifiedMemoryGb": 256, "chipFamily": "M3"})
	if want := map[string]any{"hwClass": "UNIFIED", "chip": "Apple M3 Ultra", "cpu": "Apple M3 Ultra", "unifiedMemoryGb": 256}; !reflect.DeepEqual(mac, want) {
		t.Fatalf("Mac: %v", mac)
	}
}

func TestRentTargetIsLocal(t *testing.T) {
	for target, want := range map[string]bool{"http://127.0.0.1:8000": true, "http://localhost:7777": true, "http://[::1]:1": true, "http://192.0.2.7:8000": false, "https://api.example.com": false} {
		if got := rentTargetIsLocal(target); got != want {
			t.Errorf("%s: %v", target, got)
		}
	}
}

func TestRentReportHardware(t *testing.T) {
	answers := map[string]string{
		"/api/rentals/same/hardware":  `{"check":"MATCH","listed":"1× A","detected":"1× A"}`,
		"/api/rentals/other/hardware": `{"check":"MISMATCH","listed":"1× B","detected":"1× A"}`,
		"/api/rentals/empty/hardware": `{"check":"MATCH","filled":true,"listed":"1× A","detected":"1× A"}`,
	}
	site := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if r.Method != http.MethodPost || r.Header.Get("Authorization") != "Bearer bhk_x" || json.NewDecoder(r.Body).Decode(&body) != nil || body["hwClass"] != "CPU_ONLY" {
			t.Errorf("request %s %s %v", r.Method, r.URL.Path, body)
		}
		if answer, ok := answers[r.URL.Path]; ok {
			w.Write([]byte(answer))
			return
		}
		http.NotFound(w, r)
	}))
	defer site.Close()
	got := []string{}
	cfg := rentHostConfig{SiteURL: site.URL, APIKey: "bhk_x", Client: site.Client(), Listings: []string{"same", "old-site", "other", "empty"},
		Status: func(event string, fields map[string]any) { got = append(got, event+" "+fields["listing"].(string)) }}
	rentReportHardware(context.Background(), cfg, map[string]any{"hwClass": "CPU_ONLY", "cpu": "x"})
	want := []string{"rent_host_hardware_ok same", "rent_host_hardware_mismatch other", "rent_host_hardware_filled empty"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}
