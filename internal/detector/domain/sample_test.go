package domain

import (
	"errors"
	"math"
	"reflect"
	"testing"
	"time"
)

func validSample() Sample {
	return Sample{
		ServiceID:   "svc-api",
		Timestamp:   time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC),
		LatencyMS:   42.5,
		ErrorRate:   0.02,
		RequestRate: 120.0,
		PodHealth:   1.0,
	}
}

func TestSampleFeatures(t *testing.T) {
	s := validSample()
	got := s.Features()
	want := [NumFeatures]float64{42.5, 0.02, 120.0, 1.0}
	if got != want {
		t.Fatalf("Features() = %v, want %v", got, want)
	}
	wantNames := [NumFeatures]string{"latency_ms", "error_rate", "request_rate", "pod_health"}
	if gotNames := FeatureNames(); !reflect.DeepEqual(gotNames, wantNames) {
		t.Fatalf("FeatureNames() = %v, want %v", gotNames, wantNames)
	}
}

func TestSampleValidate(t *testing.T) {
	if err := validSample().Validate(); err != nil {
		t.Fatalf("valid sample returned unexpected error: %v", err)
	}

	cases := []struct {
		name   string
		mutate func(*Sample)
	}{
		{"empty service id", func(s *Sample) { s.ServiceID = "" }},
		{"whitespace service id", func(s *Sample) { s.ServiceID = "   \t" }},
		{"NaN latency", func(s *Sample) { s.LatencyMS = math.NaN() }},
		{"+Inf latency", func(s *Sample) { s.LatencyMS = math.Inf(1) }},
		{"-Inf latency", func(s *Sample) { s.LatencyMS = math.Inf(-1) }},
		{"NaN error rate", func(s *Sample) { s.ErrorRate = math.NaN() }},
		{"+Inf request rate", func(s *Sample) { s.RequestRate = math.Inf(1) }},
		{"-Inf pod health", func(s *Sample) { s.PodHealth = math.Inf(-1) }},
		{"negative latency", func(s *Sample) { s.LatencyMS = -1 }},
		{"negative error rate", func(s *Sample) { s.ErrorRate = -0.01 }},
		{"negative request rate", func(s *Sample) { s.RequestRate = -0.5 }},
		{"negative pod health", func(s *Sample) { s.PodHealth = -0.1 }},
		{"error rate > 1", func(s *Sample) { s.ErrorRate = 1.01 }},
		{"pod health > 1", func(s *Sample) { s.PodHealth = 1.5 }},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := validSample()
			tc.mutate(&s)
			if err := s.Validate(); !errors.Is(err, ErrInvalidSample) {
				t.Fatalf("Validate() err = %v, want ErrInvalidSample", err)
			}
		})
	}
}

func TestValidateWindow(t *testing.T) {
	if err := ValidateWindow(nil); !errors.Is(err, ErrEmptyWindow) {
		t.Fatalf("nil window err = %v, want ErrEmptyWindow", err)
	}
	if err := ValidateWindow([]Sample{}); !errors.Is(err, ErrEmptyWindow) {
		t.Fatalf("empty window err = %v, want ErrEmptyWindow", err)
	}
	if err := ValidateWindow([]Sample{validSample()}); err != nil {
		t.Fatalf("valid window returned unexpected error: %v", err)
	}
	bad := validSample()
	bad.LatencyMS = math.NaN()
	if err := ValidateWindow([]Sample{validSample(), bad}); !errors.Is(err, ErrInvalidSample) {
		t.Fatalf("window with invalid sample err = %v, want ErrInvalidSample", err)
	}
}
