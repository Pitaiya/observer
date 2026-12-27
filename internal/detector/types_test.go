package detector

import (
	"errors"
	"math"
	"testing"
	"time"
)

func validSample() Sample {
	return Sample{
		ServiceID:   "checkout-api",
		Timestamp:   time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC),
		LatencyMS:   42.5,
		ErrorRate:   0.02,
		RequestRate: 120.0,
		PodHealth:   1.0,
	}
}

func TestAlertNameCatalog(t *testing.T) {
	valid := []AlertName{
		AlertUnavailable,
		AlertErrorRateAnomaly,
		AlertLatencyAnomaly,
		AlertPodHealthAnomaly,
	}
	expected := []string{
		"unavailable",
		"error-rate-anomaly",
		"latency-anomaly",
		"pod-health-anomaly",
	}
	for i, name := range valid {
		if string(name) != expected[i] {
			t.Fatalf("alert %d = %q, want %q", i, name, expected[i])
		}
		if !name.Valid() || !IsValidAlertName(name) {
			t.Errorf("expected %q to be valid", name)
		}
	}

	invalid := []AlertName{"", "unknown", "latency_anomaly", "cpu-anomaly"}
	for _, name := range invalid {
		if name.Valid() || IsValidAlertName(name) {
			t.Errorf("expected %q to be invalid", name)
		}
	}
}

func TestAlertStateValid(t *testing.T) {
	for _, s := range []AlertState{AlertStateNormal, AlertStateFiring, AlertStateResolved} {
		if !s.Valid() {
			t.Errorf("expected state %q to be valid", s)
		}
	}
	for _, s := range []AlertState{"", "pending", "unknown"} {
		if s.Valid() {
			t.Errorf("expected state %q to be invalid", s)
		}
	}
}

func TestSampleFeatures(t *testing.T) {
	s := Sample{
		ServiceID:   "svc",
		LatencyMS:   12.5,
		ErrorRate:   0.1,
		RequestRate: 300.0,
		PodHealth:   0.75,
	}
	got := s.Features()
	want := [NumFeatures]float64{12.5, 0.1, 300.0, 0.75}
	if len(got) != NumFeatures {
		t.Fatalf("len(Features()) = %d, want %d", len(got), NumFeatures)
	}
	if got != want {
		t.Fatalf("Features() = %v, want %v", got, want)
	}
	names := FeatureNames()
	if names != [NumFeatures]string{"latency_ms", "error_rate", "request_rate", "pod_health"} {
		t.Fatalf("FeatureNames() = %v", names)
	}
}

func TestSampleValidate(t *testing.T) {
	if err := validSample().Validate(); err != nil {
		t.Fatalf("valid sample failed: %v", err)
	}

	boundary := validSample()
	boundary.LatencyMS = 0
	boundary.ErrorRate = 0
	boundary.RequestRate = 0
	boundary.PodHealth = 0
	if err := boundary.Validate(); err != nil {
		t.Fatalf("zero boundary sample failed: %v", err)
	}
	boundary.ErrorRate = 1.0
	boundary.PodHealth = 1.0
	if err := boundary.Validate(); err != nil {
		t.Fatalf("unit upper bound sample failed: %v", err)
	}

	tests := []struct {
		name   string
		mutate func(*Sample)
	}{
		{"empty service id", func(s *Sample) { s.ServiceID = "" }},
		{"whitespace service id", func(s *Sample) { s.ServiceID = "   \t\n" }},
		{"NaN latency", func(s *Sample) { s.LatencyMS = math.NaN() }},
		{"+Inf latency", func(s *Sample) { s.LatencyMS = math.Inf(1) }},
		{"-Inf latency", func(s *Sample) { s.LatencyMS = math.Inf(-1) }},
		{"NaN error rate", func(s *Sample) { s.ErrorRate = math.NaN() }},
		{"+Inf request rate", func(s *Sample) { s.RequestRate = math.Inf(1) }},
		{"-Inf pod health", func(s *Sample) { s.PodHealth = math.Inf(-1) }},
		{"negative latency", func(s *Sample) { s.LatencyMS = -0.1 }},
		{"negative error rate", func(s *Sample) { s.ErrorRate = -0.01 }},
		{"negative request rate", func(s *Sample) { s.RequestRate = -1 }},
		{"negative pod health", func(s *Sample) { s.PodHealth = -0.5 }},
		{"error rate > 1", func(s *Sample) { s.ErrorRate = 1.01 }},
		{"pod health > 1", func(s *Sample) { s.PodHealth = 1.5 }},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s := validSample()
			tc.mutate(&s)
			err := s.Validate()
			if !errors.Is(err, ErrInvalidSample) {
				t.Fatalf("Validate() error = %v, want ErrInvalidSample", err)
			}
		})
	}
}

func TestValidateWindow(t *testing.T) {
	if err := ValidateWindow(nil); !errors.Is(err, ErrEmptyWindow) {
		t.Fatalf("ValidateWindow(nil) = %v, want ErrEmptyWindow", err)
	}
	if err := ValidateWindow([]Sample{}); !errors.Is(err, ErrEmptyWindow) {
		t.Fatalf("ValidateWindow([]) = %v, want ErrEmptyWindow", err)
	}

	if err := ValidateWindow([]Sample{validSample(), validSample()}); err != nil {
		t.Fatalf("ValidateWindow(valid) = %v", err)
	}

	bad := validSample()
	bad.ErrorRate = 2.0
	err := ValidateWindow([]Sample{validSample(), bad})
	if !errors.Is(err, ErrInvalidSample) {
		t.Fatalf("ValidateWindow(with invalid) = %v, want ErrInvalidSample", err)
	}
}

func TestConfigValidate(t *testing.T) {
	if err := DefaultConfig().Validate(); err != nil {
		t.Fatalf("DefaultConfig().Validate() = %v", err)
	}

	zeroWarmup := DefaultConfig()
	zeroWarmup.WarmupSize = 0
	if err := zeroWarmup.Validate(); err != nil {
		t.Fatalf("zero WarmupSize should be allowed: %v", err)
	}

	tests := []struct {
		name   string
		mutate func(*Config)
	}{
		{"zero window size", func(c *Config) { c.WindowSize = 0 }},
		{"negative num trees", func(c *Config) { c.NumTrees = -1 }},
		{"zero subsample size", func(c *Config) { c.SubsampleSize = 0 }},
		{"zero rotation interval", func(c *Config) { c.RotationInterval = 0 }},
		{"zero rotation batch", func(c *Config) { c.RotationBatchSize = 0 }},
		{"rotation batch > num trees", func(c *Config) { c.RotationBatchSize = c.NumTrees + 1 }},
		{"negative warmup", func(c *Config) { c.WarmupSize = -1 }},
		{"zero fire consecutive", func(c *Config) { c.FireConsecutive = 0 }},
		{"zero resolve consecutive", func(c *Config) { c.ResolveConsecutive = 0 }},
		{"threshold <= 0", func(c *Config) { c.ScoreThreshold = 0 }},
		{"threshold >= 1", func(c *Config) { c.ScoreThreshold = 1 }},
		{"threshold NaN", func(c *Config) { c.ScoreThreshold = math.NaN() }},
		{"threshold +Inf", func(c *Config) { c.ScoreThreshold = math.Inf(1) }},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := DefaultConfig()
			tc.mutate(&cfg)
			err := cfg.Validate()
			if !errors.Is(err, ErrInvalidConfig) {
				t.Fatalf("Validate() error = %v, want ErrInvalidConfig", err)
			}
		})
	}
}
