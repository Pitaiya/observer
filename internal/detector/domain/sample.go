package domain

import (
	"fmt"
	"math"
	"strings"
	"time"
)

// NumFeatures is the fixed dimensionality of the ML feature vector.
const NumFeatures = 4

// FeatureNames returns the ordered feature names matching Sample.Features().
func FeatureNames() [NumFeatures]string {
	return [NumFeatures]string{"latency_ms", "error_rate", "request_rate", "pod_health"}
}

// Sample holds a single validated health window for a service.
// ErrorRate and PodHealth are normalized ratios in [0, 1].
type Sample struct {
	ServiceID   string
	Timestamp   time.Time
	LatencyMS   float64
	ErrorRate   float64
	RequestRate float64
	PodHealth   float64
	Unavailable bool
}

// Features returns the ordered numeric feature vector used by anomaly detectors:
// [LatencyMS, ErrorRate, RequestRate, PodHealth].
func (s Sample) Features() [NumFeatures]float64 {
	return [NumFeatures]float64{s.LatencyMS, s.ErrorRate, s.RequestRate, s.PodHealth}
}

// Validate checks that s contains a non-empty ServiceID, finite numeric values,
// non-negative metrics, and ratios bounded to [0, 1].
func (s Sample) Validate() error {
	if strings.TrimSpace(s.ServiceID) == "" {
		return fmt.Errorf("%w: service_id is required", ErrInvalidSample)
	}

	checks := []struct {
		name  string
		value float64
		ratio bool
	}{
		{"latency_ms", s.LatencyMS, false},
		{"error_rate", s.ErrorRate, true},
		{"request_rate", s.RequestRate, false},
		{"pod_health", s.PodHealth, true},
	}

	for _, chk := range checks {
		if math.IsNaN(chk.value) || math.IsInf(chk.value, 0) {
			return fmt.Errorf("%w: %s must be finite", ErrInvalidSample, chk.name)
		}
		if chk.value < 0 {
			return fmt.Errorf("%w: %s must be >= 0", ErrInvalidSample, chk.name)
		}
		if chk.ratio && chk.value > 1 {
			return fmt.Errorf("%w: %s must be <= 1", ErrInvalidSample, chk.name)
		}
	}
	return nil
}

// ValidateWindow rejects an empty slice or any invalid sample within samples.
func ValidateWindow(samples []Sample) error {
	if len(samples) == 0 {
		return ErrEmptyWindow
	}
	for i, s := range samples {
		if err := s.Validate(); err != nil {
			return fmt.Errorf("window[%d]: %w", i, err)
		}
	}
	return nil
}
