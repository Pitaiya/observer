package detector

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"time"
)

// AlertName identifies a canonical anomaly or availability alert emitted by the detector.
type AlertName string

const (
	// AlertUnavailable indicates a service has zero healthy capacity or is unreachable.
	AlertUnavailable AlertName = "unavailable"
	// AlertErrorRateAnomaly indicates an anomalous spike in request error rate.
	AlertErrorRateAnomaly AlertName = "error-rate-anomaly"
	// AlertLatencyAnomaly indicates an anomalous shift in request latency.
	AlertLatencyAnomaly AlertName = "latency-anomaly"
	// AlertPodHealthAnomaly indicates an anomalous degradation in pod health ratio.
	AlertPodHealthAnomaly AlertName = "pod-health-anomaly"
)

// IsValidAlertName reports whether name is one of the canonical alert names.
func IsValidAlertName(name AlertName) bool {
	return name.Valid()
}

// Valid reports whether a is one of the canonical alert names.
func (a AlertName) Valid() bool {
	switch a {
	case AlertUnavailable, AlertErrorRateAnomaly, AlertLatencyAnomaly, AlertPodHealthAnomaly:
		return true
	default:
		return false
	}
}

// AlertState represents the lifecycle state of a service's alert evaluation.
type AlertState string

const (
	// AlertStateNormal indicates the service is operating within expected baseline behavior.
	AlertStateNormal AlertState = "normal"
	// AlertStateFiring indicates an active anomaly or availability alert.
	AlertStateFiring AlertState = "firing"
	// AlertStateResolved indicates a previously firing alert has transitioned back to normal.
	AlertStateResolved AlertState = "resolved"
)

// Valid reports whether s is a recognized alert lifecycle state.
func (s AlertState) Valid() bool {
	switch s {
	case AlertStateNormal, AlertStateFiring, AlertStateResolved:
		return true
	default:
		return false
	}
}

// NumFeatures is the fixed dimensionality of the feature vector extracted from a Sample.
const NumFeatures = 4

// FeatureNames returns the ordered feature names matching Sample.Features().
func FeatureNames() [NumFeatures]string {
	return [NumFeatures]string{"latency_ms", "error_rate", "request_rate", "pod_health"}
}

var (
	// ErrInvalidSample indicates a Sample failed field validation.
	ErrInvalidSample = errors.New("invalid sample")
	// ErrEmptyWindow indicates a sample window contained no observations.
	ErrEmptyWindow = errors.New("empty sample window")
	// ErrInvalidConfig indicates a Config contains an invalid hyperparameter.
	ErrInvalidConfig = errors.New("invalid detector config")
)

// Sample holds a single observation of service health and traffic metrics.
//
// ErrorRate and PodHealth represent normalized ratios in [0, 1].
// LatencyMS and RequestRate must be finite non-negative numbers.
type Sample struct {
	ServiceID   string
	Timestamp   time.Time
	LatencyMS   float64
	ErrorRate   float64
	RequestRate float64
	PodHealth   float64
	Unavailable bool
}

// Features returns the 4-dimensional feature vector
// [LatencyMS, ErrorRate, RequestRate, PodHealth].
func (s Sample) Features() [NumFeatures]float64 {
	return [NumFeatures]float64{s.LatencyMS, s.ErrorRate, s.RequestRate, s.PodHealth}
}

// Validate checks that s has a non-empty ServiceID and valid, finite metric values.
func (s Sample) Validate() error {
	if strings.TrimSpace(s.ServiceID) == "" {
		return fmt.Errorf("%w: service_id must not be empty", ErrInvalidSample)
	}
	fields := []struct {
		name   string
		val    float64
		maxOne bool
	}{
		{"latency_ms", s.LatencyMS, false},
		{"error_rate", s.ErrorRate, true},
		{"request_rate", s.RequestRate, false},
		{"pod_health", s.PodHealth, true},
	}
	for _, f := range fields {
		if math.IsNaN(f.val) || math.IsInf(f.val, 0) {
			return fmt.Errorf("%w: %s must be finite", ErrInvalidSample, f.name)
		}
		if f.val < 0 {
			return fmt.Errorf("%w: %s must be >= 0", ErrInvalidSample, f.name)
		}
		if f.maxOne && f.val > 1.0 {
			return fmt.Errorf("%w: %s must be <= 1.0", ErrInvalidSample, f.name)
		}
	}
	return nil
}

// ValidateWindow verifies that samples is non-empty and every Sample passes Validate.
func ValidateWindow(samples []Sample) error {
	if len(samples) == 0 {
		return ErrEmptyWindow
	}
	for i, s := range samples {
		if err := s.Validate(); err != nil {
			return fmt.Errorf("sample[%d]: %w", i, err)
		}
	}
	return nil
}

// Config configures the Half-Space Trees detector, tree rotation, and alert hysteresis.
type Config struct {
	WindowSize         int
	NumTrees           int
	SubsampleSize      int
	RotationInterval   int
	RotationBatchSize  int
	WarmupSize         int
	FireConsecutive    int
	ResolveConsecutive int
	ScoreThreshold     float64
	Seed               int64
}

// DefaultConfig returns a Config populated with baseline hyperparameters.
func DefaultConfig() Config {
	return Config{
		WindowSize:         256,
		NumTrees:           100,
		SubsampleSize:      256,
		RotationInterval:   64,
		RotationBatchSize:  10,
		WarmupSize:         64,
		FireConsecutive:    3,
		ResolveConsecutive: 5,
		ScoreThreshold:     0.65,
	}
}

// Validate checks that all Config hyperparameters are within valid bounds.
func (c Config) Validate() error {
	positive := []struct {
		name string
		val  int
	}{
		{"window_size", c.WindowSize},
		{"num_trees", c.NumTrees},
		{"subsample_size", c.SubsampleSize},
		{"rotation_interval", c.RotationInterval},
		{"rotation_batch_size", c.RotationBatchSize},
		{"fire_consecutive", c.FireConsecutive},
		{"resolve_consecutive", c.ResolveConsecutive},
	}
	for _, p := range positive {
		if p.val <= 0 {
			return fmt.Errorf("%w: %s must be > 0", ErrInvalidConfig, p.name)
		}
	}
	if c.RotationBatchSize > c.NumTrees {
		return fmt.Errorf("%w: rotation_batch_size must be <= num_trees", ErrInvalidConfig)
	}
	if c.WarmupSize < 0 {
		return fmt.Errorf("%w: warmup_size must be >= 0", ErrInvalidConfig)
	}
	if !(c.ScoreThreshold > 0 && c.ScoreThreshold < 1) {
		return fmt.Errorf("%w: score_threshold must be in (0, 1)", ErrInvalidConfig)
	}
	return nil
}

// Result holds the evaluation outcome for a single Sample.
type Result struct {
	ServiceID     string
	Score         float64
	BaselineScore float64
	Alert         AlertName
	State         AlertState
	InWarmup      bool
	Firing        bool
	Timestamp     time.Time
}

// Detector evaluates service samples and produces anomaly or availability results.
type Detector interface {
	Evaluate(sample Sample) (Result, error)
}
