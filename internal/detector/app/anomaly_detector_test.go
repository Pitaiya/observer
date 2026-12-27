package app

import (
	"errors"
	"math"
	"testing"
	"time"

	"github.com/Pitaiya/observer/internal/detector/domain"
	"github.com/Pitaiya/observer/internal/detector/ports"
)

func detectorTestConfig() domain.Config {
	cfg := domain.DefaultConfig()
	cfg.NumTrees = 10
	cfg.RotationInterval = 10
	cfg.RotationBatchSize = 2
	cfg.WarmupSize = 3
	cfg.FireConsecutive = 3
	cfg.ResolveConsecutive = 2
	cfg.ScoreThreshold = 0.65
	return cfg
}

func makeDetectorSample(serviceID string, latency, errRate, reqRate, podHealth float64, unavailable bool) domain.Sample {
	return domain.Sample{
		ServiceID:   serviceID,
		Timestamp:   time.Unix(1000, 0),
		LatencyMS:   latency,
		ErrorRate:   errRate,
		RequestRate: reqRate,
		PodHealth:   podHealth,
		Unavailable: unavailable,
	}
}

func TestNewAnomalyDetectorValidation(t *testing.T) {
	store := newFakeWindowStore()
	factory := func(_ [][domain.NumFeatures]float64) (ports.RotatingScorer, error) {
		return &fakeRotatingScorer{}, nil
	}

	badCfg := detectorTestConfig()
	badCfg.ScoreThreshold = 1.5
	if _, err := NewAnomalyDetector(badCfg, store, factory); !errors.Is(err, domain.ErrInvalidConfig) {
		t.Fatalf("bad config err = %v, want ErrInvalidConfig", err)
	}
	if _, err := NewAnomalyDetector(detectorTestConfig(), nil, factory); !errors.Is(err, domain.ErrInvalidConfig) {
		t.Fatalf("nil store err = %v, want ErrInvalidConfig", err)
	}
	if _, err := NewAnomalyDetector(detectorTestConfig(), store, nil); !errors.Is(err, domain.ErrInvalidConfig) {
		t.Fatalf("nil factory err = %v, want ErrInvalidConfig", err)
	}
}

func TestAnomalyDetectorInvalidSampleDoesNotMutateState(t *testing.T) {
	store := newFakeWindowStore()
	factory := func(_ [][domain.NumFeatures]float64) (ports.RotatingScorer, error) {
		return &fakeRotatingScorer{score: 0.2}, nil
	}

	d, err := NewAnomalyDetector(detectorTestConfig(), store, factory)
	if err != nil {
		t.Fatalf("NewAnomalyDetector: %v", err)
	}

	invalid := makeDetectorSample("api", math.NaN(), 0, 100, 1.0, false)
	if _, err := d.Evaluate(invalid); !errors.Is(err, domain.ErrInvalidSample) {
		t.Fatalf("Evaluate(invalid) err = %v, want ErrInvalidSample", err)
	}
	if store.Len("api") != 0 {
		t.Fatalf("store.Len = %d after invalid sample, want 0", store.Len("api"))
	}
	if len(d.services) != 0 {
		t.Fatalf("services map mutated on invalid sample: len = %d", len(d.services))
	}
}

func TestAnomalyDetectorWarmupSuppressesMLAlerts(t *testing.T) {
	store := newFakeWindowStore()
	scorer := &fakeRotatingScorer{score: 0.99} // above threshold throughout warmup
	factory := func(_ [][domain.NumFeatures]float64) (ports.RotatingScorer, error) {
		return scorer, nil
	}

	d, err := NewAnomalyDetector(detectorTestConfig(), store, factory)
	if err != nil {
		t.Fatalf("NewAnomalyDetector: %v", err)
	}

	for i := range 3 {
		res, err := d.Evaluate(makeDetectorSample("api", 50, 0.01, 100, 1.0, false))
		if err != nil {
			t.Fatalf("Evaluate warmup[%d]: %v", i, err)
		}
		if !res.InWarmup {
			t.Fatalf("warmup[%d] InWarmup = false, want true", i)
		}
		if res.Firing || res.Alert != "" || res.State != domain.AlertStateNormal {
			t.Fatalf("warmup[%d] emitted alert: %+v", i, res)
		}
	}
	if store.Len("api") != 3 {
		t.Fatalf("store.Len after warmup = %d, want 3", store.Len("api"))
	}
}

func TestAnomalyDetectorHysteresisAndRotatorFreeze(t *testing.T) {
	store := newFakeWindowStore()
	scorer := &fakeRotatingScorer{score: 0.2}
	factory := func(_ [][domain.NumFeatures]float64) (ports.RotatingScorer, error) {
		return scorer, nil
	}

	d, err := NewAnomalyDetector(detectorTestConfig(), store, factory)
	if err != nil {
		t.Fatalf("NewAnomalyDetector: %v", err)
	}

	// Complete warmup (3 samples).
	for i := range 3 {
		if _, err := d.Evaluate(makeDetectorSample("api", 50+float64(i), 0.01, 100, 1.0, false)); err != nil {
			t.Fatalf("warmup[%d]: %v", i, err)
		}
	}

	// Transient spike (< N=3): 2 anomalous windows must not fire and must not
	// be written into the baseline store.
	scorer.score = 0.9
	for i := range 2 {
		res, err := d.Evaluate(makeDetectorSample("api", 500, 0.5, 100, 1.0, false))
		if err != nil {
			t.Fatalf("spike[%d]: %v", i, err)
		}
		if res.Firing || res.State != domain.AlertStateNormal {
			t.Fatalf("transient spike[%d] should not fire: %+v", i, res)
		}
	}
	if store.Len("api") != 3 {
		t.Fatalf("transient anomalies polluted baseline: len = %d, want 3", store.Len("api"))
	}

	// Normal window resets streak and records baseline score EMA.
	scorer.score = 0.2
	res, err := d.Evaluate(makeDetectorSample("api", 51, 0.01, 100, 1.0, false))
	if err != nil {
		t.Fatalf("normal after spike: %v", err)
	}
	if res.Firing || res.State != domain.AlertStateNormal {
		t.Fatalf("normal after spike unexpected result: %+v", res)
	}
	if res.BaselineScore != 0.2 {
		t.Fatalf("BaselineScore = %v, want 0.2", res.BaselineScore)
	}
	lenBeforeIncident := store.Len("api")

	// Sustained anomaly (N=3 consecutive): fires on the 3rd and freezes rotator.
	scorer.score = 0.92
	for i := range 2 {
		res, err := d.Evaluate(makeDetectorSample("api", 50, 0.8, 100, 1.0, false))
		if err != nil {
			t.Fatalf("sustained[%d]: %v", i, err)
		}
		if res.Firing {
			t.Fatalf("fired early at anomaly %d: %+v", i+1, res)
		}
	}

	res, err = d.Evaluate(makeDetectorSample("api", 50, 0.8, 100, 1.0, false))
	if err != nil {
		t.Fatalf("sustained[2]: %v", err)
	}
	if !res.Firing || res.State != domain.AlertStateFiring {
		t.Fatalf("expected firing on 3rd anomaly, got %+v", res)
	}
	if res.Alert != domain.AlertErrorRateAnomaly || !domain.IsValidAlertName(res.Alert) {
		t.Fatalf("expected canonical %q, got %q", domain.AlertErrorRateAnomaly, res.Alert)
	}
	if !d.rotator.IsFrozen("api") {
		t.Fatal("expected rotator to be frozen while firing")
	}

	// Single normal window (< M=2) stays firing and keeps rotator frozen.
	scorer.score = 0.15
	res, err = d.Evaluate(makeDetectorSample("api", 50, 0.01, 100, 1.0, false))
	if err != nil {
		t.Fatalf("recovery[0]: %v", err)
	}
	if !res.Firing || res.State != domain.AlertStateFiring || res.Alert != domain.AlertErrorRateAnomaly {
		t.Fatalf("expected still firing on 1st normal window, got %+v", res)
	}
	if !d.rotator.IsFrozen("api") {
		t.Fatal("expected rotator to remain frozen until M consecutive normals")
	}
	if store.Len("api") != lenBeforeIncident {
		t.Fatalf("baseline mutated while firing: len = %d, want %d", store.Len("api"), lenBeforeIncident)
	}

	// 2nd normal window (M=2) resolves alert and unfreezes rotator.
	res, err = d.Evaluate(makeDetectorSample("api", 50, 0.01, 100, 1.0, false))
	if err != nil {
		t.Fatalf("recovery[1]: %v", err)
	}
	if res.Firing || res.State != domain.AlertStateResolved {
		t.Fatalf("expected resolved on 2nd normal window, got %+v", res)
	}
	if res.Alert != domain.AlertErrorRateAnomaly || !domain.IsValidAlertName(res.Alert) {
		t.Fatalf("expected resolved alert %q, got %q", domain.AlertErrorRateAnomaly, res.Alert)
	}
	if d.rotator.IsFrozen("api") {
		t.Fatal("expected rotator to be unfrozen after resolve")
	}
	if store.Len("api") != lenBeforeIncident+1 {
		t.Fatalf("resolved normal sample not recorded: len = %d, want %d", store.Len("api"), lenBeforeIncident+1)
	}
}

func TestAnomalyDetectorImmediateUnavailableDuringWarmupAndRecovery(t *testing.T) {
	store := newFakeWindowStore()
	factory := func(_ [][domain.NumFeatures]float64) (ports.RotatingScorer, error) {
		return &fakeRotatingScorer{score: 0.1}, nil
	}

	d, err := NewAnomalyDetector(detectorTestConfig(), store, factory)
	if err != nil {
		t.Fatalf("NewAnomalyDetector: %v", err)
	}

	// First ever sample is unavailable: must bypass warmup and N hysteresis.
	res, err := d.Evaluate(makeDetectorSample("api", 0, 1.0, 0, 0, true))
	if err != nil {
		t.Fatalf("Evaluate(unavailable): %v", err)
	}
	if !res.Firing || res.State != domain.AlertStateFiring || res.Alert != domain.AlertUnavailable {
		t.Fatalf("expected immediate unavailable firing, got %+v", res)
	}
	if !res.InWarmup {
		t.Fatalf("expected InWarmup = true, got false")
	}
	if !d.rotator.IsFrozen("api") {
		t.Fatal("expected rotator frozen on unavailable")
	}
	if !domain.IsValidAlertName(res.Alert) {
		t.Fatalf("non-canonical alert %q", res.Alert)
	}

	// 1st healthy window (< M=2): stays firing.
	res, err = d.Evaluate(makeDetectorSample("api", 50, 0, 100, 1.0, false))
	if err != nil {
		t.Fatalf("healthy[0]: %v", err)
	}
	if !res.Firing || res.State != domain.AlertStateFiring || res.Alert != domain.AlertUnavailable {
		t.Fatalf("expected still firing on 1st healthy window, got %+v", res)
	}

	// 2nd healthy window (M=2): resolves unavailable and unfreezes rotator.
	res, err = d.Evaluate(makeDetectorSample("api", 50, 0, 100, 1.0, false))
	if err != nil {
		t.Fatalf("healthy[1]: %v", err)
	}
	if res.Firing || res.State != domain.AlertStateResolved || res.Alert != domain.AlertUnavailable {
		t.Fatalf("expected resolved unavailable on 2nd healthy window, got %+v", res)
	}
	if d.rotator.IsFrozen("api") {
		t.Fatal("expected rotator unfrozen after unavailable resolved")
	}
}
