package app

import (
	"errors"
	"slices"
	"testing"
	"time"

	"github.com/Pitaiya/observer/internal/detector/domain"
	"github.com/Pitaiya/observer/internal/detector/ports"
)

type fakeWindowStore struct {
	samples map[string][]domain.Sample
}

func newFakeWindowStore() *fakeWindowStore {
	return &fakeWindowStore{samples: make(map[string][]domain.Sample)}
}

func (s *fakeWindowStore) Push(sample domain.Sample) error {
	if err := sample.Validate(); err != nil {
		return err
	}
	s.samples[sample.ServiceID] = append(s.samples[sample.ServiceID], sample)
	return nil
}

func (s *fakeWindowStore) Len(serviceID string) int {
	return len(s.samples[serviceID])
}

func (s *fakeWindowStore) Snapshot(serviceID string) []domain.Sample {
	return slices.Clone(s.samples[serviceID])
}

func (s *fakeWindowStore) FeatureSnapshot(serviceID string) [][domain.NumFeatures]float64 {
	src := s.samples[serviceID]
	out := make([][domain.NumFeatures]float64, len(src))
	for i, sample := range src {
		out[i] = sample.Features()
	}
	return out
}

func (s *fakeWindowStore) ServiceIDs() []string {
	ids := make([]string, 0, len(s.samples))
	for id := range s.samples {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	return ids
}

type fakeRotatingScorer struct {
	rotations   []int
	lastDataLen int
	score       float64
	rotateErr   error
}

func (f *fakeRotatingScorer) AnomalyScore(_ [domain.NumFeatures]float64) (float64, error) {
	return f.score, nil
}

func (f *fakeRotatingScorer) RotateOldest(data [][domain.NumFeatures]float64, batchSize int) error {
	if f.rotateErr != nil {
		return f.rotateErr
	}
	f.rotations = append(f.rotations, batchSize)
	f.lastDataLen = len(data)
	return nil
}

func makeSample(serviceID string, latency float64) domain.Sample {
	return domain.Sample{
		ServiceID:   serviceID,
		Timestamp:   time.Unix(1000, 0),
		LatencyMS:   latency,
		ErrorRate:   0.01,
		RequestRate: 100,
		PodHealth:   1.0,
	}
}

func testConfig() domain.Config {
	cfg := domain.DefaultConfig()
	cfg.NumTrees = 10
	cfg.RotationInterval = 3
	cfg.RotationBatchSize = 2
	return cfg
}

func TestNewBaselineRotatorValidation(t *testing.T) {
	store := newFakeWindowStore()
	factory := func(_ [][domain.NumFeatures]float64) (ports.RotatingScorer, error) {
		return &fakeRotatingScorer{}, nil
	}

	badCfg := testConfig()
	badCfg.RotationInterval = 0
	if _, err := NewBaselineRotator(badCfg, store, factory); !errors.Is(err, domain.ErrInvalidConfig) {
		t.Fatalf("bad config err = %v, want ErrInvalidConfig", err)
	}
	if _, err := NewBaselineRotator(testConfig(), nil, factory); !errors.Is(err, domain.ErrInvalidConfig) {
		t.Fatalf("nil store err = %v, want ErrInvalidConfig", err)
	}
	if _, err := NewBaselineRotator(testConfig(), store, nil); !errors.Is(err, domain.ErrInvalidConfig) {
		t.Fatalf("nil factory err = %v, want ErrInvalidConfig", err)
	}
}

func TestBaselineRotatorCadenceAndFreezeResume(t *testing.T) {
	store := newFakeWindowStore()
	scorers := make(map[string]*fakeRotatingScorer)
	factory := func(_ [][domain.NumFeatures]float64) (ports.RotatingScorer, error) {
		sc := &fakeRotatingScorer{score: 0.42}
		scorers["api"] = sc
		return sc, nil
	}

	rotator, err := NewBaselineRotator(testConfig(), store, factory)
	if err != nil {
		t.Fatalf("NewBaselineRotator: %v", err)
	}

	// Score before initialization returns ErrModelNotReady.
	if _, err := rotator.Score("api", [domain.NumFeatures]float64{10, 0, 1, 1}); !errors.Is(err, domain.ErrModelNotReady) {
		t.Fatalf("Score before init err = %v, want ErrModelNotReady", err)
	}

	// Push 2 normal samples (interval K=3): no rotation yet.
	for i := range 2 {
		rotated, err := rotator.RecordNormal(makeSample("api", float64(10+i)))
		if err != nil {
			t.Fatalf("RecordNormal[%d]: %v", i, err)
		}
		if rotated {
			t.Fatalf("rotated early at sample %d", i+1)
		}
	}
	if got := len(scorers["api"].rotations); got != 0 {
		t.Fatalf("rotations = %d, want 0", got)
	}

	// Score delegates after initialization.
	score, err := rotator.Score("api", [domain.NumFeatures]float64{10, 0, 1, 1})
	if err != nil || score != 0.42 {
		t.Fatalf("Score = (%v, %v), want (0.42, nil)", score, err)
	}

	// Freeze during active anomaly: > K calls must not push, count, or rotate.
	rotator.SetAnomalyActive("api", true)
	if !rotator.IsFrozen("api") {
		t.Fatal("expected api to be frozen")
	}
	lenBeforeFreeze := store.Len("api")
	for range 5 {
		rotated, err := rotator.RecordNormal(makeSample("api", 9999))
		if err != nil {
			t.Fatalf("RecordNormal while frozen: %v", err)
		}
		if rotated {
			t.Fatal("rotated while frozen")
		}
	}
	if store.Len("api") != lenBeforeFreeze {
		t.Fatalf("store.Len mutated while frozen: got %d, want %d", store.Len("api"), lenBeforeFreeze)
	}
	if got := len(scorers["api"].rotations); got != 0 {
		t.Fatalf("rotations while frozen = %d, want 0", got)
	}

	// Resume: counter K paused at 2, so the very next normal sample triggers rotation.
	rotator.SetAnomalyActive("api", false)
	if rotator.IsFrozen("api") {
		t.Fatal("expected api to be unfrozen")
	}
	rotated, err := rotator.RecordNormal(makeSample("api", 12))
	if err != nil {
		t.Fatalf("RecordNormal after resume: %v", err)
	}
	if !rotated {
		t.Fatal("expected rotation on 3rd accumulated normal sample")
	}
	if !slices.Equal(scorers["api"].rotations, []int{2}) {
		t.Fatalf("rotations = %v, want [2]", scorers["api"].rotations)
	}
	if scorers["api"].lastDataLen != 3 {
		t.Fatalf("lastDataLen = %d, want 3", scorers["api"].lastDataLen)
	}

	// Next 2 normal samples do not rotate; 3rd rotates again.
	for i := range 2 {
		rotated, err := rotator.RecordNormal(makeSample("api", float64(13+i)))
		if err != nil || rotated {
			t.Fatalf("RecordNormal post-rotation[%d] = (%v, %v), want (false, nil)", i, rotated, err)
		}
	}
	rotated, err = rotator.RecordNormal(makeSample("api", 15))
	if err != nil || !rotated {
		t.Fatalf("RecordNormal 6th normal = (%v, %v), want (true, nil)", rotated, err)
	}
	if !slices.Equal(scorers["api"].rotations, []int{2, 2}) {
		t.Fatalf("rotations = %v, want [2 2]", scorers["api"].rotations)
	}
}

func TestBaselineRotatorServiceIsolation(t *testing.T) {
	store := newFakeWindowStore()
	created := 0
	factory := func(_ [][domain.NumFeatures]float64) (ports.RotatingScorer, error) {
		created++
		return &fakeRotatingScorer{}, nil
	}

	rotator, err := NewBaselineRotator(testConfig(), store, factory)
	if err != nil {
		t.Fatalf("NewBaselineRotator: %v", err)
	}

	rotator.SetAnomalyActive("svc-a", true)
	if !rotator.IsFrozen("svc-a") {
		t.Fatal("expected svc-a to be frozen")
	}
	if rotator.IsFrozen("svc-b") {
		t.Fatal("freezing svc-a must not freeze svc-b")
	}

	if _, err := rotator.RecordNormal(makeSample("svc-a", 10)); err != nil {
		t.Fatalf("RecordNormal svc-a: %v", err)
	}
	if store.Len("svc-a") != 0 {
		t.Fatalf("frozen svc-a stored %d samples, want 0", store.Len("svc-a"))
	}

	for i := range 3 {
		rotated, err := rotator.RecordNormal(makeSample("svc-b", float64(10+i)))
		if err != nil {
			t.Fatalf("RecordNormal svc-b[%d]: %v", i, err)
		}
		if i == 2 && !rotated {
			t.Fatal("expected svc-b to rotate on 3rd sample")
		}
	}
	if store.Len("svc-b") != 3 {
		t.Fatalf("svc-b stored %d samples, want 3", store.Len("svc-b"))
	}
	if created != 1 {
		t.Fatalf("scorers created = %d, want 1", created)
	}
}
