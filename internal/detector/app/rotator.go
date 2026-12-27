package app

import (
	"fmt"
	"sync"

	"github.com/Pitaiya/observer/internal/detector/domain"
	"github.com/Pitaiya/observer/internal/detector/ports"
)

// ScorerFactory builds a RotatingScorer from an initial baseline window snapshot.
type ScorerFactory func(data [][domain.NumFeatures]float64) (ports.RotatingScorer, error)

type serviceRotationState struct {
	scorer              ports.RotatingScorer
	normalSinceRotation int
	frozen              bool
}

// BaselineRotator coordinates per-service baseline window updates and
// incremental FIFO tree rotation every cfg.RotationInterval normal samples.
// When a service is marked as having an active anomaly, baseline updates and
// rotations are frozen to prevent poisoning the model.
type BaselineRotator struct {
	mu       sync.Mutex
	cfg      domain.Config
	store    ports.WindowStore
	factory  ScorerFactory
	services map[string]*serviceRotationState
}

// NewBaselineRotator constructs a BaselineRotator after validating cfg and
// rejecting nil dependencies.
func NewBaselineRotator(cfg domain.Config, store ports.WindowStore, factory ScorerFactory) (*BaselineRotator, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if store == nil {
		return nil, fmt.Errorf("%w: window store is required", domain.ErrInvalidConfig)
	}
	if factory == nil {
		return nil, fmt.Errorf("%w: scorer factory is required", domain.ErrInvalidConfig)
	}
	return &BaselineRotator{
		cfg:      cfg,
		store:    store,
		factory:  factory,
		services: make(map[string]*serviceRotationState),
	}, nil
}

// RecordNormal appends a validated normal sample to the service's baseline
// window, lazily initializes its scorer, and rotates the oldest trees every
// cfg.RotationInterval normal samples. While frozen, it returns (false, nil)
// without touching the store, counter, or model.
func (r *BaselineRotator) RecordNormal(sample domain.Sample) (rotated bool, err error) {
	if err := sample.Validate(); err != nil {
		return false, err
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	state := r.stateLocked(sample.ServiceID)
	if state.frozen {
		return false, nil
	}

	if err := r.store.Push(sample); err != nil {
		return false, err
	}

	if state.scorer == nil {
		scorer, err := r.factory(r.store.FeatureSnapshot(sample.ServiceID))
		if err != nil {
			return false, err
		}
		if scorer == nil {
			return false, fmt.Errorf("%w: scorer factory returned nil", domain.ErrInvalidConfig)
		}
		state.scorer = scorer
	}

	state.normalSinceRotation++
	if state.normalSinceRotation >= r.cfg.RotationInterval {
		if err := state.scorer.RotateOldest(r.store.FeatureSnapshot(sample.ServiceID), r.cfg.RotationBatchSize); err != nil {
			return false, err
		}
		state.normalSinceRotation = 0
		return true, nil
	}
	return false, nil
}

// SetAnomalyActive toggles the baseline freeze for serviceID without resetting
// the rotation counter K, so rotation resumes from where it paused once active
// returns to false.
func (r *BaselineRotator) SetAnomalyActive(serviceID string, active bool) {
	r.mu.Lock()
	defer r.mu.Unlock()

	r.stateLocked(serviceID).frozen = active
}

// IsFrozen reports whether baseline updates and tree rotation are currently
// paused for serviceID.
func (r *BaselineRotator) IsFrozen(serviceID string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()

	state := r.services[serviceID]
	return state != nil && state.frozen
}

// Score delegates scoring to the service's initialized RotatingScorer, or
// returns domain.ErrModelNotReady if no scorer exists yet.
func (r *BaselineRotator) Score(serviceID string, point [domain.NumFeatures]float64) (float64, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	state := r.services[serviceID]
	if state == nil || state.scorer == nil {
		return 0, domain.ErrModelNotReady
	}
	return state.scorer.AnomalyScore(point)
}

func (r *BaselineRotator) stateLocked(serviceID string) *serviceRotationState {
	state, ok := r.services[serviceID]
	if !ok {
		state = &serviceRotationState{}
		r.services[serviceID] = state
	}
	return state
}
