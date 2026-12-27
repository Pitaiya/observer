package app

import (
	"fmt"
	"sync"

	"github.com/Pitaiya/observer/internal/detector/domain"
	"github.com/Pitaiya/observer/internal/detector/ports"
)

// ScorerFactory constructs a RotatingScorer from a service's initial baseline
// window snapshot. Injecting this factory keeps the app layer decoupled from
// concrete ML adapters (such as IsolationForest).
type ScorerFactory func(data [][domain.NumFeatures]float64) (ports.RotatingScorer, error)

// serviceRotationState tracks baseline evolution for a single service_id.
// Keeping this state per service ensures an incident in one service never
// freezes or contaminates another service's model.
type serviceRotationState struct {
	// scorer holds the service's active anomaly-scoring model (e.g., an
	// IsolationForest). It remains nil until the first normal baseline snapshot
	// is used to initialize it via ScorerFactory.
	scorer ports.RotatingScorer

	// normalSinceRotation counts how many validated normal samples have been
	// recorded since the last tree rotation (progress toward RotationInterval K).
	normalSinceRotation int

	// frozen pauses baseline writes and tree rotation while the service has an
	// active anomaly, preventing incident traffic from poisoning the model.
	frozen bool
}

// BaselineRotator coordinates per-service baseline window updates and
// incremental FIFO tree rotation in the hexagonal application layer.
//
// It sits between two driven ports:
//   - ports.WindowStore: stores the bounded sliding window of normal samples.
//   - ports.RotatingScorer: scores points and rotates its oldest trees.
//
// Every cfg.RotationInterval (K) normal samples, it replaces the oldest
// cfg.RotationBatchSize trees using the current baseline snapshot. Whenever a
// service is marked as having an active anomaly, both window updates and
// rotations are frozen until recovery.
type BaselineRotator struct {
	mu       sync.Mutex
	cfg      domain.Config
	store    ports.WindowStore
	factory  ScorerFactory
	services map[string]*serviceRotationState
}

// NewBaselineRotator constructs a BaselineRotator after validating cfg and
// rejecting nil store or factory dependencies.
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

// RecordNormal records a validated normal sample for sample.ServiceID and
// triggers incremental tree rotation when the rotation interval K is reached.
//
// Flow:
//  1. Validate sample before locking or mutating any state.
//  2. If the service is frozen (active anomaly), exit early without writing to
//     the baseline store, advancing K, or rotating any trees.
//  3. Append the sample to the sliding window store.
//  4. Lazily build the service's scorer if it does not exist yet.
//  5. Increment normalSinceRotation; once it reaches cfg.RotationInterval (K),
//     rotate the oldest cfg.RotationBatchSize trees and reset the counter.
func (r *BaselineRotator) RecordNormal(sample domain.Sample) (rotated bool, err error) {
	if err := sample.Validate(); err != nil {
		return false, err
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	state := r.stateLocked(sample.ServiceID)
	if state.frozen {
		// Active incident: do not let anomalous data enter the baseline or
		// push out healthy trees.
		return false, nil
	}

	if err := r.store.Push(sample); err != nil {
		return false, err
	}

	// Build the initial model only when a valid baseline snapshot exists.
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
		// Refresh only the oldest subset of trees so the model adapts smoothly
		// to gradual traffic drift instead of rebuilding the entire forest.
		if err := state.scorer.RotateOldest(r.store.FeatureSnapshot(sample.ServiceID), r.cfg.RotationBatchSize); err != nil {
			return false, err
		}
		state.normalSinceRotation = 0
		return true, nil
	}
	return false, nil
}

// SetAnomalyActive freezes (active == true) or unfreezes (active == false)
// baseline updates and tree rotation for serviceID.
//
// It intentionally preserves normalSinceRotation so that, after recovery, the
// rotation schedule resumes exactly where it paused instead of restarting K.
func (r *BaselineRotator) SetAnomalyActive(serviceID string, active bool) {
	r.mu.Lock()
	defer r.mu.Unlock()

	r.stateLocked(serviceID).frozen = active
}

// IsFrozen reports whether baseline updates and tree rotation are currently
// paused for serviceID. Unknown services are treated as not frozen without
// allocating map state.
func (r *BaselineRotator) IsFrozen(serviceID string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()

	state := r.services[serviceID]
	return state != nil && state.frozen
}

// Score evaluates point using the service's current RotatingScorer.
// It returns domain.ErrModelNotReady if no scorer has been initialized yet for
// serviceID (for example, before the first baseline window is recorded).
func (r *BaselineRotator) Score(serviceID string, point [domain.NumFeatures]float64) (float64, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	state := r.services[serviceID]
	if state == nil || state.scorer == nil {
		return 0, domain.ErrModelNotReady
	}
	return state.scorer.AnomalyScore(point)
}

// stateLocked returns the existing state for serviceID or creates an empty one.
// Callers must hold r.mu.
func (r *BaselineRotator) stateLocked(serviceID string) *serviceRotationState {
	state, ok := r.services[serviceID]
	if !ok {
		state = &serviceRotationState{}
		r.services[serviceID] = state
	}
	return state
}
