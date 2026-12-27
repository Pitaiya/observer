package app

import (
	"errors"
	"sync"

	"github.com/Pitaiya/observer/internal/detector/domain"
	"github.com/Pitaiya/observer/internal/detector/ports"
)

const baselineScoreAlpha = 0.1

type serviceDetectorState struct {
	seenSamples          int
	consecutiveAnomalies int
	consecutiveNormals   int
	firing               bool
	activeAlert          domain.AlertName
	baselineScore        float64
	hasBaselineScore     bool
}

// AnomalyDetector orchestrates per-service warmup, deterministic unavailable
// fallback, fire/resolve hysteresis, dominant signal attribution, and baseline
// rotation freezing via BaselineRotator.
type AnomalyDetector struct {
	mu       sync.Mutex
	cfg      domain.Config
	store    ports.WindowStore
	rotator  *BaselineRotator
	services map[string]*serviceDetectorState
}

var _ ports.Detector = (*AnomalyDetector)(nil)

// NewAnomalyDetector builds an AnomalyDetector after validating cfg and
// rejecting nil store or factory dependencies.
func NewAnomalyDetector(cfg domain.Config, store ports.WindowStore, factory ScorerFactory) (*AnomalyDetector, error) {
	rotator, err := NewBaselineRotator(cfg, store, factory)
	if err != nil {
		return nil, err
	}
	return &AnomalyDetector{
		cfg:      cfg,
		store:    store,
		rotator:  rotator,
		services: make(map[string]*serviceDetectorState),
	}, nil
}

// Evaluate processes a single service sample and returns its alert lifecycle
// result. Invalid samples return an error without mutating internal state.
func (d *AnomalyDetector) Evaluate(sample domain.Sample) (domain.Result, error) {
	if err := sample.Validate(); err != nil {
		return domain.Result{}, err
	}

	d.mu.Lock()
	defer d.mu.Unlock()

	state := d.stateLocked(sample.ServiceID)
	baseResult := domain.Result{
		ServiceID:     sample.ServiceID,
		BaselineScore: state.baselineScore,
		Timestamp:     sample.Timestamp,
	}

	// Deterministic fallback: service unavailability always fires immediately,
	// bypassing both warmup and the N-window hysteresis delay.
	if sample.Unavailable {
		d.rotator.SetAnomalyActive(sample.ServiceID, true)
		state.firing = true
		state.activeAlert = domain.AlertUnavailable
		state.consecutiveNormals = 0
		state.consecutiveAnomalies = 0

		baseResult.Score = 1.0
		baseResult.Alert = domain.AlertUnavailable
		baseResult.State = domain.AlertStateFiring
		baseResult.InWarmup = state.seenSamples < d.cfg.WarmupSize
		baseResult.Firing = true
		return baseResult, nil
	}

	// Warmup phase suppresses all ML alerts while collecting baseline windows.
	// If an unavailable alert is already firing, require M healthy windows to
	// resolve it so the service never gets stuck firing after recovering.
	if state.seenSamples < d.cfg.WarmupSize {
		baseResult.InWarmup = true
		if state.firing {
			return d.handleRecoveryLocked(sample, state, baseResult, true)
		}
		d.rotator.SetAnomalyActive(sample.ServiceID, false)
		state.seenSamples++
		// Accumulate baseline samples before creating the scorer so the
		// initial model is never trained on a 1-point window (where
		// maxDepth=0 and normFactor=0 permanently blind IsolationForest).
		if state.seenSamples < d.cfg.WarmupSize {
			if err := d.store.Push(sample); err != nil {
				return domain.Result{}, err
			}
		} else if _, err := d.rotator.RecordNormal(sample); err != nil {
			return domain.Result{}, err
		}
		baseResult.State = domain.AlertStateNormal
		return baseResult, nil
	}

	score, err := d.rotator.Score(sample.ServiceID, sample.Features())
	if errors.Is(err, domain.ErrModelNotReady) {
		baseResult.InWarmup = true
		if state.firing {
			return d.handleRecoveryLocked(sample, state, baseResult, true)
		}
		d.rotator.SetAnomalyActive(sample.ServiceID, false)
		if _, err := d.rotator.RecordNormal(sample); err != nil {
			return domain.Result{}, err
		}
		state.seenSamples++
		baseResult.State = domain.AlertStateNormal
		return baseResult, nil
	}
	if err != nil {
		return domain.Result{}, err
	}

	baseResult.Score = score

	if score >= d.cfg.ScoreThreshold {
		state.consecutiveNormals = 0
		state.consecutiveAnomalies++

		if state.firing {
			baseResult.Alert = state.activeAlert
			baseResult.State = domain.AlertStateFiring
			baseResult.Firing = true
			return baseResult, nil
		}

		if state.consecutiveAnomalies >= d.cfg.FireConsecutive {
			state.firing = true
			state.activeAlert = AttributeDominantAlert(sample, d.store.FeatureSnapshot(sample.ServiceID))
			d.rotator.SetAnomalyActive(sample.ServiceID, true)

			baseResult.Alert = state.activeAlert
			baseResult.State = domain.AlertStateFiring
			baseResult.Firing = true
			return baseResult, nil
		}

		// Below N consecutive anomalies: suppress firing and do not pollute
		// the baseline window with a candidate anomalous sample.
		baseResult.State = domain.AlertStateNormal
		return baseResult, nil
	}

	// Normal sample: reset anomaly streak and update baseline score EMA only
	// on healthy windows so anomalies never skew the reference score.
	state.consecutiveAnomalies = 0
	if !state.hasBaselineScore {
		state.baselineScore = score
		state.hasBaselineScore = true
	} else {
		state.baselineScore = baselineScoreAlpha*score + (1-baselineScoreAlpha)*state.baselineScore
	}
	baseResult.BaselineScore = state.baselineScore

	if state.firing {
		return d.handleRecoveryLocked(sample, state, baseResult, false)
	}

	d.rotator.SetAnomalyActive(sample.ServiceID, false)
	if _, err := d.rotator.RecordNormal(sample); err != nil {
		return domain.Result{}, err
	}
	baseResult.State = domain.AlertStateNormal
	return baseResult, nil
}

func (d *AnomalyDetector) handleRecoveryLocked(
	sample domain.Sample,
	state *serviceDetectorState,
	res domain.Result,
	countWarmup bool,
) (domain.Result, error) {
	state.consecutiveNormals++
	if state.consecutiveNormals < d.cfg.ResolveConsecutive {
		res.Alert = state.activeAlert
		res.State = domain.AlertStateFiring
		res.Firing = true
		return res, nil
	}

	resolvedAlert := state.activeAlert
	state.firing = false
	state.activeAlert = ""
	state.consecutiveNormals = 0
	d.rotator.SetAnomalyActive(sample.ServiceID, false)
	if _, err := d.rotator.RecordNormal(sample); err != nil {
		return domain.Result{}, err
	}
	if countWarmup {
		state.seenSamples++
	}

	res.Alert = resolvedAlert
	res.State = domain.AlertStateResolved
	res.Firing = false
	return res, nil
}

func (d *AnomalyDetector) stateLocked(serviceID string) *serviceDetectorState {
	state, ok := d.services[serviceID]
	if !ok {
		state = &serviceDetectorState{}
		d.services[serviceID] = state
	}
	return state
}
