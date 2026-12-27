package app

import (
	"math"

	"github.com/Pitaiya/observer/internal/detector/domain"
)

const (
	featureLatencyMS = 0
	featureErrorRate = 1
	// featureRequestRate (index 2) is context-only in the Isolation Forest
	// and intentionally never maps to its own alert name.
	featurePodHealth = 3

	minBaselineStdDev = 1e-6
)

// AttributeDominantAlert identifies which canonical ML alert best explains why
// sample deviated from baseline. Only error_rate (higher is worse), latency_ms
// (higher is worse), and pod_health (lower is worse) are eligible; request_rate
// is treated as context only and never emits its own alert name.
//
// Ties break deterministically in priority order:
// error-rate-anomaly > latency-anomaly > pod-health-anomaly.
func AttributeDominantAlert(sample domain.Sample, baseline [][domain.NumFeatures]float64) domain.AlertName {
	if len(baseline) == 0 {
		switch {
		case sample.ErrorRate > 0:
			return domain.AlertErrorRateAnomaly
		case sample.PodHealth < 1:
			return domain.AlertPodHealthAnomaly
		default:
			return domain.AlertLatencyAnomaly
		}
	}

	features := sample.Features()

	var means, stdDevs [domain.NumFeatures]float64
	invN := 1.0 / float64(len(baseline))
	for _, row := range baseline {
		for i := range domain.NumFeatures {
			means[i] += row[i]
		}
	}
	for i := range domain.NumFeatures {
		means[i] *= invN
	}
	for _, row := range baseline {
		for i := range domain.NumFeatures {
			diff := row[i] - means[i]
			stdDevs[i] += diff * diff
		}
	}
	for i := range domain.NumFeatures {
		std := math.Sqrt(stdDevs[i] * invN)
		if std < minBaselineStdDev {
			std = minBaselineStdDev
		}
		stdDevs[i] = std
	}

	// Score candidates in tie-break priority order; strictly greater replaces
	// the winner so equal deviations keep the higher-priority alert.
	candidates := []struct {
		alert domain.AlertName
		score float64
	}{
		{
			alert: domain.AlertErrorRateAnomaly,
			score: math.Max(0, (features[featureErrorRate]-means[featureErrorRate])/stdDevs[featureErrorRate]),
		},
		{
			alert: domain.AlertLatencyAnomaly,
			score: math.Max(0, (features[featureLatencyMS]-means[featureLatencyMS])/stdDevs[featureLatencyMS]),
		},
		{
			alert: domain.AlertPodHealthAnomaly,
			score: math.Max(0, (means[featurePodHealth]-features[featurePodHealth])/stdDevs[featurePodHealth]),
		},
	}

	best := candidates[0]
	for _, candidate := range candidates[1:] {
		if candidate.score > best.score {
			best = candidate
		}
	}
	return best.alert
}
