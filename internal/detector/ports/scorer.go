package ports

import "github.com/Pitaiya/observer/internal/detector/domain"

// AnomalyScorer is the driven port implemented by anomaly scoring engines
// (such as Isolation Forest) to score validated feature vectors in [0, 1].
type AnomalyScorer interface {
	AnomalyScore(point [domain.NumFeatures]float64) (float64, error)
}
