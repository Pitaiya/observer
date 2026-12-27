package ports

import "github.com/Pitaiya/observer/internal/detector/domain"

// WindowStore is the driven port for storing bounded sliding windows of
// validated service samples.
type WindowStore interface {
	Push(sample domain.Sample) error
	Len(serviceID string) int
	Snapshot(serviceID string) []domain.Sample
	FeatureSnapshot(serviceID string) [][domain.NumFeatures]float64
	ServiceIDs() []string
}
