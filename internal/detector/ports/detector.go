package ports

import "github.com/Pitaiya/observer/internal/detector/domain"

// Detector is the primary port for evaluating service health samples without
// coupling callers to Kubernetes collection, ML engines, or HTTP transport.
type Detector interface {
	Evaluate(sample domain.Sample) (domain.Result, error)
}
