package buffer

import (
	"fmt"
	"slices"
	"sync"

	"github.com/Pitaiya/observer/internal/detector/domain"
	"github.com/Pitaiya/observer/internal/detector/ports"
)

// Compile-time check that ServiceBuffers implements ports.WindowStore.
var _ ports.WindowStore = (*ServiceBuffers)(nil)

// ServiceBuffers maintains an isolated fixed-capacity RingBuffer per service ID.
// It is safe for concurrent use.
type ServiceBuffers struct {
	mu       sync.RWMutex
	capacity int
	buffers  map[string]*RingBuffer
}

// NewServiceBuffers creates a ServiceBuffers store where each per-service ring
// buffer has the given positive capacity.
func NewServiceBuffers(capacity int) (*ServiceBuffers, error) {
	if capacity <= 0 {
		return nil, fmt.Errorf("%w: ring buffer capacity must be > 0", domain.ErrInvalidConfig)
	}
	return &ServiceBuffers{
		capacity: capacity,
		buffers:  make(map[string]*RingBuffer),
	}, nil
}

// Push validates sample and appends it to the ring buffer for sample.ServiceID,
// lazily creating the buffer if needed. Invalid samples never create entries.
func (sb *ServiceBuffers) Push(sample domain.Sample) error {
	if err := sample.Validate(); err != nil {
		return err
	}

	sb.mu.Lock()
	defer sb.mu.Unlock()

	rb, ok := sb.buffers[sample.ServiceID]
	if !ok {
		rb = &RingBuffer{buf: make([]domain.Sample, sb.capacity)}
		sb.buffers[sample.ServiceID] = rb
	}
	rb.pushValidated(sample)
	return nil
}

// Len returns the number of stored samples for serviceID, or 0 if unknown.
func (sb *ServiceBuffers) Len(serviceID string) int {
	sb.mu.RLock()
	defer sb.mu.RUnlock()

	rb := sb.buffers[serviceID]
	if rb == nil {
		return 0
	}
	return rb.Len()
}

// Snapshot returns a chronological copy of stored samples for serviceID, or nil
// if serviceID has no stored samples.
func (sb *ServiceBuffers) Snapshot(serviceID string) []domain.Sample {
	sb.mu.RLock()
	defer sb.mu.RUnlock()

	rb := sb.buffers[serviceID]
	if rb == nil {
		return nil
	}
	return rb.Snapshot()
}

// FeatureSnapshot returns a chronological copy of feature vectors for serviceID,
// or nil if serviceID has no stored samples.
func (sb *ServiceBuffers) FeatureSnapshot(serviceID string) [][domain.NumFeatures]float64 {
	sb.mu.RLock()
	defer sb.mu.RUnlock()

	rb := sb.buffers[serviceID]
	if rb == nil {
		return nil
	}
	return rb.FeatureSnapshot()
}

// ServiceIDs returns a sorted slice of service IDs currently tracked.
func (sb *ServiceBuffers) ServiceIDs() []string {
	sb.mu.RLock()
	defer sb.mu.RUnlock()

	ids := make([]string, 0, len(sb.buffers))
	for id := range sb.buffers {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	return ids
}
