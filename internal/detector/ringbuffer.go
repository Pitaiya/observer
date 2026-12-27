package detector

import (
	"fmt"
	"slices"
	"sync"
)

// RingBuffer is a fixed-capacity circular buffer of validated Sample values
// for a single service.
type RingBuffer struct {
	buf   []Sample
	head  int
	count int
}

// NewRingBuffer creates a RingBuffer with the given positive capacity.
func NewRingBuffer(capacity int) (*RingBuffer, error) {
	if capacity <= 0 {
		return nil, fmt.Errorf("%w: ring buffer capacity must be > 0", ErrInvalidConfig)
	}
	return &RingBuffer{
		buf: make([]Sample, capacity),
	}, nil
}

// Push validates sample and appends it to the buffer, overwriting the oldest
// sample when full. Invalid samples return an error without modifying state.
func (rb *RingBuffer) Push(sample Sample) error {
	if err := sample.Validate(); err != nil {
		return err
	}
	rb.pushValidated(sample)
	return nil
}

func (rb *RingBuffer) pushValidated(sample Sample) {
	rb.buf[rb.head] = sample
	rb.head = (rb.head + 1) % len(rb.buf)
	if rb.count < len(rb.buf) {
		rb.count++
	}
}

// Len returns the number of samples currently stored in the buffer.
func (rb *RingBuffer) Len() int {
	return rb.count
}

// Cap returns the fixed capacity of the buffer.
func (rb *RingBuffer) Cap() int {
	return len(rb.buf)
}

func (rb *RingBuffer) startIndex() int {
	if rb.count < len(rb.buf) {
		return 0
	}
	return rb.head
}

// Snapshot returns a newly allocated slice of stored samples in chronological
// order from oldest to newest.
func (rb *RingBuffer) Snapshot() []Sample {
	if rb.count == 0 {
		return nil
	}
	out := make([]Sample, rb.count)
	start := rb.startIndex()
	n := len(rb.buf)
	for i := range rb.count {
		out[i] = rb.buf[(start+i)%n]
	}
	return out
}

// FeatureSnapshot returns a newly allocated slice of feature vectors for stored
// samples in chronological order from oldest to newest.
func (rb *RingBuffer) FeatureSnapshot() [][NumFeatures]float64 {
	if rb.count == 0 {
		return nil
	}
	out := make([][NumFeatures]float64, rb.count)
	start := rb.startIndex()
	n := len(rb.buf)
	for i := range rb.count {
		out[i] = rb.buf[(start+i)%n].Features()
	}
	return out
}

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
		return nil, fmt.Errorf("%w: ring buffer capacity must be > 0", ErrInvalidConfig)
	}
	return &ServiceBuffers{
		capacity: capacity,
		buffers:  make(map[string]*RingBuffer),
	}, nil
}

// Push validates sample and appends it to the ring buffer for sample.ServiceID,
// lazily creating the buffer if needed. Invalid samples never create entries.
func (sb *ServiceBuffers) Push(sample Sample) error {
	if err := sample.Validate(); err != nil {
		return err
	}

	sb.mu.Lock()
	defer sb.mu.Unlock()

	rb, ok := sb.buffers[sample.ServiceID]
	if !ok {
		rb = &RingBuffer{buf: make([]Sample, sb.capacity)}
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
func (sb *ServiceBuffers) Snapshot(serviceID string) []Sample {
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
func (sb *ServiceBuffers) FeatureSnapshot(serviceID string) [][NumFeatures]float64 {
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
